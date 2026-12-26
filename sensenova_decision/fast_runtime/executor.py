"""Single-thread inference executor with bounded startup and explicit device binding."""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from contextlib import nullcontext
import logging
import math
import queue
import threading
from types import SimpleNamespace
from typing import Any, Callable

from .. import DeviceUnavailableError

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger("sensenova_decision")


def _cuda_is_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _cuda_device_context(device: Any):
    return torch.cuda.device(device) if torch is not None else nullcontext()


def _create_cuda_stream(device: Any = None) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is unavailable for CUDA stream executor")
    return torch.cuda.Stream() if device is None else torch.cuda.Stream(device=device)


def resolve_target_device(value: Any = "auto") -> Any:
    """Resolve and validate ``auto | cuda | mps | cpu`` with or without PyTorch installed."""
    if torch is None:
        raw = "cpu" if value == "auto" else str(value).strip().lower()
        dev_type = raw.split(":", 1)[0]
        if dev_type not in ("cuda", "mps", "cpu"):
            raise ValueError("Choose auto, cuda, mps or cpu")
        if dev_type in ("cuda", "mps"):
            raise DeviceUnavailableError(
                f"{dev_type.upper()} is unavailable on this machine; re-run with --device cpu"
            )
        return SimpleNamespace(type="cpu", index=None)

    if value == "auto":
        if _cuda_is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        return torch.device("mps" if (mps is not None and mps.is_available()) else "cpu")
    device = torch.device(value)
    if device.type not in ("cuda", "mps", "cpu"):
        raise ValueError("Choose auto, cuda, mps or cpu")
    if device.type == "cuda" and not _cuda_is_available():
        mps = getattr(torch.backends, "mps", None)
        fallback = (
            "--device mps or --device cpu"
            if (mps is not None and mps.is_available())
            else "--device cpu"
        )
        raise DeviceUnavailableError(
            f"CUDA is unavailable on this machine; re-run with {fallback}"
        )
    if device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise DeviceUnavailableError(
                "MPS is unavailable on this machine; re-run with --device cpu"
            )
    return device


def _extract_device_type(device: Any) -> str:
    if device is None:
        return "auto"
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        return str(dev_type).lower()
    return str(device).strip().lower().split(":", 1)[0]


class SingleThreadInferenceExecutor:
    """Serialize inference on a dedicated worker thread (and CUDA stream on CUDA devices).

    ``startup_timeout`` bounds worker-thread and CUDA-stream creation rather than
    checkpoint loading or graph pre-capture. On explicit CPU/MPS devices, this
    runtime skips ``torch.cuda`` probing (upstream ``transformers`` may still query
    ``torch.cuda.is_available()`` once when ``Qwen3_5Model`` is first imported).
    """

    def __init__(
        self,
        *,
        device: Any = None,
        use_cuda_stream: bool = True,
        startup_timeout: float = 30.0,
        name: str = "sensenova-inference",
    ) -> None:
        if (
            isinstance(startup_timeout, bool)
            or not isinstance(startup_timeout, (int, float))
            or not math.isfinite(float(startup_timeout))
            or float(startup_timeout) <= 0.0
        ):
            raise ValueError(
                f"startup_timeout must be a finite positive number, got {startup_timeout!r}"
            )
        self._queue: queue.Queue[
            tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], Future[Any]] | None
        ] = queue.Queue()
        self._device = device
        self._device_type = _extract_device_type(device)
        self._use_cuda_stream = bool(use_cuda_stream) and self._device_type in ("cuda", "auto")
        self._startup_timeout = float(startup_timeout)
        self._closed = False
        self._lock = threading.Lock()
        self._startup_future: Future[None] = Future()
        self.thread_id: int | None = None
        self.tasks_executed: int = 0
        self._stream: Any = None

        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        try:
            self._startup_future.result(timeout=self._startup_timeout)
        except FutureTimeoutError as exc:
            with self._lock:
                self._closed = True
                self._queue.put(None)
            raise TimeoutError(
                f"Timed out after {self._startup_timeout:.1f}s initializing inference worker thread"
            ) from exc
        except BaseException:
            with self._lock:
                self._closed = True
            self._thread.join(timeout=1.0)
            raise

    @property
    def is_alive(self) -> bool:
        return not self._closed and self._thread.is_alive()

    def _init_worker_stream(self) -> None:
        if not self._use_cuda_stream:
            return
        if self._device_type == "auto":
            if not _cuda_is_available():
                return
            self._stream = _create_cuda_stream()
            return
        if not _cuda_is_available():
            raise RuntimeError("CUDA is unavailable for CUDA stream executor")
        with _cuda_device_context(self._device):
            self._stream = _create_cuda_stream(self._device)

    def _run(self) -> None:
        try:
            self.thread_id = threading.get_ident()
            self._init_worker_stream()
        except BaseException as exc:
            with self._lock:
                self._closed = True
            if not self._startup_future.done():
                self._startup_future.set_exception(exc)
            return

        logger.debug(
            "Inference worker thread started (name=%s, tid=%s, cuda_stream=%s).",
            self._thread.name,
            self.thread_id,
            self._stream is not None,
        )
        if not self._startup_future.done():
            self._startup_future.set_result(None)

        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            fn, args, kwargs, fut = item
            if not fut.set_running_or_notify_cancel():
                self._queue.task_done()
                continue
            try:
                dev_ctx = (
                    torch.cuda.device(self._device)
                    if (
                        self._stream is not None
                        and torch is not None
                        and self._device is not None
                        and self._device_type == "cuda"
                    )
                    else nullcontext()
                )
                stream_ctx = (
                    torch.cuda.stream(self._stream)
                    if (self._stream is not None and torch is not None)
                    else nullcontext()
                )
                with dev_ctx, stream_ctx:
                    res = fn(*args, **kwargs)
                    if self._stream is not None:
                        self._stream.synchronize()
                self.tasks_executed += 1
                fut.set_result(res)
            except BaseException as exc:
                fut.set_exception(exc)
            finally:
                self._queue.task_done()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        inline = False
        fut: Future[Any] | None = None
        with self._lock:
            if self._closed:
                raise RuntimeError("Inference executor is closed")
            if not self._thread.is_alive():
                self._closed = True
                raise RuntimeError("Inference worker thread is no longer running")
            if threading.get_ident() == self.thread_id:
                inline = True
            else:
                fut = Future()
                self._queue.put((fn, args, kwargs, fut))
        if inline:
            return fn(*args, **kwargs)
        assert fut is not None
        return fut.result()

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        if threading.get_ident() != self.thread_id:
            self._thread.join(timeout=timeout)
