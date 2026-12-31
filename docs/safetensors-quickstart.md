# Safetensors Guide: PyTorch Runtime, CUDA Optimizations, and Output Profiles

<div align="center">
  <a href="safetensors-quickstart_CN.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../README.md">Overview</a>　·　<a href="en/build.md">Setup</a>　·　<a href="en/requests.md">Requests and responses</a>　·　<a href="en/api.md">HTTP API</a>　·　<a href="en/validation.md">Validation</a>
</div>

This guide covers local PyTorch (`model.safetensors`) setup, optional NVIDIA CUDA runtime optimizations (**Flash Linear Attention (FLA)**, decoder-layer prefill fusions, and discrete-bucket CUDA Graphs), and post-readout output profiles (`raw` and `decisive`).

## 1. Reproducible Setup and Offline Checkpoint Layout

> If you are installing into an existing virtual environment rather than using `uv.lock`, [`requirements-safetensors.txt`](../requirements-safetensors.txt) lists the equivalent core dependency bounds.

Install the locked Python 3.12 environment from the repository root:

```bash
git clone --depth 1 https://github.com/OpenSenseNova/SenseNova-Decision.git
cd SenseNova-Decision
uv sync --locked --python 3.12
source .venv/bin/activate
```

Download the weights and bundled processor files:

```bash
hf download sensenova/SenseNova-Decision-4B \
  --include 'model.safetensors' --include 'native/*' \
  --local-dir ./models/SenseNova-Decision-4B
```

- `model.safetensors` is approximately **9.1 GB** on disk.
- For offline operation without Hugging Face Hub access, ensure `./models/SenseNova-Decision-4B/` contains `model.safetensors` together with `native/config.json`, `native/tokenizer.json`, `native/tokenizer_config.json`, `native/preprocessor_config.json`, and `native/video_preprocessor_config.json` (or pass `--processor-path` to a directory containing those files).
- Run a first sanity check (switch to `--device cpu` if no accelerator is available):

```bash
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/en/email.json
```

For `examples/en/email.json`, `answers.category.choice` should equal `"phishing"`.

## 2. Optional CUDA Runtime Optimizations

SenseNova-Decision-4B combines a 32-layer `torch.bfloat16` hybrid backbone (24 Gated DeltaNet linear-attention layers + 8 bidirectional full-attention layers using PyTorch SDPA) with `torch.float32` parameters and compute on the final readout normalization (`final_norm`), classification head (`lm_head`), and localization/confidence heads (`ScalarHead`).

### Installing Linear-Attention Extensions (Linux + NVIDIA CUDA)

Installing `flash-linear-attention` and `causal-conv1d` enables compiled linear-attention kernels instead of the PyTorch fallback recurrence on long sequences. Building `causal-conv1d` from source requires Linux, a matching CUDA Toolkit (`nvcc`), and a C++ compiler. Choose **one** of the two installation workflows below (do not run manual `uv pip install` commands on top of a `uv sync --locked` environment):

```bash
# Option A (recommended with uv.lock): synchronize the locked workspace extra
uv sync --locked --python 3.12 --extra cuda
```

```bash
# Option B (alternative for an existing PyTorch CUDA virtual environment without uv.lock)
uv pip install "flash-linear-attention>=0.4.2"
uv pip install --no-build-isolation "causal-conv1d>=1.5"
```

### Runtime Behavior, Costs, and Verified Combinations

| Component | Default State | Behavior and Conditions |
| :--- | :--- | :--- |
| FP32 readout chain | Enabled on all devices | Preserves `torch.float32` parameters, compute, and outputs on `final_norm`, `lm_head`, and the four localization/confidence `ScalarHead` modules to reduce BF16 rounding ties at readout. |
| FLA autotuner cache seeding | Enabled when `--no-fast-kernels` is not set | Pre-populates 12 verified Triton autotuner cache entries across 8 FLA kernels (`13` cache keys) only when running on a single-architecture CUDA host matching the verified `flash-linear-attention 0.4.x` + `Triton 3.2.x` version pair, exact ordered `tuner.keys` signature, exact positive integer `(num_warps, num_stages, num_ctas)`, and verified `>=200 KiB` per-block shared memory (such as NVIDIA H100 `sm_90`, 227 KiB opt-in shared memory). The locked `uv.lock` `--extra cuda` stack (`flash-linear-attention 0.6.2` / `Triton 3.9.0`), GPUs with `<200 KiB` or unknown shared memory per block (such as `sm_89` or `sm_120`), and heterogeneous or partially unreadable multi-GPU hosts skip pre-seeding (`0` keys written) and rely on native Triton autotuning. |
| Decoder BF16 prefill fusions | Enabled when `--no-fast-kernels` is not set (CUDA BF16 + Triton) | Applies `(1 + weight)` unit-offset RMSNorm only to decoder-layer `input_layernorm` and `post_attention_layernorm`, and concatenates `gate_proj.weight` + `up_proj.weight` into a shared `packed_gate_up` buffer (`silu(gate) * up` with 64-bit row offsets; sequences above `32768` tokens fall back to split projections). Concatenation allocates a temporary `~90 MiB` buffer per layer during initialization before rebinding both projections as views. |
| Discrete-bucket CUDA Graphs (single-question) | BF16 — CLI: `off`, Python: `lazy`, HTTP: `auto`; Active quantization: `off` unless explicitly enabled | Provides 10 discrete 1D sequence-length buckets (`192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096`) sharing a CUDA Graph memory pool, with static per-bucket input/position/mask (lower-triangular + valid-column mask on causal checkpoints) and readout buffers with side-stream warmup synchronization. In `auto` mode, the HTTP service explicitly pre-warms 5 common buckets (`256, 512, 1024, 2048, 4096`) prior to binding the port; remaining buckets capture on first matching request. When quantization is active (`effective_mode != "none"`), execution defaults to unpadded Eager (`cuda_graph="off"`) unless CUDA Graphs are explicitly opted in via `cuda_graph="lazy"\|"auto"`, `--cuda-graph`, or `SENSENOVA_CUDA_GRAPH`; BF16 runs (including `quantization="auto"` falling back to BF16) retain their existing defaults. Requests above `4096` tokens, video inputs, non-CUDA devices, or hosts with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` run via Eager execution. Setting `SENSENOVA_CUDA_GRAPH=auto\|lazy\|off` in the environment takes precedence over CLI flags and Python arguments (including overriding `--cuda-graph off`). Note that `--no-fast-kernels` disables FLA seeding, prefill fusions, and block-bidirectional multi-question execution, but does not disable single-question CUDA Graphs; pass `--cuda-graph off` (with `SENSENOVA_CUDA_GRAPH` unset) to disable CUDA Graphs. |
| Block-bidirectional attention (`N >= 2` shared state) | CLI / Python / HTTP: `auto` | Shares one validated `State` prefix across `N >= 2` questions (`--block-bidirectional auto\|on\|off`, `block_bidirectional=...`, or highest-priority `SENSENOVA_BLOCK_BIDIRECTIONAL`). On `SenseNova-Decision-4B`'s hybrid **24 causal Gated DeltaNet + 8 bidirectional Full-Attention** backbone, the 24 GDN layers reuse the shared prefix state exactly while the 8 Full-Attention layers attend bidirectionally within `State`, bidirectionally within each `Question`, and unidirectionally from each `Question` to `State` (zero cross-question leakage). **`N == 1` strictly bypasses `BlockBidirectionalRunner`** and stays on the native 24-GDN + 8-Full-Attention path. Under `auto`, stock unmasked checkpoints (`is_causal=False`) stay disabled; `auto` activates automatically only when `fast_kernels=True` and the checkpoint config declares `is_causal=True`, `block_bidirectional_prefix=True`, or `attention_mode="block_bidirectional"`. Passing `on` enables `N >= 2` Shared-KV execution (**4.46×** full multi-question speedup and up to **9.42×** vs eager / **12.02×** vs `bf16_fast` on `~3.1k`-token `N=16` states on RTX 5090, with **DI Avg `77.23 (-0.16)`** and **0.000%** reverse-order flips; see [Evaluation Report](block-bidirectional-report.md)). Multi-question 3D CUDA Graphs default to `off` (Eager) to prevent `>21 GiB` private graph-pool OOM on 32 GiB GPUs and avoid 3D bucket padding overhead; they also remain strictly off whenever NVFP4/FP8 quantization is active or `cuda_graph="off"`. |
| Optional NVFP4 / FP8 quantization | Disabled (`none`) | Opt-in zero-dependency post-load quantization of eligible decoder linear projections via native PyTorch `torch._scaled_mm` and Triton kernels (`none`, `auto`, `nvfp4_fp8down`, `nvfp4`, `fp8`), with sibling QKV / GDN / GateUp projection fusion and `fuse_ffn=False` coordination with `install_fast_prefill`. On NVIDIA Blackwell (`sm_120`, e.g. RTX 5090), `auto` selects `nvfp4_fp8down` (NVFP4 W4A4 with FP8 `down_proj` for lower tail drift); on Ada/Hopper (`sm_89`/`sm_90`), `auto` selects `fp8`; on unsupported GPUs, CPU, or MPS, `auto` falls back cleanly to BF16 (`none`) while explicit unsupported modes raise `RuntimeError`. Embeddings, norms (`final_norm`), GDN `in_proj_a`/`in_proj_b`, ViT `merger`, and all five FP32 readout heads (`lm_head`, `bbox_head`, `bbox_confidence_head`, `temporal_head`, `temporal_confidence_head`) are strictly protected and audited after quantization. Quantized weight/scale buffers are also shielded from accidental dtype casts under `.bfloat16()`/`.half()`/`.to()`. Setting `SENSENOVA_QUANTIZATION` overrides the argument/CLI default. |

### Optional GPU Quantization (`sm_120` NVFP4 & `sm_89+` FP8)

Quantization is opt-in (`quantization="none"` by default) and requires no extra checkpoint files or `torchao` dependency. When quantization is active (`effective_mode != "none"`), `load_model()` / `Predictor` / `serve_sensenova_decision.py` default to unpadded Eager execution (`cuda_graph="off"`) so per-sample outputs are unaffected by sequence-bucket padding; explicitly pass `cuda_graph="lazy"` / `"auto"`, `--cuda-graph lazy|auto`, or `SENSENOVA_CUDA_GRAPH` to opt into CUDA Graph acceleration (**3.78×–6.11×** lower `short_300` latency with zero graph-replay drift, trading small bucket-padding numeric differences). The NVFP4 dispatcher in `sensenova_decision/fast_runtime/quantization/nvfp4.py` uses an extensible SM backend registry (`NVFP4BackendSpec`, `register_nvfp4_backend`, `resolve_nvfp4_backend`, `list_registered_nvfp4_backends`) with NVIDIA Blackwell `sm_120` registered out of the box, while `DirectFP8Linear` supports `sm_89+` GPUs; additional SM architectures can be registered without modifying `Predictor`, CLI, HTTP, `policy.py`, or `fusion.py`. See the [Blackwell NVFP4 & FP8 Quantization Evaluation Report](nvfp4-quantization-report.md) for full accuracy, calibration, latency, memory, and padding-vs-replay diagnostics, or run `python tests/benchmark_quantization.py --model ./models/SenseNova-Decision-4B` to reproduce locally:

```bash
# Hardware-aware selection (RTX 5090 sm_120 -> nvfp4_fp8down; sm_89/sm_90 -> fp8; others -> BF16)
python inference.py --model_path ./models/SenseNova-Decision-4B --quantization auto --input examples/en/text.json

# Explicit Blackwell sm_120 hybrid NVFP4 + FP8 down_proj with HTTP server (defaults to Eager)
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --quantization nvfp4_fp8down --port 18777

# Opt in to CUDA Graphs alongside quantization for lowest short-sequence latency
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --quantization nvfp4_fp8down --cuda-graph auto --port 18777
```

```python
from sensenova_decision import load_model

# Defaults to unpadded Eager (cuda_graph="off") when quantization activates;
# keeps cuda_graph="lazy" automatically if quantization="auto" falls back to BF16.
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    quantization="auto",
    fast_kernels=True,
)

# Or explicitly opt into CUDA Graphs alongside quantization:
predictor_graphed = load_model(
    "./models/SenseNova-Decision-4B",
    quantization="nvfp4_fp8down",
    fast_kernels=True,
    cuda_graph="lazy",
)
```

> **CPU / MPS cold-import and startup-timeout boundaries:** When `--device cpu` or `--device mps` is selected explicitly, SenseNova-Decision's own runtime path (device resolution, executor stream initialization, FLA cache seeding, prefill fusions, and CUDA Graph runner) skips `torch.cuda` probing and CUDA stream creation. However, upstream `transformers` (`Qwen3_5Model`) may still query `torch.cuda.is_available()` once on initial module import in a fresh Python process. In `serve_sensenova_decision.py`, the executor's `startup_timeout` (`30 s` default) bounds worker-thread creation and CUDA stream initialization only; external supervisors should budget separately for full `model.safetensors` weight loading and optional `auto` graph pre-capture.

## 3. Output Profiles: `raw` (Default) vs. `decisive`

Output profiles operate on the computed `torch.float32` readout scores after model forward execution and reuse the same loaded weights:

| Profile | Noul (Binary Yes/No Proposition) | Box / BBox Confidence | Recommended Usage |
| :--- | :--- | :--- | :--- |
| `raw` *(default; alias `default`)* | Identity readout returning the model's `torch.float32` probability `p in [0, 1]`. | Identity readout returning predicted IoU (native `bbox` answers include `confidence_type="predicted_iou"`; v1 Structured `box` answers retain the three-field shape `{"type", "box", "confidence"}`). | Production services, probability calibration metrics (Brier / NLL / ECE), and **Decision Index (DI)** evaluations. |
| `decisive` *(`sensenova_decision/profile_decisive.json`)* | Applies `noul_rule="binary_threshold_v1"` (`threshold=0.5`, `tie_breaks_true=True`, `decisive_floor=0.801`): values in `[0, 0.199]` and `[0.801, 1]` stay unchanged; `(0.199, 0.5)` maps to `0.199`; `[0.5, 0.801)` maps to `0.801`. Always preserves `raw_noul`, `noul_rule`, `threshold`, `tie_breaks_true`, and `decisive_floor`. | Applies `box_confidence_rule="logit_scale_v1"` (`a=2.0, b=0.0`): rescales scalar confidence via `sigmoid(2.0 * logit(clip(p, 1e-6, 1 - 1e-6)))`, sets `confidence_type="logit_scaled_iou"` and `confidence_rule="logit_scale_v1"` on both native `bbox` and Structured `box`, preserves `raw_confidence`, and keeps box coordinates unchanged. | Downstream workflows that require binary thresholded Noul decisions and sharpened scalar box scores around `0.5` (note: a single scalar score does not determine a distribution-free hit probability `P(IoU >= 0.5)`). |

> **Preset provenance and evaluation reporting:** `decisive_floor=0.801` (`threshold=0.5`, `tie_breaks_true=True`) in `binary_threshold_v1` and `a=2.0, b=0.0` in `logit_scale_v1` are fixed hand-specified preset parameters (not learned or fitted on evaluation datasets). Because thresholded decision scores target discrete decision behavior rather than proper probability scoring rules (such as Brier score or NLL), evaluate probability calibration on `raw`, record the active profile and its configuration SHA-256, and report `raw` results alongside any `decisive` results.

### Verifying Profile Rules Without Model Weights

You can inspect the exact post-readout transformations in pure Python without loading the 4B checkpoint:

```python
from sensenova_decision.calibration import ProfileCalibrator

calibrator = ProfileCalibrator("decisive")
print(calibrator.apply_answer({"type": "noul", "noul": 0.5}))
# {'type': 'noul', 'noul': 0.801, 'raw_noul': 0.5, 'noul_rule': 'binary_threshold_v1', ...}

print(
    calibrator.apply_answer(
        {
            "type": "bbox",
            "image": 0,
            "coordinate_format": "normalized_xyxy",
            "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.4, "y2": 0.6},
            "confidence": 0.75,
            "confidence_type": "predicted_iou",
        }
    )
)
# {'type': 'bbox', ..., 'confidence': 0.9, 'raw_confidence': 0.75,
#  'confidence_type': 'logit_scaled_iou', 'confidence_rule': 'logit_scale_v1'}
```

### Python and CLI Usage

```bash
# Default raw readout
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/en/text.json

# Decisive profile with auditable profile_meta block
python inference.py \
  --model_path ./models/SenseNova-Decision-4B \
  --profile decisive \
  --include-profile-meta \
  --input examples/en/text.json
```

```python
import json
from pathlib import Path

from sensenova_decision import load_model

payload = json.loads(Path("examples/en/text.json").read_text(encoding="utf-8"))
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    profile="raw",
    fast_kernels=True,
    cuda_graph="lazy",
    block_bidirectional="auto",
)
raw_result = predictor.predict(payload)
decisive_result = predictor.predict(payload, profile="decisive", include_profile_meta=True)
```

### HTTP Service Contracts and Opt-In Profile Routes

By default, `serve_sensenova_decision.py` preserves the standard v1 contract: `GET /v1/models` exposes only `SenseNova-Decision`, structured responses contain only `{"model", "answers", "usage"}`, and the effective profile is reported in HTTP response headers (`X-SenseNova-Profile` and `X-SenseNova-Profile-Config-Sha256`):

```bash
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777
```

```bash
curl -sS http://127.0.0.1:18777/health
curl -sS http://127.0.0.1:18777/v1/models
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"state":"The parcel was not loaded.","questions":{"loaded":{"type":"noul","instructions":"Was the parcel loaded?"}}}' \
  http://127.0.0.1:18777/v1/decisions
```

To expose explicit `<model>-raw` and `<model>-decisive` route names backed by the same loaded model instance, pass `--enable-profile-routes`:

```bash
# Route-only mode (--enable-profile-routes without --allow-request-profile)
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777 \
  --enable-profile-routes
```

```bash
# Selecting -decisive by route returns 200 with all four X-SenseNova-* profile headers:
# X-SenseNova-Profile, X-SenseNova-Profile-Config-Sha256,
# X-SenseNova-Noul-Rule, and X-SenseNova-Box-Confidence-Rule.
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision-decisive","state":"The parcel was not loaded.","questions":{"loaded":{"type":"noul","instructions":"Was the parcel loaded?"}}}' \
  http://127.0.0.1:18777/v1/decisions

# Without --allow-request-profile, passing a JSON "profile" field returns HTTP 400.
```

To allow a per-request `"profile"` field on the base route alongside suffix-locked routes, enable both `--enable-profile-routes` and `--allow-request-profile`:

```bash
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777 \
  --enable-profile-routes \
  --allow-request-profile
```

```bash
# Base route with per-request "profile": "decisive" -> HTTP 200 (four X-SenseNova-* headers)
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision","profile":"decisive","state":"The parcel was not loaded.","questions":{"loaded":{"type":"noul","instructions":"Was the parcel loaded?"}}}' \
  http://127.0.0.1:18777/v1/decisions

# Conflicting suffix route (-raw) and JSON "profile": "decisive" -> HTTP 400
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision-raw","profile":"decisive","state":"The parcel was not loaded.","questions":{"loaded":{"type":"noul","instructions":"Was the parcel loaded?"}}}' \
  http://127.0.0.1:18777/v1/decisions
```

## 4. High-Resolution (`3.28M`) and Opt-In Coarse-to-Fine (`coarse_to_fine`) Localization

By default, SenseNova-Decision preserves `image_max_pixels = 1638400` (`1.64M`) and single-pass inference for full backwards compatibility. For high-resolution screens, dense UIs, or tall scrollable pages, you can opt in to:

- **High-resolution input (`image_max_pixels` up to `3276800` / `3.28M`)**: configurable via checkpoint `config.json`, Python `load_model(..., image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)`, CLI `--image-max-pixels 3276800`, or per-request JSON `"image_max_pixels": 3276800`. Note that Structured JSON assets enforce a `1568 px` per-side cap, so use the native `images` format for 4K / `3.28M` inputs.
- **Coarse-to-Fine (`coarse_to_fine`) single-pass refinement**: opt-in whole-image-first two-stage localization for single-image `bbox` / `box` questions. Omit `coarse_to_fine` (or pass `None` / `False` at `load_model()`) to keep it disabled by default; passing `True`, `CoarseToFineConfig(...)`, or a JSON config object enables it unless `enabled=False` is explicitly set (in JSON requests, omit `coarse_to_fine` or pass `false` rather than `null`). Stage 1 runs a whole-image pass; only when the predicted target is small at the processed resolution and fits inside a margin-enclosed native crop (`<= refine_max_pixels`, zero secondary downsampling) does Stage 2 refine once and map coordinates back to `[0, 1]` with boundary, degeneracy, and confidence guards (keeping the coarse box otherwise).

```python
import json
from pathlib import Path

from sensenova_decision import load_model
from sensenova_decision.coarse_to_fine import CoarseToFineConfig, HIGHRES_IMAGE_MAX_PIXELS

payload = json.loads(Path("examples/en/image.json").read_text(encoding="utf-8"))
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS,
    coarse_to_fine=CoarseToFineConfig(
        coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS,
        refine_max_pixels=1_638_400,
    ),
)
result = predictor.predict(payload)
print(result["answers"])
```

CLI and HTTP examples:

```bash
# Build a high-resolution C2F localization request and run locally via CLI
python examples/locate.py --image photo.png --image-max-pixels 3276800 --coarse-to-fine "Submit button" \
  | python inference.py --model ./models/SenseNova-Decision-4B --input -

# Or enable high-resolution + Coarse-to-Fine defaults on the Safetensors HTTP server
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --image-max-pixels 3276800 \
  --coarse-to-fine
```
