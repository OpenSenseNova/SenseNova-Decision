"""Local media decoding and patch preparation for SenseNova Decision."""

from __future__ import annotations

import base64
import binascii
import math
import re
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import InputValidationError


def _source(value, kind):
    if isinstance(value, dict):
        keys = value.keys() & {"path", "data", "url", "frames"}
        if len(keys) != 1:
            raise InputValidationError(f"Specify exactly one {kind} source")
        value = value[keys.pop()]
    if isinstance(value, str) and value.startswith(f"data:{kind}/"):
        header, comma, body = value.partition(",")
        if not comma or not header.endswith(";base64") or not body:
            raise InputValidationError(f"Expected a base64 {kind} Data URL")
        try:
            raw = base64.b64decode(body, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise InputValidationError(f"Invalid base64 {kind} Data URL") from exc
        return BytesIO(raw)
    if (
        not isinstance(value, (str, Path))
        or "\x00" in str(value)
        or re.match(r"^(?:[a-zA-Z][\w+.-]+:|//|\\\\)", str(value))
    ):
        raise InputValidationError(f"Expected a local {kind} file or Data URL")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No such {kind} file: {path}")
    return path.open("rb")


def _check_size(width, height):
    if min(width, height) < 1 or max(width, height) > 200 * min(width, height):
        raise InputValidationError(f"Unsupported media dimensions {width}x{height}")


def _image(value, *, video_frame=False):
    def rgb(image):
        _check_size(*image.size)
        if video_frame or image.mode != "RGBA":
            return image.convert("RGB")

        # Pillow can read the mask directly from the source alpha channel.
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image)
        return background

    if isinstance(value, Image.Image):
        return rgb(value)
    with _source(value, "image") as file:
        try:
            with Image.open(file) as image:
                return rgb(image)
        except InputValidationError:
            raise
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, EOFError) as exc:
            raise InputValidationError("Invalid or damaged image data") from exc


def _image_size(size, stride, minimum, maximum):
    """Snap a still image to the patch grid, then enforce the pixel budget."""
    def snap(scale, quantize):
        return tuple(stride * max(1, quantize(side * scale / stride)) for side in size)

    nearest = snap(1, round)
    pixels = math.prod(nearest)
    if minimum <= pixels <= maximum:
        return nearest

    # Scale the original dimensions. Dividing by the reciprocal can move
    # a dimension across a patch boundary through floating-point rounding.
    target, quantize = (maximum, math.floor) if pixels > maximum else (minimum, math.ceil)
    return snap(math.sqrt(target / math.prod(size)), quantize)


def prepare_images(processor, sources, settings, head, token_limit):
    stride = processor.patch_size * processor.merge_size
    minimum = settings["image_min_tokens"] * stride**2
    maximum = head["image_max_pixels"]
    images = []
    tokens = 0
    for source in sources:
        image = _image(source)
        target = _image_size(image.size, stride, minimum, maximum)
        tokens += math.prod(target) // stride**2
        if tokens > token_limit:
            raise InputValidationError(
                f"Images alone exceed the limit of {token_limit} tokens. Reduce image size or count."
            )
        images.append(image.resize(target, Image.Resampling.BICUBIC))
    batch = processor(images=images, do_resize=False, return_tensors="pt")
    return {key: batch[key] for key in ("pixel_values", "image_grid_thw")}


def _frame_size(w, h, budget, factor):
    _check_size(w, h)
    ratio = min(1.0, math.sqrt(budget / (w * h)))
    width, height = (max(factor, int(d * ratio) // factor * factor) for d in (w, h))
    if width * height > budget:  # Clamping the narrow side can exceed the budget.
        if width >= height:
            width = budget // height // factor * factor
        else:
            height = budget // width // factor * factor
    if not width or not height:
        raise ValueError("Video pixel budget is below one patch")
    return width, height


def _duration(value, config):
    if type(value) not in (float, int) or not 0 < value <= config["video_max_duration_seconds"]:
        raise InputValidationError("Missing or invalid full video duration in seconds")
    return float(value)


def _video_prefix(times, duration, patch, count):
    times = times + [times[-1]] * (-len(times) % patch)
    slot = "<|vision_start|>" + "<|video_pad|>" * count + "<|vision_end|>"
    blocks = "".join(
        f"<{(a + b) / 2:.1f} seconds>{slot}" for a, b in zip(times[::patch], times[patch - 1 :: patch])
    )
    return f"Video:\n{blocks}\nFull video duration: {duration:.6f} seconds.\n"


def _nearest_indices(times, maximum):
    if len(times) <= maximum:
        return list(range(len(times)))
    times = np.asarray(times, dtype=np.float64)
    targets = np.linspace(times[0], times[-1], maximum)
    right = np.searchsorted(times, targets)
    left = np.maximum(0, right - 1)
    return np.unique(np.where(targets - times[left] <= times[right] - targets, left, right)).tolist()


def _sample(times, duration, config, *, tokens_per_patch=None, patch=2, count_tokens=None):
    """Choose nearest source timestamps over the entire span, including both ends."""
    if (
        not times
        or any(type(t) not in (float, int) or not 0 <= t <= duration for t in times)
        or any(t >= u for t, u in pairwise(times))
    ):
        raise InputValidationError("Frame timestamps must increase strictly within the full video duration")
    maximum = config["video_max_frames"]
    if config.get("video_frame_policy") == "duration_tiers":
        frames, seconds = config["video_base_frames"], config["video_base_duration_seconds"]
        if frames < 2 or seconds <= 0:
            raise ValueError("Invalid video sampling tier")
        while duration > seconds and frames < maximum:
            frames *= 2
            seconds *= 2
        maximum = min(maximum, frames)
    maximum = min(maximum, len(times))
    floor = min(config.get("video_base_frames", maximum), maximum)
    while True:
        chosen = _nearest_indices(times, maximum)
        if tokens_per_patch is None:
            return chosen
        visual_tokens = math.ceil(len(chosen) / patch) * tokens_per_patch
        ratio = config["video_max_tokens"] / visual_tokens
        if count_tokens is not None:
            prefix = _video_prefix([times[i] for i in chosen], duration, patch, tokens_per_patch)
            ratio = min(ratio, config["video_max_input_tokens"] / count_tokens(prefix))
        if ratio >= 1:
            return chosen
        if maximum <= floor:
            raise InputValidationError(f"Video and question exceed the token budget even at {floor} frames")
        # Reduce whole temporal patches with 1% headroom, preserving the full time span.
        target = int(maximum * ratio * 0.99) // patch * patch
        maximum = max(floor, min(maximum - patch, target))


def _unscaled_yuv420(frame):
    """Reproduce the reference CPU's unscaled, limited-range YUV420P to RGB24 path."""
    # FFmpeg 4.4 on x86 truncates each product separately at 13 fractional
    # bits. The ARM conversion rounds differently when no resize is needed.
    if frame.colorspace == 1:  # BT.709
        vr, ub, ug, vg = 14686, 17305, -1747, -4366
    else:  # BT.601 or unspecified
        vr, ub, ug, vg = 13075, 16525, -3209, -6660
    h, w = frame.height, frame.width
    data = frame.to_ndarray().astype(np.int32)
    # Broadcast one U and V sample over each 2x2 luma block.
    y = ((data[:h].reshape(h // 2, 2, w // 2, 2) - 16) * 9539) >> 13
    u, v = data[h:].reshape(2, h // 2, 1, w // 2, 1) - 128
    red = y + ((v * vr) >> 13)
    green = y + ((u * ug) >> 13) + ((v * vg) >> 13)
    blue = y + ((u * ub) >> 13)
    rgb = np.stack((red, green, blue), axis=-1).reshape(h, w, 3)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def _rgb_frames(frames, size):
    """Apply the reference FFmpeg bicubic scale and RGB conversion in one pass."""
    import av

    previous = None
    for frame in frames:
        fmt = frame.format
        if (
            fmt.name == "yuv420p"
            and (frame.width, frame.height) == size
            and not (frame.width % 2 or frame.height % 2)
            and frame.color_range in (0, 1)
            and frame.colorspace in (1, 2, 5, 6)
        ):
            yield _unscaled_yuv420(frame)
            continue
        signature = frame.width, frame.height, fmt.name
        if signature != previous:
            graph = av.filter.Graph()
            source = graph.add_buffer(template=frame)
            args = f"{size[0]}:{size[1]}:flags=bicubic"
            # FFmpeg 4.4 used centered chroma for YUV 4:2:0. Newer defaults can
            # follow the stream's left-sited chroma and shift colors at edges.
            if not fmt.is_rgb and fmt.chroma_width(4) == fmt.chroma_height(4) == 2:
                if av.library_versions["libavfilter"][0] >= 10:
                    args += ":in_chroma_loc=center"
                else:
                    args += ":in_h_chr_pos=128:in_v_chr_pos=128"
            scale = graph.add("scale", args)
            rgb = graph.add("format", "pix_fmts=rgb24")
            sink = graph.add("buffersink")
            source.link_to(scale)
            scale.link_to(rgb)
            rgb.link_to(sink)
            graph.configure()
            previous = signature
        source.push(frame)
        yield sink.pull().to_image()


def _av_decode_errors(av_module):
    errors = []
    for candidate in (
        getattr(av_module, "AVError", None),
        getattr(av_module, "FFmpegError", None),
        getattr(getattr(av_module, "error", None), "FFmpegError", None),
    ):
        if isinstance(candidate, type) and issubclass(candidate, BaseException) and candidate not in errors:
            errors.append(candidate)
    return tuple(errors)


def _read_frames(source, config, factor, *, patch=2, count_tokens=None):
    def sample(times, duration, size):
        count = (size[0] // factor) * (size[1] // factor)
        return _sample(
            times, duration, config, tokens_per_patch=count, patch=patch, count_tokens=count_tokens
        )

    if isinstance(source, dict) and source.keys() & {"start", "end", "start_time", "end_time", "crop"}:
        raise InputValidationError("Video questions require the full video")
    if isinstance(source, dict) and "frames" in source:
        if source.keys() & {"path", "url", "data"}:
            raise InputValidationError("Supply either frames or a video file")
        frames, times = source["frames"], source.get("timestamps")
        duration = _duration(source.get("duration"), config)
        if (
            not isinstance(frames, list)
            or not frames
            or not isinstance(times, list)
            or len(times) != len(frames)
        ):
            raise InputValidationError("Every frame requires a timestamp")
        first = _image(frames[0], video_frame=True)
        size = _frame_size(*first.size, config["video_frame_max_pixels"], factor)
        chosen = sample(times, duration, size)
        selected = []
        for index in chosen:
            image = first if index == 0 else _image(frames[index], video_frame=True)
            if _frame_size(*image.size, config["video_frame_max_pixels"], factor) != size:
                raise InputValidationError("Video frames must have consistent dimensions")
            selected.append(image.resize(size, Image.Resampling.BICUBIC))
    else:
        import av

        decode_errors = _av_decode_errors(av)
        # Probe timestamps first. Decode only selected frames to RGB on the second pass.
        with _source(source, "video") as file:
            try:
                container = av.open(file, options={"protocol_whitelist": "pipe"})
            except (*decode_errors, EOFError, OSError) as exc:
                raise InputValidationError("Invalid or damaged video data") from exc
            with container:
                if not container.streams.video:
                    raise InputValidationError("No video stream found")
                stream = container.streams.video[0]
                seconds = (
                    float(stream.duration * stream.time_base)
                    if stream.duration and stream.time_base
                    else (container.duration or 0) / av.time_base
                )
                duration = _duration(round(seconds, 6), config)
                if (
                    isinstance(source, dict)
                    and "duration" in source
                    and abs(_duration(source["duration"], config) - duration) > 0.1
                ):
                    raise InputValidationError("Supplied duration disagrees with the video file")
                codec = stream.codec_context
                if not isinstance(codec.width, int) or not isinstance(codec.height, int):
                    raise InputValidationError("Invalid or damaged video data")
                size = _frame_size(codec.width, codec.height, config["video_frame_max_pixels"], factor)
                times = []
                try:
                    for frame in container.decode(stream):
                        if frame.time is None:
                            raise InputValidationError("Missing video frame timestamp")
                        times.append(round(frame.time, 6))
                except InputValidationError:
                    raise
                except (*decode_errors, EOFError, OSError) as exc:
                    raise InputValidationError("Invalid or damaged video data") from exc
                if not times:
                    raise InputValidationError("No video frames decoded")
                times = [t - times[0] for t in times]
                chosen = sample(times, duration, size)
                try:
                    container.seek(0, stream=stream)
                    picks = set(chosen)
                    decoded = (frame for i, frame in enumerate(container.decode(stream)) if i in picks)
                    selected = list(_rgb_frames(decoded, size))
                except InputValidationError:
                    raise
                except (*decode_errors, EOFError, OSError) as exc:
                    raise InputValidationError("Invalid or damaged video data") from exc
                if len(selected) != len(chosen):
                    raise InputValidationError("The decoded frames do not match the video timestamps")
    return selected, [times[i] for i in chosen], duration


def prepare_video(processor, source, config, *, count_tokens=None):
    factor = processor.patch_size * processor.merge_size
    patch = processor.temporal_patch_size
    frames, times, duration = _read_frames(source, config, factor, patch=patch, count_tokens=count_tokens)
    chunk = config.get("video_processor_chunk_frames", 32)
    if chunk < patch or chunk % patch:
        raise ValueError("Video chunk size must align with temporal patches")
    pixels, groups = [], 0
    for start in range(0, len(frames), chunk):
        video = torch.from_numpy(np.stack(frames[start : start + chunk])).permute(0, 3, 1, 2)
        batch = processor(
            videos=[video],
            do_sample_frames=False,
            do_resize=False,
            return_tensors="pt",
            return_metadata=False,
        )
        t, height, width = batch["video_grid_thw"][0].tolist()
        groups += t
        pixels.append(batch["pixel_values_videos"])
    count = height * width // processor.merge_size**2
    if math.ceil(len(times) / patch) != groups:
        raise ValueError("Invalid video grid produced by video processor")
    if groups * count > config["video_max_tokens"]:
        raise InputValidationError("Video exceeds the token limit")
    prefix = _video_prefix(times, duration, patch, count)
    grid = batch["video_grid_thw"].new_tensor([[groups, height, width]])
    features = {"pixel_values_videos": torch.cat(pixels), "video_grid_thw": grid}
    return features, prefix, duration
