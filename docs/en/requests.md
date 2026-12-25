# Requests and responses

<div align="center">
  <a href="../requests.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../../README.md">Overview</a>　·　<a href="build.md">Setup</a>　·　<a href="api.md">API guide</a>　·　<a href="validation.md">Validation</a>
</div>

## Request format

Send `state` and `questions`. The optional `model` field defaults to `SenseNova-Decision`. To set it explicitly, use `"model": "SenseNova-Decision"`. With native media fields such as `images` or `videos`, provide at least two options for Choice and two levels for Score.

| Field | Type | Purpose |
| --- | --- | --- |
| `state` | String, object or array | Shared input |
| `questions` | Object | Tasks keyed by question ID |
| `images` | Array of strings | Images encoded as Base64 data URLs |
| `videos` | Array | Video inputs, including local file paths |

Use `type` to specify the question type and `instructions` to describe the question, object or event. The `criteria` field defines the options, conditions or scoring levels.

| Question type | `type` | Input requirements |
| --- | --- | --- |
| Choice | `choice` | 1 to 255 options keyed by ID |
| Score | `score` | 1 to 10 levels, ordered from lowest to highest |
| Noul | `noul` | A statement to evaluate |
| Box | `bbox` | One image with `image` set to `0` |
| Temporal Grounding | `temporal_grounding` | One video with `video` set to `0` |

The [HTTP API](api.md#media-inputs) also accepts `box` for object localization, server file paths and file uploads.

Text and images share the model context for each question. Requests that exceed the available context return an error. Use fewer or smaller images, or [adjust the runtime limit](build.md#context-settings) if memory permits.

For native requests, supply images in order in `images`. To place them explicitly, include one `<image>` per image in `state`. For legacy PyTorch inputs, an option description may contain a bare `<image>` when `state` contains exactly one matching `(key) description` with one space after the closing parenthesis. Native GGUF options do not support this syntax. Both backends support image asset IDs in Structured JSON `criteria`. In native PyTorch requests, use `<image:1>` and `<image:2>` to refer to the first and second entries in `images`.

## Structured JSON

GGUF, Safetensors and HTTP support `choice`, `score`, `noul` and `box` by default. Select weights at launch.

The [structured example](../../examples/en/structured/text.json) asks three questions about one order. Use a string, object or array for `state`. Supply a nonempty `questions` object keyed by question ID. Each question has a `type` and accepts a string, object or array as `instructions`.

| `type` | Input | Result under the same ID in `answers` |
| --- | --- | --- |
| `choice` | A `criteria` object with 1–255 options. A `null` description uses the option name. | `choice` gives the most probable option, alongside `probabilities` and `confidence`. |
| `score` | An ordered `criteria` array with 1–10 levels. | `score` gives the expected value, alongside `confidence`. The original descriptions in `legend` and the values in `probabilities` share string keys starting at `"0"`. |
| `noul` | Omit `criteria` or describe either or both outcomes under `"true"` and `"false"`. | Under the default `raw` profile, `noul` gives the probability of a true answer (no separate confidence field). Under the opt-in `decisive` profile, `noul` holds the threshold decision score alongside `raw_noul` (original probability), `noul_rule`, `threshold`, `tie_breaks_true`, and `decisive_floor`. |
| `box` | Use exactly one image reference across `state` and this question’s `instructions`. Omit `criteria`. | `box` contains normalized `left`, `top`, `right` and `bottom` coordinates. Under `raw`, the answer includes `confidence` (predicted IoU, three-field shape); under `decisive`, `confidence` holds the logit-scaled score alongside `raw_confidence`, `confidence_type="logit_scaled_iou"`, and `confidence_rule="logit_scale_v1"`. |

Put images in the top-level `assets` object. In `{"photo":"p-7ab3"}`, the string value `p-7ab3` is the image ID. References match whole strings or substrings in the values of `state`, `instructions` and `criteria`. Object keys are skipped. Reference every asset. Each occurrence uses part of the question’s context budget, including repeated references and those in the shared `state`. Choose IDs that cannot occur accidentally in the text.

In `assets["p-7ab3"]`, supply `format` (`png`, `jpg` or `jpeg`) and put plain Base64 without a data URL prefix in `data_base64`. If present, `type` must be `"image"`. Use still images with each side at most 1568 pixels. [HTTP uploads](api.md#structured-json) also support multipart.

Submit video separately using the [native example](../../examples/en/video.json). Omit `model` and use `videos` and `temporal_grounding`.

Structured responses contain only `model`, `answers` and `usage`. With one option or level, `confidence` is 1.

## Choice

The [sorting request](../../examples/en/request.json) lists Hangzhou on the order and Suzhou on the label. The parcel needs manual review. The Question ID is `route`. Use `criteria` to map 1 to 255 option IDs to descriptions.

```json
{
  "state": "The parcel is intact and the barcode is readable. The destination on the order is Hangzhou. The shipping label says Suzhou.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Repack a damaged parcel. For an intact parcel, send it for manual review if the cities on the label and order differ. Otherwise, sort it as usual. What should happen to this parcel?",
      "criteria": {
        "sort": "Sort as usual",
        "review": "Send for manual review",
        "repack": "Repack the parcel"
      }
    }
  }
}
```

The model selects `review` in `answers.route.choice`. Read the probability of each option from `answers.route.probabilities` and the confidence in the decision from `answers.route.confidence`.

The [second request](../../examples/en/matched.json) changes only the destination on the shipping label. Compare the two files to see how that change affects the decision.

| Order | Label | Predicted option | Action |
| --- | --- | --- | --- |
| Hangzhou | Suzhou | `review` | Manual review |
| Hangzhou | Hangzhou | `sort` | Sort as usual |

## Multiple questions about a record

The [inspection record](../../examples/en/text.json) describes a mismatch, a replacement label and a second scan. One request identifies the issue, checks for loading confirmation and scores progress.

| Question type | Question ID | Example output |
| --- | --- | --- |
| Choice (`choice`) | `issue` | `choice` is `address` because the cities differ. |
| Noul (`noul`) | `loaded` | `noul` is about 0.00030. The record contains no loading confirmation. |
| Score (`score`) | `verification` | `score` is about 1.99819. A second scan confirmed that the corrected label matches the order. |

Under the default `raw` profile, `noul` gives the probability that a statement is true (when the `decisive` profile is explicitly selected, `noul` holds the threshold decision score while `raw_noul` preserves the original probability). You can omit `criteria` or provide descriptions under `"false"` and `"true"`.

For a `score` question, list 1 to 10 levels in `criteria` from lowest to highest. The response maps zero-based level numbers to descriptions in `legend` and gives each level a probability in `probabilities`. The example assigns 0 for identifying the mismatch, 1 for printing the replacement and 2 for verifying it. The expected score is `0 × p(0) + 1 × p(1) + 2 × p(2)`.

## Object localization

The [image request](../../examples/en/image.json) asks for both the position of the red parcel and a bounding box. The model returns `left` in `answers.position.choice`.

![Three parcels on the sorting line, with the red parcel on the left](../../examples/assets/parcels.jpg)

For a `bbox` task, provide one image, set `"image": 0` and describe the target in `instructions`. In this example, `answers.parcel.bbox` gives the following normalized coordinates.

```json
{
  "x1": 0.075,
  "y1": 0.156,
  "x2": 0.342,
  "y2": 0.632
}
```

The image origin is at the top left. The points `(x1, y1)` and `(x2, y2)` mark the top-left and bottom-right corners of the box. Multiply each x value by the image width and each y value by the image height to obtain pixel coordinates.

Use [locate.py](../../examples/locate.py) to build a localization request from a PNG or JPEG file. Read the result from `answers.object.bbox`.

**Linux and macOS**

```sh
python3 examples/locate.py --image examples/assets/parcels.jpg "the red parcel" | ./run.sh -
```

**Windows PowerShell**

```powershell
python examples\locate.py --image examples\assets\parcels.jpg "the red parcel" | .\run.cmd -
```

## Temporal Grounding

In the [video request](../../examples/en/video.json), the [8-second clip](../../examples/assets/conveyor.mp4) shows blue, red and yellow parcels in sequence. The red parcel enters the frame at about 2 seconds and leaves at about 6 seconds.

For a `temporal_grounding` task, provide one video, set `"video": 0` and describe the event in `instructions`. A request can include either `videos` or `images`. The command line accepts an absolute path or a path relative to the working directory in `videos[0].path`. For HTTP requests, see [Media inputs](api.md#media-inputs).

| Response field | Example output | Meaning |
| --- | --- | --- |
| `answers.sequence.choice` | `blue_red_yellow` | Order of the parcels |
| `answers.red_parcel.segment` | `[1.71, 5.15]` | Predicted start and end times in seconds |
| `answers.red_parcel.normalized_segment` | `[0.213, 0.644]` | Predicted endpoints as fractions of the video duration |
| `answers.red_parcel.duration` | `8.0` | Duration of the video in seconds |

Use [locate.py](../../examples/locate.py) to build a request for a local video. Read the result from `answers.event.segment`.

**Linux and macOS**

```sh
python3 examples/locate.py --video examples/assets/conveyor.mp4 "From the moment the red parcel enters on the left until it completely exits on the right" | ./run.sh -
```

**Windows PowerShell**

```powershell
python examples\locate.py --video examples\assets\conveyor.mp4 "From the moment the red parcel enters on the left until it completely exits on the right" | .\run.cmd -
```

## Response fields

| Field | Meaning |
| --- | --- |
| `model` | `SenseNova-Decision` |
| `answers` | Structured predictions keyed by question ID |
| `usage.input_tokens` | Total input tokens across all questions |
| `usage.output_tokens` | Number of generated tokens. A direct structured prediction can return 0. |
| `wall_ms` | Queueing and inference time in milliseconds, included only in native HTTP responses |

## Interpreting confidence

| Question type | How to read the result |
| --- | --- |
| Choice | `confidence` measures how far the highest option probability rises above a uniform distribution. For `n` options the formula is `(p_max − 1/n) / (1 − 1/n)`. |
| Score | `score` is the expected value. Confidence rises as the distribution concentrates around the most probable level. |
| Noul | Under the default `raw` profile, `noul` is the probability that the statement is true; values near 0.5 indicate uncertainty, and there is no separate confidence field. Under `decisive`, `noul` is the threshold decision score produced by `noul_rule`, while `raw_noul` preserves the original probability. |
| Box | Under `raw`, `predicted_iou` estimates the intersection over union of the predicted and reference boxes (returned in `confidence` on structured `box`). Under `decisive`, `confidence` holds the logit-scaled score with `confidence_type="logit_scaled_iou"` and `confidence_rule="logit_scale_v1"`, while `raw_confidence` preserves the original predicted IoU. |
| Temporal Grounding | `predicted_temporal_iou` estimates the intersection over union of the predicted and reference time intervals. |

For native localization tasks, `confidence_type` identifies the metric and `confidence` holds the value. Use `raw` outputs for probability calibration metrics, and set task-specific decision thresholds using labeled data representative of the intended use.
