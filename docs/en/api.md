# HTTP API

<div align="center">
  <a href="../api.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../../README.md">Overview</a>　·　<a href="build.md">Setup</a>　·　<a href="requests.md">Requests and responses</a>　·　<a href="validation.md">Validation</a>
</div>

## Start the service

Follow the [quick start](../../README.md#quick-start) to prepare the weights and dependencies for your chosen backend. Start one service from the project root. It loads one set of weights. Stop it before switching backends.

**GGUF on Linux and macOS**

```sh
./run.sh --api
```

**GGUF on Windows PowerShell**

```powershell
.\run.cmd --api
```

**Safetensors with the [PyTorch environment](../safetensors-quickstart.md) active**

```sh
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --port 18777
```

The service listens on `127.0.0.1:18777` by default. The GGUF launcher builds the inference executable if needed. Once the model has loaded and completed warm-up, the terminal prints a JSON message containing `"event": "ready"`. Keep the service running and send requests from a second terminal. Press `Ctrl+C` to stop the service.

## Send a request

Run these commands from the project root. In Windows PowerShell, replace `curl` with `curl.exe`.

```sh
curl -sS http://127.0.0.1:18777/health
curl -sS -H "Content-Type: application/json" --data-binary "@examples/en/request.json" http://127.0.0.1:18777/v1/decisions
```

The health check should return `{"status":"ok"}`. The second command submits the [parcel sorting request](../../examples/en/request.json). The response should contain `review` in `answers.route.choice`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check readiness |
| `GET` | `/v1/models` | Read the model name |
| `GET` | `/docs` | Retrieve the OpenAPI specification |
| `POST` | `/v1/decisions` | Submit one or more decision tasks |
| `POST` | `/v1/systemone` | Alias for `/v1/decisions` |
| `POST` | `/v1/decide` | Submit a single choice using `state`, `question` and `options` |

The main endpoint accepts UTF-8 JSON. See [Requests and responses](requests.md) for the structure of `state` and `questions`. Responses include the model name in `model`, results keyed by question ID in `answers` and token counts in `usage`. Native HTTP responses also include queueing and inference time in milliseconds in `wall_ms`.

## Structured JSON

Send `state` and `questions`. The optional `model` field defaults to `SenseNova-Decision`. To set it explicitly, use `"model": "SenseNova-Decision"`. See [Structured JSON](requests.md#structured-json).

```sh
curl -sS -H "Content-Type: application/json" --data-binary "@examples/en/structured/text.json" http://127.0.0.1:18777/v1/decisions
```

Structured requests with `assets` or `box` require the `SenseNova-Danger-Zone-Images: true` header. On Linux or macOS, upload one image using multipart as shown below. The first part, `request`, contains the JSON. The asset’s `part` names the file field, and `state.photo` contains the image ID.

```sh
curl -sS http://127.0.0.1:18777/v1/decisions \
  -H 'SenseNova-Danger-Zone-Images: true' \
  -F 'request={"model":"SenseNova-Decision","state":{"photo":"p-7ab3"},"assets":{"p-7ab3":{"type":"image","part":"photo_file"}},"questions":{"parcel":{"type":"box","instructions":"the red parcel"}}};type=application/json' \
  -F 'photo_file=@examples/assets/parcels.jpg;type=image/jpeg'
```

Read the four normalized edges from `answers.parcel.box`. Each file field belongs to one asset. For JSON uploads, use `format` and `data_base64`. Each image can be up to 16 MiB and the structured HTTP request body can be up to 32 MiB. For `Content-Encoding: zstd`, install `zstandard` on the server.

## Gradio demo

The same [demo script](../../gradio_app.py) runs on macOS and Linux. From the project root, activate the [uv environment](build.md#create-the-project-environment) and run `uv pip install -r requirements-gradio.txt`. Choose a command based on where the model runs.

| Inference mode | Launch command | Setup |
| --- | --- | --- |
| Local GGUF | `./run.sh --gradio --lang en` | Follow the [setup guide](build.md) to prepare the runtime and weights. The demo loads the model once and reuses it for subsequent requests. |
| Local Safetensors | `python gradio_app.py --safetensors ./models/SenseNova-Decision-4B --lang en` | Run in an environment with the PyTorch inference dependencies installed. |
| Existing API | `./run.sh --gradio --api http://127.0.0.1:18777 --lang en` | Reuse a running GGUF or Safetensors service. Gradio sends native requests without loading a second copy of the weights. |

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) or append `--open` to launch the browser on the host machine. Image, Text and Video use the same editor.

1. Under **State**, select an example or **Blank task** and edit the shared input. Replacing a JPEG, PNG or MP4 keeps your questions. Set up the [video tools](build.md#video-tools) for your backend.
2. Under **Questions**, select a question or choose **Add question**. Give each question a unique **Question ID**, select a **Type**, write **Instructions** and set **Criteria** where applicable.
3. Select **Run inference** to submit all questions with the same State in one request. **Answers** lists the results in question order, keyed by Question ID. Expand **Full response** to view the raw JSON.

| Type | Input | How to configure |
| --- | --- | --- |
| Choice | Text, image, video | Enter 2–255 options, each with a unique ID and a description. |
| Score | Text, image, video | Define 2–10 levels from low to high, starting at 0. |
| Noul | Text, image, video | Write a statement. Set both `false` and `true` criteria or leave both blank. |
| Box | Image | Describe the object to locate. Multiple boxes are numbered in question order. Toggle **Show original** to compare. |
| Temporal Grounding | Video | Describe the event to locate. The timeline shows the predicted start and end times. |

The [label review example](../../examples/en/text.json) in **Text** submits `issue` (Choice), `loaded` (Noul) and `verification` (Score) together. **Image** combines Choice with Box, which uses `bbox` in native requests. **Video** combines Choice with Temporal Grounding. Select **Reset** to restore the selected example’s input and questions.

In API mode, text and selected files are sent to the specified service. The demo listens on the loopback interface by default. Use `--port 7861` to change the page port. The interface and examples default to English. Add `--lang zh` for Chinese. To access a Linux server via SSH, run `ssh -N -L 7860:127.0.0.1:7860 user@server` on your computer, replacing `user@server` with your SSH login.

Press `Ctrl+C` to close the demo and its local model process. An independently started API service stays running.

## Python examples

Run the [text](../../examples/api_text.py), [image](../../examples/api_image.py) or [video](../../examples/api_video.py) script from the project root. The shared [Python client](../../examples/api_client.py) calls `POST /v1/decisions` and prints the full response. Omit `--lang en` for Chinese examples.

| Request file | Command and example result |
| --- | --- |
| [Label review](../../examples/en/text.json) | `python examples/api_text.py --lang en`<br>`issue.choice` is `address`, `loaded.noul` is close to 0 and `verification.score` is close to 2. |
| [Parcel position](../../examples/en/image.json) | `python examples/api_image.py --lang en`<br>`position.choice` is `left` and `parcel.bbox` contains normalized coordinates. |
| [Parcel sequence](../../examples/en/video.json) | `python examples/api_video.py --lang en`<br>`sequence.choice` is `blue_red_yellow` and `red_parcel.segment` gives the time interval in seconds. |
| [Email screening](../../examples/en/email.json) | `python examples/api_text.py email --lang en`<br>`category.choice` is `phishing`. |
| [Support routing](../../examples/en/support.json) | `python examples/api_text.py support --lang en`<br>`intent.choice` is `freeze_card`. |
| [Tool call review](../../examples/en/tool_review.json) | `python examples/api_text.py tool_review --lang en`<br>`decision.choice` is `block`. |
| [Mismatched destinations](../../examples/en/request.json) | `python examples/api_text.py route --lang en`<br>`route.choice` is `review`. |
| [Matching destinations](../../examples/en/matched.json) | `python examples/api_text.py matched --lang en`<br>`route.choice` is `sort`. |

Read the fields shown above under `answers`. To use another server, add `--api http://127.0.0.1:18800` with your host and port. The client adds the endpoint path.

### Change the text and read the predicted probability

The support example has six possible intents. Use `--state` to replace the customer message while keeping the question and labels. The following request returns `installments`.

```sh
python examples/api_text.py support --lang en --state "Can I pay this credit card bill in six monthly installments?"
```

You can also call `predict` directly from Python. This example prints the chosen label and its probability.

```python
from examples.api_client import load_example, predict

payload = load_example("support.json", lang="en")
payload["state"] = "Can I pay this credit card bill in six monthly installments?"
answer = predict(payload)["answers"]["intent"]
label = answer["choice"]
print(label, answer["probabilities"][label])
```

### Use your own image or video

Provide a JPEG or PNG with `--image` or an MP4 with `--video`. Use `--target` to describe the object or event. With only `--target`, the scripts use the bundled media. The client uploads the file. Configure the [video tools](build.md#video-tools) on the server.

```sh
python examples/api_image.py --image examples/assets/parcels.jpg --target "The red parcel"
python examples/api_video.py --video examples/assets/conveyor.mp4 --target "The red parcel crossing the frame"
```

With `--target`, each script submits a single question. Read the bounding box from `answers.object.bbox`, with coordinates normalized by image width and height. For video, `answers.event.segment` contains the start and end times in seconds.

## Media inputs

Upload media with the request or refer to files that the server can access. Send multiple images in the `images` array or one video. The request size limit and per-question context limit still apply. Object localization requires exactly one image. For video inference, configure the [video tools](build.md#video-tools) on the server.

| Input | Field | Value |
| --- | --- | --- |
| Image | `images[0]` | Data URL beginning with `data:image/png;base64,` or `data:image/jpeg;base64,` |
| Video | `videos[0].data` | Data URL beginning with `data:video/mp4;base64,` |
| Frames | `videos[0].frames` | Array of image data URLs with an equally long `timestamps` array and a total `duration`. All times are in seconds. |
| Server file | `images[0].path` or `videos[0].path` | By default, paths are relative to the project root and must resolve inside `examples/assets/`. |

With the default settings, submit the [image](../../examples/en/image.json) and [video](../../examples/en/video.json) examples directly.

```sh
curl -sS -H "Content-Type: application/json" --data-binary "@examples/en/image.json" http://127.0.0.1:18777/v1/decisions
curl -sS -H "Content-Type: application/json" --data-binary "@examples/en/video.json" http://127.0.0.1:18777/v1/decisions
```

You can also upload a Base64 image and read the bounding box with the Python client.

```python
import base64
from pathlib import Path

from examples.api_client import predict

image = Path("examples/assets/parcels.jpg").read_bytes()
payload = {
    "state": {"photo": "img_0"},
    "assets": {
        "img_0": {
            "type": "image",
            "format": "jpeg",
            "data_base64": base64.b64encode(image).decode("ascii"),
        }
    },
    "questions": {"parcel": {"type": "box", "instructions": "the red parcel"}},
}
print(predict(payload)["answers"]["parcel"]["box"])
```

Read each result from `answers` using its question ID. A request can contain both `bbox` and `box` questions. Each retains its own coordinate format regardless of question order.

| Question type | Result field | Coordinates |
| --- | --- | --- |
| `bbox` | `bbox` | Normalized `x1`, `y1`, `x2`, `y2` |
| `box` | `box` | Normalized `left`, `top`, `right`, `bottom` |
| `temporal_grounding` | `segment`, `start_time`, `end_time` | Start and end times in seconds |

For compatibility, `assets` requests that use only `bbox` for object localization still return `box`. Use `images` with `bbox` to receive `x1`, `y1`, `x2` and `y2` consistently.

For `multipart/form-data`, put the JSON in the `request` field. In `assets`, replace `data_base64` for each file with `part` and set its value to the form field name for that file. The server does not fetch remote media.

## Service options

Append options to the launch command. To change the port, run `./run.sh --api --port 18800` or `.\run.cmd --api --port 18800` and use the same port on the client.

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address. Restrict network access if the service accepts remote clients. |
| `--port` | `18777` | HTTP port |
| `--model-dir` | `model_gguf/` | Directory containing `model.gguf`. An explicit value overrides `SENSENOVA_DECISION_MODEL`. |
| `--safetensors` | Unset | Local `model.safetensors` file or its directory. Mutually exclusive with `--model-dir`. |
| `--device` | `auto` | Safetensors device. Also accepts `cuda`, `mps` or `cpu`. |
| `--processor-path` | Unset | Local tokenizer and processor directory for Safetensors |
| `--model-name` | `SenseNova-Decision` | Base served model name (`SenseNova-Decision` or `sensenova-decision-4b`; only this single route is exposed unless `--enable-profile-routes` is set) |
| `--profile` | `raw` | Safetensors default output profile: `raw` (alias: `default`) or `decisive`. Every decision response reports its active profile via `X-SenseNova-Profile`, `X-SenseNova-Profile-Config-Sha256`, and (when `decisive` is active) `X-SenseNova-Noul-Rule` and `X-SenseNova-Box-Confidence-Rule` headers |
| `--enable-profile-routes` | Unset | When enabled, also expose `<model-name>-raw` and `<model-name>-decisive` locked routes on Safetensors endpoints (JSON `"profile"` fields remain rejected with `400` unless `--allow-request-profile` is also set) |
| `--cuda-graph` | `auto` | Safetensors single-question CUDA Graph mode (`auto`, `lazy` or `off`; `SENSENOVA_CUDA_GRAPH` overrides this flag when set in the environment); `auto` pre-warms 5 common 1D buckets prior to binding the port (defaults to `off` when quantization is active) |
| `--block-bidirectional` | `auto` | Safetensors shared-state block-bidirectional attention for `N >= 2` multi-question requests (`auto`, `on`, or `off`; `SENSENOVA_BLOCK_BIDIRECTIONAL` overrides this flag); `auto` stays disabled on stock non-causal checkpoints, `N = 1` always keeps the native 24-GDN + 8-Full-Attention path, and forcing `on` enables Shared-KV block-bidirectional execution for `N >= 2` (eager by default to avoid 3D graph-pool OOM on 32 GiB GPUs; see `block_bidirectional` in `/health`) |
| `--no-fast-kernels` | Unset | Disable Safetensors FLA autotuner cache seeding, decoder-layer BF16 prefill fusions, and shared-state block-bidirectional attention for `N >= 2` questions (independent of single-question `--cuda-graph`) |
| `--allow-request-profile` | Unset | Allow per-request `"profile"` field overrides on the base route (conflicts with `-raw` / `-decisive` suffix-locked routes return `400`) |
| `--image-max-pixels` | `1638400` | Safetensors default image pixel budget (defaults to checkpoint/bundled `1638400` / `1.64M`; supports high-resolution up to `3276800` / `3.28M`). Individual JSON requests may also pass `"image_max_pixels"`. |
| `--coarse-to-fine` | Unset | Enable opt-in whole-image-first two-stage Coarse-to-Fine localization refinement by default on Safetensors endpoints (applies to single-image `bbox` / `box` questions). Individual requests may also pass `"coarse_to_fine": true`, a configuration object (`enabled` defaults to `true` when omitted), or `false` / `{"enabled": false}` to disable. |
| `--max-forward-passes` | Unset | Optional server-controlled hard cap on total forward passes per request across all questions and refinement passes (cannot be overridden by request payloads). When unset, every question retains one base pass and only optional refinement passes are capped at `16`. |
| `--media-root` | Unset | By default, paths are relative to the project root and access is limited to `examples/assets/`. When set, both path resolution and access are confined to the specified directory. |
| `--max-request-mib` | `256` | Maximum body size in MiB before and after gzip or zstd decompression. The same limit applies to the combined image bytes after resolving native references. Structured requests also have a 32 MiB cap. |
| `--max-inflight` | `64` | Maximum simultaneous requests. A single model process runs inference sequentially. |
| `--ready-file` | Unset | Write the bind address, port and process information to a JSON file after warm-up. |

For the bundled video, use `"path": "examples/assets/conveyor.mp4"` with the default settings. When the service starts with `--media-root examples/assets`, use `"path": "conveyor.mp4"`.

## Test the service

With the service running and the uv environment active, run the following command to check all five tasks. Omit `--video` to test only text and images.

```sh
python tests/smoke.py --lang en --api http://127.0.0.1:18777 --video
```

For errors, check `detail` in the response. Status `400` indicates a malformed request or missing structured image header, `413` an oversized body and `415` an unsupported content type or encoding. Some native input limits return `422`. For `503`, wait for the number of seconds in `Retry-After` before trying again.
