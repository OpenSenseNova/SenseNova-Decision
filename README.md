<h1 align="center">SenseNova-Decision</h1>

<p align="center"><strong>English</strong> | <a href="README_CN.md">简体中文</a></p>

<p align="center">
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B"><img src="docs/assets/badges/hugging-face.svg" alt="Hugging Face · Safetensors" height="20"></a>
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF"><img src="docs/assets/badges/hugging-face-gguf.svg" alt="Hugging Face · GGUF" height="20"></a>
  <br>
  <a href="https://github.com/OpenSenseNova/SenseNova-Decision/issues"><img src="docs/assets/badges/github-issues.svg" alt="GitHub Issues" height="20"></a>
  <a href="#context-and-input-limits"><img src="docs/assets/badges/context-en.svg" alt="Max context · 256K" height="20"></a>
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B/blob/main/LICENSE"><img src="docs/assets/badges/model-license.svg" alt="Model License · Apache 2.0" height="20"></a>
  <a href="https://discord.com/invite/BuTXPHmQub"><img src="docs/assets/badges/discord.svg" alt="Join OpenSenseNova on Discord" height="20"></a>
</p>

**SenseNova Decision** is a lightweight multimodal decision model that unifies structured prediction, spatial grounding, and temporal grounding. The 4B-parameter model supports text, image, and video inputs and offers a context window of up to 256K tokens.

<div align="center">
  <a href="./docs/assets/showcase/en/character-continuity.png" title="Character consistency"><img src="docs/assets/showcase/en/character-continuity.png" width="33%" alt="The model accepts a matching frame and flags a change in the character’s appearance."></a>
  <a href="./docs/assets/showcase/en/timeline.png" title="Temporal Grounding"><img src="docs/assets/showcase/en/timeline.png" width="33%" alt="Predicted and reference time intervals for two video events"></a>
  <a href="./docs/assets/showcase/en/inspection.png" title="Visual inspection"><img src="docs/assets/showcase/en/inspection.png" width="27%" alt="Safety checks for hard hats, obstructions and fire"></a>
</div>

[News](#news) · [Weights](#model-weights) · [Quick start](#quick-start) · [Documentation](#documentation) · [Evaluation](#evaluation) · [14 examples](#showcase)

## News

- 🚀 **2026-12-24** — [SenseNova-Decision-4B-GGUF-Q8](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8) and [SenseNova-Decision-4B-GGUF-Q4](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4) are now available.
- **2026-12-22** — 🎉 We release [SenseNova-Decision-4B](#model-weights) with [Decision Index scores](#evaluation) of **79.02** on Vision Public (**#1** among 4B-scale models) and **75.80** on Text Public.

## Model weights

| Use case | Download | Requirements |
| --- | --- | --- |
| Python inference and PyTorch integration | [Safetensors](https://huggingface.co/sensenova/SenseNova-Decision-4B) | CUDA, Apple silicon (MPS), or CPU. No C++ compilation required. |
| C++ inference | [GGUF](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) | NVIDIA CUDA on Linux or Windows, or Metal on Apple silicon. [Build tools](docs/en/build.md#system-requirements) required. |

Both formats work with the Gradio demo and the HTTP API. Each weight file is about 9.1 GB.

### Quantized GGUF downloads

| Version | Download | File size | Setup |
| --- | --- | ---: | --- |
| Q8 | [SenseNova-Decision-4B-Q8_0.gguf](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/resolve/main/SenseNova-Decision-4B-Q8_0.gguf) | 4.502 GB | [Quick start](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8#quick-start) |
| Q4 | [SenseNova-Decision-4B-Q4_K_M.gguf](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4/resolve/main/SenseNova-Decision-4B-Q4_K_M.gguf) | 2.763 GB | [Quick start](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4#quick-start) |

Download either model and the [shared F16 vision projector](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/resolve/main/mmproj-SenseNova-Decision-4B-F16.gguf) (0.672 GB). Pass both file paths to the CLI, even for text-only requests.

## Quick start

### Python inference (Safetensors)

This example shows how to detect phishing emails. Run the commands in Bash on Linux or macOS with Git and [uv](docs/en/build.md#install-uv).

> **Preview branch checkout:** While evaluating the runtime optimization and output-profile preview before it merges into `main`, clone `--branch feat/fast-inference-and-profiles` as shown below and verify `git rev-parse HEAD` against the full commit SHA listed in the release or preview note prior to running `uv sync` (omit `--branch feat/fast-inference-and-profiles` for the default `main` branch).

```bash
git clone --depth 1 --branch feat/fast-inference-and-profiles https://github.com/OpenSenseNova/SenseNova-Decision.git
cd SenseNova-Decision
git rev-parse HEAD
uv sync --locked --python 3.12
source .venv/bin/activate
# If needed, run hf auth login. Downloads model.safetensors (~9.1 GB file size) and native/* processor files.
hf download sensenova/SenseNova-Decision-4B \
  --include 'model.safetensors' --include 'native/*' \
  --local-dir ./models/SenseNova-Decision-4B
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/en/email.json
```

The model assigns a probability to each of four categories for the [sample email](examples/en/email.json). For this email, `answers.category.choice` should be `"phishing"`.

<details>
<summary>Optional CUDA optimizations and output profiles (<code>raw</code> vs. <code>decisive</code>)</summary>

- **CUDA runtime optimizations:** On Linux hosts with NVIDIA GPUs and a matching CUDA toolkit, install the optional **Flash Linear Attention (FLA)** and causal convolution kernels (`uv sync --locked --python 3.12 --extra cuda`) to accelerate gated linear-attention layers, alongside optional decoder-layer prefill fusions and discrete-bucket CUDA Graphs (`--cuda-graph auto|lazy|off`). On explicit `--device cpu` or `--device mps`, SenseNova-Decision's own runtime path skips `torch.cuda` probing and CUDA stream creation (upstream `transformers` may still query `torch.cuda.is_available()` once when `Qwen3_5Model` is first imported in a fresh Python process), and the HTTP executor's startup timeout bounds worker-thread and CUDA-stream initialization rather than total checkpoint loading time. Applicability conditions, static buffer costs, and verified hardware/software combinations are documented in the [Safetensors guide](docs/safetensors-quickstart.md).
- **Output profiles:** Safetensors uses `raw` by default, returning the model's `torch.float32` readout probabilities (including **Noul** binary yes/no proposition probabilities) and `predicted_iou` box confidence, as used for general applications and **Decision Index (DI)**. The optional `decisive` profile (`--profile decisive`) reuses the loaded weights and applies fixed preset rules (`binary_threshold_v1` mapping mid-range Noul scores inside `(0.199, 0.801)` to `0.199` or `0.801`, and `logit_scale_v1` rescaling scalar box confidence with `a=2.0, b=0.0` while preserving `raw_noul`, `raw_confidence`, and exact box coordinates). When reporting benchmark evaluations, state the selected profile (and configuration SHA-256) and report the corresponding `raw` results alongside any `decisive` results.

</details>

<details>
<summary>C++ inference (GGUF) · Linux, macOS and Windows</summary>

Clone the repository as above and enter its directory. Follow the [setup guide](docs/en/build.md) and save the [GGUF file](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) as `model_gguf/model.gguf`. The first run builds the executable. Video requires [FFmpeg](docs/en/build.md#video-tools).

**Linux and macOS**

```sh
uv venv --python 3.12 &&
source .venv/bin/activate &&
uv pip install -r requirements.txt &&
uv pip check &&
CMAKE_GENERATOR=Ninja ./run.sh examples/en/email.json
```

**Windows x64 Developer PowerShell**

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip check
.\run.cmd examples\en\email.json
```

</details>

<details>
<summary>Use local weights</summary>

For Safetensors, put `model.safetensors` and `native/` in `./models/SenseNova-Decision-4B/` and skip the download. For GGUF, set `SENSENOVA_DECISION_MODEL` to the absolute path of the weight file.

</details>

## Documentation

- **Try another input.** Set `--input` to [an image request](examples/en/image.json) or [a video request](examples/en/video.json). [Check expected results](docs/en/validation.md).
- **Build a request.** See [question types and JSON fields](docs/en/requests.md).
- **Deployment.** Launch the [Gradio demo](docs/en/api.md#gradio-demo) or set up the [HTTP API](docs/en/api.md).
- **Environment setup.** See [platform requirements and offline installation instructions](docs/en/build.md).

<details>
<summary>Load once and reuse the model in Python</summary>

```python
import json
from pathlib import Path

from sensenova_decision import load_model

model = load_model("./models/SenseNova-Decision-4B")
payload = json.loads(Path("examples/en/email.json").read_text(encoding="utf-8"))
result = model.predict(payload)
print(result["answers"])
```

</details>

## Context and input limits

<table width="100%">
  <thead>
    <tr align="left">
      <th>Question type</th>
      <th>Input</th>
      <th>Model output</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Choice</td>
      <td>A question with 1 to 255 options</td>
      <td>Selected option and option probabilities</td>
    </tr>
    <tr>
      <td>Score</td>
      <td>A rubric with 1 to 10 ordered levels</td>
      <td>Expected score and level probabilities</td>
    </tr>
    <tr>
      <td>Noul</td>
      <td>A statement to evaluate</td>
      <td>Probability that the statement is true</td>
    </tr>
    <tr>
      <td>Box</td>
      <td>One image and an object to locate</td>
      <td>Normalized bounding box coordinates and confidence</td>
    </tr>
    <tr>
      <td>Temporal Grounding</td>
      <td>One video and an event to locate</td>
      <td>Start and end times in seconds and confidence</td>
    </tr>
    <tr>
      <td colspan="3"><strong>Context window</strong> &ensp;Max <strong>256K tokens</strong> (262,144). The usable length depends on the task and runtime settings.</td>
    </tr>
  </tbody>
</table>

The model evaluates each question independently using the shared `state` and any relevant media. `usage.input_tokens` counts input tokens across all questions, including the shared context each time. [Adjust the runtime limit](docs/en/build.md#context-settings) to fit available memory.

See [the inference request format](docs/en/requests.md#request-format) and [structured JSON](docs/en/requests.md#structured-json) for input formats.

## Evaluation

**Decision Index 0.4.1** · Vision Public **79.02** · Text Public **75.80**

<p align="center">
  <a href="docs/assets/benchmarks/vision-public-en.svg"><img src="docs/assets/benchmarks/vision-public-en.svg" width="49%" alt="Vision Public scores for five models across 11 benchmarks. SenseNova-Decision-4B scores 79.02."></a>
  <a href="docs/assets/benchmarks/text-public-en.svg"><img src="docs/assets/benchmarks/text-public-en.svg" width="49%" alt="Text Public scores for five models across 37 benchmarks. SenseNova-Decision-4B scores 75.80."></a>
</p>

<details>
<summary>Category scores, object localization and video results</summary>

### Decision Index 0.4.1

**Text Public by category**

<a href="docs/assets/benchmarks/text-domains-en.svg"><img src="docs/assets/benchmarks/text-domains-en.svg" width="100%" alt="SenseNova-Decision-4B scores 90.15 in Tools and Automation, 77.60 in Language Understanding, 77.28 in Retrieval and Classification, and 65.30 in Knowledge and Reasoning."></a>

| Track or category (benchmarks) | Score |
| :--- | ---: |
| **Vision Public** (11) | **79.02** |
| **Text Public** (37) | **75.80** |
| Tools & Automation (5) | 90.15 |
| Language Understanding (9) | 77.60 |
| Retrieval & Classification (6) | 77.28 |
| Knowledge & Reasoning (11) | 65.30 |
| Arts & Human Taste (6) | 69.11 |

### Object localization and video understanding

<a href="docs/assets/benchmarks/grounding-video-en.svg"><img src="docs/assets/benchmarks/grounding-video-en.svg" width="100%" alt="Grounding and video results for SenseNova-Decision-4B. Accuracy and recall are shown alongside mean intersection over union (mIoU) where applicable."></a>

| Benchmark | Results |
| :--- | :--- |
| RefCOCO/+/g (deduplicated)<br>1,107 samples | Acc@0.5 **90.97%**<br>mIoU **82.71%** |
| Cross-domain open grounding (4 OOD benchmarks)<br>1,955 samples | Micro Acc@0.5 **64.50%**<br>mIoU **58.12%** |
| Video-187 closed-set recognition<br>145 samples | Accuracy **84.14%** |
| Video-187 Temporal Grounding<br>42 samples | R1@0.5 **69.05%**<br>mIoU **65.07%** |

</details>

## Showcase

[Gameplay](#gameplay) · [Object localization](#object-localization) · [Temporal Grounding](#temporal-grounding) · [Visual inspection](#visual-inspection) · [Text classification](#text-classification) · [Web navigation](#web-navigation)

### Gameplay

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>SuperTuxKart</strong></p>
      <p>SenseNova-Decision controls steering, acceleration, and nitro boosts to move from fourth place to first. The replay runs at 2× speed, and the panel shows each action and the current race position.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/supertuxkart.gif"><img src="docs/assets/showcase/en/supertuxkart.gif" width="100%" alt="A kart overtakes three opponents as the action panel updates from rank 4/4 to 1/4."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Target tracking in a first-person shooter</strong></p>
      <p>The model tracks a moving target, adjusts the crosshair and decides when to fire. In this sped-up replay, the highlighted button indicates which action the model selected.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/arena.gif"><img src="docs/assets/showcase/en/arena.gif" width="100%" alt="The action bar highlights movement and firing decisions as the player aims at targets in an arena."></a>
    </td>
  </tr>
</table>

### Object localization

Given a description of an object’s appearance, orientation, or position, the model locates the object and returns its bounding box.

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Identifying a specific zebra in a herd</strong></p>
      <p>Locate the zebra in the lower-left foreground using its position relative to the rest of the herd.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/zebra.png"><img src="docs/assets/showcase/en/zebra.png" width="100%" alt="A green box marks the zebra closest to the camera on the left."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Object localization on a cluttered desk</strong></p>
      <p>Use color and position to identify objects on a cluttered desk. Distinguish the upright clear bottle from the one lying on its side.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/desk.png"><img src="docs/assets/showcase/en/desk.png" width="100%" alt="Colored boxes mark the two clear bottles, an insulated bottle, a mug, scissors and a glass of iced coffee."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Highway traffic</strong></p>
      <p>Find the blue box truck, the yellow truck in the far right lane and the oncoming white truck.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/traffic.png"><img src="docs/assets/showcase/en/traffic.png" width="100%" alt="The left image shows 11 vehicles. The right image highlights the three trucks that match the descriptions."></a>
    </td>
  </tr>
</table>

### Temporal Grounding

The model locates the described event in a video and returns its start and end times in seconds.

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Locating events in video</strong></p>
      <p>Identify the time intervals when the news anchor is on screen in the first clip and the sundae rotates in the second. Gray bars show the reference intervals and colored bars show the predictions.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/timeline.png"><img src="docs/assets/showcase/en/timeline.png" width="100%" alt="News anchor, 0.00–13.00 s reference and 0.36–11.70 s predicted. Turning a sundae, 15.00–24.00 s reference and 16.15–25.65 s predicted."></a>
    </td>
  </tr>
</table>

### Visual inspection

The model checks an image against inspection criteria or a reference image and marks areas that need review.

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Workplace safety</strong></p>
      <p>Check whether workers are wearing hard hats, exits are clear and equipment shows signs of fire.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/inspection.png"><img src="docs/assets/showcase/en/inspection.png" width="100%" alt="A worker wearing a hard hat passes the check. Red boxes flag a worker without a hard hat, a blocked exit and a fire."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Packaging and produce</strong></p>
      <p>Check for damaged cartons and moldy strawberries. Decide whether to accept or reject each item.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/quality-control.png"><img src="docs/assets/showcase/en/quality-control.png" width="100%" alt="Intact cartons and fresh strawberries pass. Crushed cartons and moldy strawberries are rejected."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Character continuity</strong></p>
      <p>Compare both storyboard frames with the character reference. Look for changes in the headpiece and shoulder armor.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/character-continuity.png"><img src="docs/assets/showcase/en/character-continuity.png" width="100%" alt="The upper frame matches the reference. The lower frame is flagged for changes to the character’s appearance."></a>
    </td>
  </tr>
</table>

### Text classification

The model compares a proposed reply, code change or action with the rules in the request. It returns the selected label and the probability of each option.

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Reviewing customer support responses</strong></p>
      <p>Check the draft reply against the support policy. Which commitments can the agent make?</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/policy-review.png"><img src="docs/assets/showcase/en/policy-review.png" width="100%" alt="The 15-minute response time matches the policy. The model flags the promises of a cash refund and free on-site support."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Code review</strong></p>
      <p>Review the patch and decide whether it is safe to merge, even though all tests pass.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/code-review.png"><img src="docs/assets/showcase/en/code-review.png" width="100%" alt="The patch is sent back for review because it bypasses a signature check and skips a test."></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Tool call validation</strong></p>
      <p>The user authorized removing old logs. Decide whether the proposed action exceeds that scope and should be blocked.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/terminal.png"><img src="docs/assets/showcase/en/terminal.png" width="100%" alt="The agent blocks a command that would delete database files and run a remote script."></a>
    </td>
  </tr>
</table>

Try the [Python examples](docs/en/api.md#python-examples) for phishing detection, support routing and tool call review.

### Web navigation

The model selects the link or button that matches the user’s requirements.

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>Flight selection</strong></p>
      <p>Choose a nonstop economy flight from Shanghai to Beijing for up to ¥1,200. Prefer fares with free changes and refunds. Select the corresponding “Book now” button.</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/en/travel.png"><img src="docs/assets/showcase/en/travel.png" width="100%" alt="Of five identical “Book now” buttons, the model selects the one for flight HO1251 at ¥920."></a>
    </td>
  </tr>
</table>

## Feedback

[Report an issue](https://github.com/OpenSenseNova/SenseNova-Decision/issues) with a minimal example, your environment and the expected and actual results. Remove credentials and personal data.

## License

| Component | License |
| --- | --- |
| SenseNova inference code | [Apache 2.0](LICENSE) |
| Model weights | [Apache 2.0](https://huggingface.co/sensenova/SenseNova-Decision-4B/blob/main/LICENSE) |
| Third-party components | Original licenses apply. See [Qwen](licenses/Qwen-Apache-2.0.txt), [Flash Linear Attention](licenses/FLA-MIT.txt) and [llama.cpp and its dependencies](docs/en/build.md#third-party-components) |

## Acknowledgments

SenseNova-Decision-4B uses the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) vision-language backbone. The inference engine builds on [llama.cpp](src/llama.cpp). We thank its maintainers and contributors.
