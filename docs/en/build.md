# Setup

<div align="center">
  <a href="../build.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../../README.md">Overview</a>　·　<a href="requests.md">Requests and responses</a>　·　<a href="api.md">API guide</a>　·　<a href="validation.md">Validation</a>
</div>

## System requirements

The build steps below apply to GGUF. For Safetensors, follow the [PyTorch quick start](../safetensors-quickstart.md) to install dependencies and download the weights. Use Python to run the [structured example](requests.md#structured-json) or [start the API service](api.md#start-the-service).

```sh
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/en/structured/text.json
```

For GGUF, use uv to create an isolated environment and install the build dependencies. Install the drivers and system tools for your platform, then run the checks in the same terminal you will use for inference.

| System | Hardware | Required tools | Checks |
| --- | --- | --- | --- |
| Linux | NVIDIA GPU | NVIDIA driver, CUDA Toolkit and C++ build tools | `nvidia-smi`, `nvcc --version`, `c++ --version` |
| Windows | NVIDIA GPU | NVIDIA driver, CUDA Toolkit, x64 C++ build tools and Windows SDK | `nvidia-smi`, `nvcc --version`, `where.exe cl` |
| macOS | Apple silicon | Metal and Command Line Tools | `xcode-select -p`, `clang++ --version` |

**Linux** uses the configured CUDA compiler first. If the shell cannot find `nvcc`, the launcher checks `CUDAToolkit_ROOT`, `CUDA_HOME`, `CUDA_PATH` and `/usr/local/cuda` in order. For a different installation, substitute the path to your CUDA Toolkit below.

```sh
export CUDA_HOME="/path/to/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

**Windows** requires the *Desktop development with C++* workload, including the x64 compiler and Windows SDK. After installing the CUDA Toolkit, open Developer PowerShell from the Start menu and confirm that it targets x64. After setting up uv, follow [First build and recovery](#first-build-and-recovery) to check the tools.

**macOS** users can install Command Line Tools with `xcode-select --install`. Reopen the terminal once installation finishes.

## Video tools

Safetensors uses PyAV in the PyTorch environment to decode video. GGUF uses `ffmpeg` to decode frames and `ffprobe` to read metadata. For GGUF video inference, install both on the machine running inference and check that these commands work. Skip this step for text and image inputs.

```sh
ffmpeg -version
ffprobe -version
```

## Install uv

Run `uv --version` to check for an existing installation. If it succeeds, [create the project environment](#create-the-project-environment). Otherwise, use the command for your system or follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

**Linux**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**macOS with Homebrew**

```sh
brew install uv
```

**Windows PowerShell with WinGet**

```powershell
winget install --id=astral-sh.uv -e
```

Reopen your terminal and run `uv --version` to confirm the installation.

## Create the project environment

From the directory containing [requirements.txt](../../requirements.txt), create and activate `.venv`, install dependencies and check compatibility.

**Linux and macOS**

```sh
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

**Windows PowerShell**

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip check
```

If PowerShell blocks activation scripts, create the environment with `uv venv` and point uv directly to its Python interpreter. The launcher can find the build tools in the project environment.

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
uv pip check --python .\.venv\Scripts\python.exe
```

You can now run the [offline tests](validation.md#automated-tests) to check the example files, request handling and output validation before obtaining the weights.

## Package mirrors and offline installation

For offline Safetensors inference, keep the tokenizer and processor files in `native/` alongside the weights or pass their directory to `--processor_path`. Use `--device` to override automatic device selection (CUDA, MPS, then CPU).

By default, uv uses its configured package index. If downloads are slow, use the Tsinghua University PyPI mirror for this installation.

```sh
uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
uv pip check
```

For offline installation, put wheel files (`.whl`) for the target system and processor architecture in a `wheels/` directory alongside the project directory. Run the following commands with the environment active.

```sh
uv pip install --no-index --find-links ../wheels -r requirements.txt
uv pip check
```

## First build and recovery

In Windows Developer PowerShell, check the compiler, linker, Windows SDK and CUDA tools before building. This step runs without model weights.

```powershell
where.exe cl.exe link.exe rc.exe mt.exe
nvidia-smi -L
nvcc --version
.\run.cmd --build
```

If the first configuration stops before it creates the build project, the launcher preserves `build\windows` and retries in `build\windows-retry`. If the same configuration error persists after fixing the environment, make sure no build is running. Rename the directory in the error message and retry. This example keeps the original files.

```powershell
$dir = ".\build\windows"
Rename-Item -LiteralPath $dir -NewName ((Split-Path $dir -Leaf) + "-backup-" + (Get-Date -Format yyyyMMdd-HHmmss))
.\run.cmd --build
```

If the error names `build\windows-retry`, set `$dir` to that path instead.

## Reuse the environment

When you open a new terminal, activate the existing environment in the project root. Reinstall dependencies when the requirements change.

| Operation | Linux and macOS | Windows PowerShell |
| --- | --- | --- |
| Activate | `source .venv/bin/activate` | `.\.venv\Scripts\Activate.ps1` |
| Update | `uv pip install -r requirements.txt` | `uv pip install -r requirements.txt` |
| Deactivate | `deactivate` | `deactivate` |

On Windows, the executable still needs access to CUDA runtime libraries. The launcher checks the `bin` and `bin\x64` directories under `CUDA_PATH` or `CUDA_HOME` for the current process. If a new terminal reports a missing CUDA library, set the installation path before running the example.

```powershell
$env:CUDA_PATH = "D:\tools\cuda"
.\run.cmd examples\en\request.json
```

## Model weights

Text, image and video tasks share the same [GGUF weights](../../README.md#model-weights). Download the `.gguf` file from [SenseNova-Decision-4B-GGUF](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) and save it as `model_gguf/model.gguf` in the project root. Create the `model_gguf` directory if it is missing.

To keep the weights elsewhere, set `SENSENOVA_DECISION_MODEL` to the full file path. This setting takes precedence over the default path.

**Linux and macOS**

```sh
export SENSENOVA_DECISION_MODEL="/path/to/model.gguf"
./run.sh examples/en/request.json
```

**Windows PowerShell**

```powershell
$env:SENSENOVA_DECISION_MODEL = "D:\models\model.gguf"
.\run.cmd examples\en\request.json
```

## Run inference

Run the launcher from the project root. On the first run it builds the executable under `build/`. Windows users can also build separately with `.\run.cmd --build`.

| Input | Linux and macOS | Windows PowerShell |
| --- | --- | --- |
| [Mismatched destinations](../../examples/en/request.json) | `./run.sh examples/en/request.json` | `.\run.cmd examples\en\request.json` |
| [Matching destinations](../../examples/en/matched.json) | `./run.sh examples/en/matched.json` | `.\run.cmd examples\en\matched.json` |
| [Email screening](../../examples/en/email.json) | `./run.sh examples/en/email.json` | `.\run.cmd examples\en\email.json` |
| [Support routing](../../examples/en/support.json) | `./run.sh examples/en/support.json` | `.\run.cmd examples\en\support.json` |
| [Tool call review](../../examples/en/tool_review.json) | `./run.sh examples/en/tool_review.json` | `.\run.cmd examples\en\tool_review.json` |
| [Label review](../../examples/en/text.json) | `./run.sh examples/en/text.json` | `.\run.cmd examples\en\text.json` |
| [Structured text](../../examples/en/structured/text.json) | `./run.sh examples/en/structured/text.json` | `.\run.cmd examples\en\structured\text.json` |
| [Image](../../examples/en/image.json) | `./run.sh examples/en/image.json` | `.\run.cmd examples\en\image.json` |
| [Video](../../examples/en/video.json) | `./run.sh examples/en/video.json` | `.\run.cmd examples\en\video.json` |

Without a file argument, the launcher reads the Chinese [default request](../../request.json). Use `-` to read a request from standard input. Results go to standard output. Build logs and errors go to standard error.

## Save results

**Linux and macOS**

```sh
./run.sh examples/en/text.json > result.json
```

**Windows PowerShell**

```powershell
.\run.cmd examples\en\text.json | Set-Content -Encoding utf8 result.json
```

## Third-party components

The GGUF inference engine uses [llama.cpp](../../src/llama.cpp). See its [license](../../src/llama.cpp/LICENSE), [dependency licenses](../../src/llama.cpp/licenses) and [third-party components](../../src/llama.cpp/vendor).

## Context settings

PyTorch and GGUF default to the model’s 256K context limit. The usable length depends on the task and available memory. Questions run separately, so `usage.input_tokens` reports their sum. To set a 16K limit before startup, run `export SENSENOVA_DECISION_MAX_CTX=16384` in Bash or `$env:SENSENOVA_DECISION_MAX_CTX = "16384"` in PowerShell. Restart the service or reload the model after changing the setting.

- If the input is too long, shorten it or raise the runtime limit within the task and memory constraints.
- If inference runs out of memory, shorten the text or video or use fewer images. A lower limit rejects large requests earlier without truncating them.
- If loading the weights fails for lack of memory, free memory or switch devices. A smaller context cannot reduce the size of the weights.

### GGUF context reuse

Each GGUF worker keeps at most one inference context between requests and clears the KV cache and recurrent state before every question. `SENSENOVA_DECISION_MAX_RETAINED_CTX` limits the actual capacity it can keep. The default is **4352 tokens**. When the context is too small, the worker frees it before allocating a larger one. Questions in the same request can share an oversized context. The worker frees it when the request finishes or fails. The model limits and `SENSENOVA_DECISION_MAX_CTX` still apply per question. A lower retention limit can reduce idle memory use, but long inputs still require enough peak memory.

For a new context, the worker adds 64 tokens to the question length, rounds up to a multiple of 256 and caps the requested size at the per-question limit. llama.cpp also rounds the context capacity up to a multiple of 256. With the defaults, a 4096-token question allocates a reusable 4352-token context. Setting the retention limit to 4096 releases that new context after the request. If an existing context already fits the question, the worker can reuse it directly.

For frequent 16K inputs and sufficient memory, run `export SENSENOVA_DECISION_MAX_RETAINED_CTX=16640` in Bash or `$env:SENSENOVA_DECISION_MAX_RETAINED_CTX = "16640"` in PowerShell before startup. Use a positive integer. Unset the variable or leave it empty to restore the default. Restart the worker after changes.
