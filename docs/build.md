# 部署指南

<div align="center">
  <strong>简体中文</strong>　/　<a href="en/build.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="requests.md">请求与响应格式</a>　·　<a href="api.md">API 指南</a>　·　<a href="validation.md">示例验证</a>
</div>

## 运行环境

以下构建步骤适用于 GGUF。使用 Safetensors 时，请按 [PyTorch 快速开始](safetensors-quickstart_CN.md)安装依赖并下载权重，可直接用 Python 运行 [结构化示例](requests.md#structured-json)或[启动 API 服务](api.md#启动服务)。

```sh
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/structured/text.json
```

GGUF 使用 uv 管理构建依赖。首次使用前，请准备与计算平台匹配的驱动和开发工具，并在运行项目的终端中检查以下命令。

| 操作系统 | 计算平台 | 系统开发环境 | 检查命令 |
| --- | --- | --- | --- |
| Linux | NVIDIA GPU | NVIDIA 驱动、CUDA Toolkit 和 C++ 构建工具 | `nvidia-smi`、`nvcc --version`、`c++ --version` |
| Windows | NVIDIA GPU | NVIDIA 驱动、CUDA Toolkit、x64 C++ 构建工具和 Windows SDK | `nvidia-smi`、`nvcc --version`、`where.exe cl` |
| macOS | Apple Silicon | Metal 和系统命令行开发工具 | `xcode-select -p`、`clang++ --version` |

**Linux**　启动脚本优先使用已配置的 CUDA 编译器。如果终端找不到 `nvcc`，脚本会依次检查 `CUDAToolkit_ROOT`、`CUDA_HOME`、`CUDA_PATH` 和 `/usr/local/cuda`。对于其他安装位置，请将以下路径替换为实际的 CUDA Toolkit 目录。

```sh
export CUDA_HOME="/path/to/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

**Windows**　安装 C++ 构建工具时，选择“使用 C++ 的桌面开发”，并勾选 x64 编译工具和 Windows SDK。安装 CUDA Toolkit 后，从开始菜单打开开发者 PowerShell，确认终端使用 x64 目标架构。完成 uv 配置后，可按[首次构建与恢复](#首次构建与恢复)检查环境。

**macOS**　如尚未安装命令行开发工具，请执行 `xcode-select --install`，完成安装后重新打开终端。

## 视频处理环境

Safetensors 使用 PyTorch 环境中的 PyAV 解码视频。GGUF 使用 `ffmpeg` 解码画面，使用 `ffprobe` 读取媒体信息。运行 GGUF 视频示例前，请安装包含这两个工具的 FFmpeg，并确认以下命令均可执行。仅使用文本或图像时可跳过此步骤。

```sh
ffmpeg -version
ffprobe -version
```

## 安装 uv

运行 `uv --version` 检查 uv 是否已安装。若已安装，请直接[创建项目环境](#创建项目环境)。首次安装可按操作系统选择以下命令，其他安装方式见 [uv 官方安装指南](https://docs.astral.sh/uv/getting-started/installation/)。

**Linux**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**macOS（Homebrew）**

```sh
brew install uv
```

**Windows PowerShell（WinGet）**

```powershell
winget install --id=astral-sh.uv -e
```

安装后重新打开终端，运行 `uv --version` 确认安装成功。

## 创建项目环境

进入包含 [requirements.txt](../requirements.txt) 的项目根目录。以下命令依次创建 `.venv` 环境、激活环境、安装依赖并检查兼容性。

**Linux 和 macOS**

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

如果 PowerShell 限制运行激活脚本，可在执行 `uv venv` 后直接指定项目中的 Python 解释器。启动脚本会自动查找项目环境中的构建工具。

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
uv pip check --python .\.venv\Scripts\python.exe
```

安装完成后，可在准备权重前运行[离线检查](validation.md#自动化验证)，验证示例文件、请求生成和结果校验逻辑。

## 依赖下载方式

离线运行 Safetensors 时，请将分词器和预处理文件放在权重目录下的 `native/` 中，或用 `--processor_path` 指定目录。默认依次选择 CUDA、MPS、CPU，也可用 `--device` 手动指定。

默认安装命令使用 uv 配置的包索引。下载较慢时，可将安装步骤替换为以下命令，通过清华大学 PyPI 镜像安装依赖。该选项仅对本次安装生效。

```sh
uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
uv pip check
```

在离线环境中，请将与目标操作系统和处理器架构匹配的依赖文件（`.whl`）放入与项目目录同级的 `wheels/` 文件夹。在已激活的项目环境中执行以下命令。

```sh
uv pip install --no-index --find-links ../wheels -r requirements.txt
uv pip check
```

## 首次构建与恢复

在 Windows 开发者 PowerShell 中，先检查编译器、链接器、Windows SDK 和 CUDA 工具，再运行构建命令。此步骤无需模型权重。

```powershell
where.exe cl.exe link.exe rc.exe mt.exe
nvidia-smi -L
nvcc --version
.\run.cmd --build
```

如果首次配置中断且未生成构建工程，脚本会保留 `build\windows` 并在 `build\windows-retry` 中重试。若调整开发环境后仍出现相同的配置错误，请确认没有正在进行的构建，再将报错中指示的目录重命名后重试。以下示例保留原目录中的所有文件。

```powershell
$dir = ".\build\windows"
Rename-Item -LiteralPath $dir -NewName ((Split-Path $dir -Leaf) + "-backup-" + (Get-Date -Format yyyyMMdd-HHmmss))
.\run.cmd --build
```

若报错目录为 `build\windows-retry`，请将 `$dir` 改为对应路径。

## 复用项目环境

重新打开终端后，在项目根目录激活已有环境即可。依赖清单更新后，在已激活的环境中重新执行安装命令。

| 操作 | Linux 和 macOS | Windows PowerShell |
| --- | --- | --- |
| 激活环境 | `source .venv/bin/activate` | `.\.venv\Scripts\Activate.ps1` |
| 更新依赖 | `uv pip install -r requirements.txt` | `uv pip install -r requirements.txt` |
| 退出环境 | `deactivate` | `deactivate` |

在 Windows 上复用推理程序时，系统仍需能加载 CUDA 运行库。启动脚本会在当前进程中查找 `CUDA_PATH` 或 `CUDA_HOME` 下的 `bin` 和 `bin\x64` 目录。如果新终端提示缺少 CUDA 动态库，请将以下路径替换为实际安装目录，再运行示例。

```powershell
$env:CUDA_PATH = "D:\tools\cuda"
.\run.cmd
```

## 配置模型权重

文本、图像和视频共用同一份 [GGUF 权重](../README_CN.md#模型权重)。从 [SenseNova-Decision-4B-GGUF](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) 下载 `.gguf` 文件，在项目根目录下将其保存为 `model_gguf/model.gguf`。如果目录不存在，请先创建 `model_gguf` 文件夹。

若要直接使用其他位置的权重文件，请将示例中的路径替换为该文件的完整路径。启动脚本优先读取环境变量 `SENSENOVA_DECISION_MODEL` 指定的文件。

**Linux 和 macOS**

```sh
export SENSENOVA_DECISION_MODEL="/path/to/model.gguf"
./run.sh
```

**Windows PowerShell**

```powershell
$env:SENSENOVA_DECISION_MODEL = "D:\models\model.gguf"
.\run.cmd
```

## 执行推理

在项目根目录运行启动脚本。首次启动时，脚本将推理程序构建到 `build/` 目录。Windows 用户也可使用 `.\run.cmd --build` 单独完成构建。

| 输入 | Linux 和 macOS | Windows PowerShell |
| --- | --- | --- |
| [默认请求](../request.json) | `./run.sh` | `.\run.cmd` |
| [收件城市一致](../examples/matched.json) | `./run.sh examples/matched.json` | `.\run.cmd examples\matched.json` |
| [识别钓鱼邮件](../examples/email.json) | `./run.sh examples/email.json` | `.\run.cmd examples\email.json` |
| [客服请求分流](../examples/support.json) | `./run.sh examples/support.json` | `.\run.cmd examples\support.json` |
| [审核工具调用](../examples/tool_review.json) | `./run.sh examples/tool_review.json` | `.\run.cmd examples\tool_review.json` |
| [面单复核](../examples/text.json) | `./run.sh examples/text.json` | `.\run.cmd examples\text.json` |
| [结构化文本](../examples/structured/text.json) | `./run.sh examples/structured/text.json` | `.\run.cmd examples\structured\text.json` |
| [图像](../examples/image.json) | `./run.sh examples/image.json` | `.\run.cmd examples\image.json` |
| [视频](../examples/video.json) | `./run.sh examples/video.json` | `.\run.cmd examples\video.json` |

不指定文件时，启动脚本读取中文[默认请求](../request.json)。传入 `-` 时，从标准输入读取请求。推理结果写入标准输出，构建日志和错误信息写入标准错误。

## 保存推理结果

**Linux 和 macOS**

```sh
./run.sh examples/text.json > result.json
```

**Windows PowerShell**

```powershell
.\run.cmd examples\text.json | Set-Content -Encoding utf8 result.json
```

## 第三方组件

GGUF 推理程序基于 [llama.cpp](../src/llama.cpp) 构建。相关许可信息见 [llama.cpp 许可文件](../src/llama.cpp/LICENSE)、[依赖许可文件](../src/llama.cpp/licenses)及[第三方组件目录](../src/llama.cpp/vendor)。

## 上下文设置

PyTorch 和 GGUF 默认使用模型的 256K 上下文上限，实际可用长度取决于任务和可用内存。多个问题分别处理，`usage.input_tokens` 显示总和。如需降低运行上限，可在启动前设置 `SENSENOVA_DECISION_MAX_CTX`，例如在 Bash 中执行 `export SENSENOVA_DECISION_MAX_CTX=16384`，在 PowerShell 中执行 `$env:SENSENOVA_DECISION_MAX_CTX = "16384"`。修改后重启服务或重新加载模型。

- 输入超长时，可缩短输入，或在任务和内存允许的范围内调高运行上限。
- 推理时内存不足，请先缩短文本、减少图片或缩短视频。调低上限可以提前拒绝大请求，不会自动截断输入。
- 权重加载时内存不足，请释放内存或更换设备。调低上下文不会减小权重。

### GGUF 服务的上下文复用

GGUF worker 在请求之间最多保留一个推理上下文，每道题都清空 KV 缓存和循环状态。`SENSENOVA_DECISION_MAX_RETAINED_CTX` 控制可保留的实际容量，默认 **4352 tokens**。容量不足时，worker 先释放旧上下文再扩容。超过常驻上限的上下文可供本次请求的多道题使用，请求结束或出错时释放。每题仍按 `SENSENOVA_DECISION_MAX_CTX` 和模型限制检查。调低常驻上限可以减少请求间的显存占用，但长题推理时仍需足够的峰值显存。

新建时会在单题输入长度上加 64，再向上对齐到 256，申请值受单题上限约束。llama.cpp 还会将上下文容量向上对齐到 256。在默认设置下，4096 tokens 的输入会新建并复用容量为 4352 的上下文。若将常驻上限设为 4096，这个新建的上下文会在请求结束时释放。已有容量足够时可直接复用。

经常处理 16K 输入且显存充足时，可在启动前执行 `export SENSENOVA_DECISION_MAX_RETAINED_CTX=16640`（Bash）或 `$env:SENSENOVA_DECISION_MAX_RETAINED_CTX = "16640"`（PowerShell）。请使用正整数，留空或取消设置可恢复默认值。修改后重启 worker。
