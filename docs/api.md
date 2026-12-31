# API 服务

<div align="center">
  <strong>简体中文</strong>　/　<a href="en/api.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="build.md">部署指南</a>　·　<a href="requests.md">请求与响应格式</a>　·　<a href="validation.md">示例验证</a>
</div>

## 启动服务

按[快速开始](../README_CN.md#快速开始)准备所选权重和依赖，在项目根目录启动一个后端。服务只加载一份权重，切换后端时先停止原服务。

**GGUF，Linux 和 macOS**

```sh
./run.sh --api
```

**GGUF，Windows PowerShell**

```powershell
.\run.cmd --api
```

**Safetensors，已激活 [PyTorch 环境](safetensors-quickstart_CN.md)**

```sh
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --port 18777
```

服务默认监听 `127.0.0.1:18777`。GGUF 启动脚本会按需构建推理程序。模型加载和预热完成后，终端输出的 JSON 中会出现 `"event": "ready"`。保持当前终端运行，在另一个终端发送请求。按 `Ctrl+C` 停止服务。

## 发送请求

在项目根目录运行以下命令。Windows PowerShell 请将 `curl` 替换为 `curl.exe`。

```sh
curl -sS http://127.0.0.1:18777/health
curl -sS -H "Content-Type: application/json" --data-binary "@request.json" http://127.0.0.1:18777/v1/decisions
```

健康检查应返回 `{"status":"ok"}`。第二条命令提交[分拣决策示例](../request.json)，响应中的 `answers.route.choice` 应为 `review`（人工复核）。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/health` | 检查服务是否就绪 |
| `GET` | `/v1/models` | 查询模型名称 |
| `GET` | `/docs` | 获取 OpenAPI 文档 |
| `POST` | `/v1/decisions` | 提交一个或多个决策任务 |
| `POST` | `/v1/systemone` | 与 `/v1/decisions` 等价 |
| `POST` | `/v1/decide` | 提交包含 `state`、`question` 和 `options` 的单项选择请求 |

主接口接收 UTF-8 编码的 JSON。按[请求与响应格式](requests.md)填写 `state` 和 `questions`。响应中的 `model` 为模型名称，`answers` 按问题 ID 返回结果，`usage` 记录输入和输出的词元数。原生 HTTP 响应另含 `wall_ms`，记录排队和推理总耗时，单位为毫秒。

## Structured JSON

请求包含 `state` 和 `questions`。`model` 默认为 `SenseNova-Decision`，可省略或显式传入 `"model": "SenseNova-Decision"`。参见[结构化请求](requests.md#structured-json)。

```sh
curl -sS -H "Content-Type: application/json" --data-binary "@examples/structured/text.json" http://127.0.0.1:18777/v1/decisions
```

带 `assets` 或 `box` 的结构化请求必须设置 `SenseNova-Danger-Zone-Images: true`。以下命令在 Linux 或 macOS 上用 multipart 上传单张图片。第一部分 `request` 是 JSON，`part` 指向对应的文件字段，`state.photo` 直接填写图片 ID。

```sh
curl -sS http://127.0.0.1:18777/v1/decisions \
  -H 'SenseNova-Danger-Zone-Images: true' \
  -F 'request={"model":"SenseNova-Decision","state":{"photo":"p-7ab3"},"assets":{"p-7ab3":{"type":"image","part":"photo_file"}},"questions":{"parcel":{"type":"box","instructions":"红色包裹"}}};type=application/json' \
  -F 'photo_file=@examples/assets/parcels.jpg;type=image/jpeg'
```

在 `answers.parcel.box` 读取归一化的四条边。每个文件字段对应一个资产。也可直接在 JSON 中使用 `format` 和 `data_base64`。单张图片最多 16 MiB，结构化HTTP 请求体最多 32 MiB。使用 `Content-Encoding: zstd` 时，服务端需安装 `zstandard`。

## Gradio 交互演示

macOS 和 Linux 共用[演示脚本](../gradio_app.py)。在项目根目录激活 [uv 环境](build.md#创建项目环境)，执行 `uv pip install -r requirements-gradio.txt` 安装界面依赖。根据模型运行的位置选择一种启动方式。

| 推理方式 | 启动命令 | 权重与运行环境 |
| --- | --- | --- |
| 本机 GGUF | `./run.sh --gradio --lang zh` | 按[部署指南](build.md)准备本机环境与权重。启动时加载一次模型，页面请求复用该进程 |
| 本机 Safetensors | `python gradio_app.py --lang zh --safetensors ./models/SenseNova-Decision-4B` | 在已安装 PyTorch 推理依赖的环境中加载本地权重 |
| 已有 API | `./run.sh --gradio --lang zh --api http://127.0.0.1:18777` | 复用 GGUF 或 Safetensors 服务，Gradio 不会再加载一份权重。界面提交原生请求 |

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，或在启动命令末尾加上 `--open` 自动打开本机浏览器。图像、文本和视频使用相同的编辑流程。

1. 在 **State** 选择示例或「空白任务」，编辑所有问题共用的输入。可以上传 JPEG、PNG 或 MP4，更换文件会保留已编辑的问题。按后端配置[视频处理环境](build.md#视频处理环境)。
2. 在 **Questions** 中选择一道题，或点击「添加问题」。为每道题填写唯一的 **Question ID**，选择 **Type**，在 **Instructions** 中描述任务，并根据题型填写 **Criteria**。
3. 点击「运行推理」。所有问题随同一个 State 一次提交，**Answers** 按题目顺序显示各个 Question ID 的结果。展开「完整响应」可查看原始 JSON。

| Type | 适用输入 | 如何设置 |
| --- | --- | --- |
| Choice | 文本、图像、视频 | 填写 2 至 255 个选项，每个选项包含唯一 ID 和描述 |
| Score | 文本、图像、视频 | 从低到高定义 2 至 10 个等级，分值从 0 开始 |
| Noul | 文本、图像、视频 | 填写待判断的陈述。可同时指定 `false` 和 `true` 的条件，或都留空 |
| Box | 图像 | 描述要框选的物体。多个框按题目顺序编号，可勾选「查看原图」对照 |
| Temporal Grounding | 视频 | 描述要定位的事件，结果在时间轴上标出起止时间 |

例如，「文本」中的[面单复核](../examples/text.json)同时提交 `issue`（Choice）、`loaded`（Noul）和 `verification`（Score）。「图像」组合了 Choice 与 Box，原生请求中 Box 对应 `bbox`。「视频」组合了 Choice 与 Temporal Grounding。选择「还原示例」可恢复当前示例的输入和问题。

使用 API 时，输入文本和所选文件会随请求发送给指定的服务。页面默认仅在本机监听。可用 `--port 7861` 更改页面端口。界面与示例默认使用英文。添加 `--lang zh` 可切换为中文。通过 SSH 使用 Linux 服务器时，可在本机运行 `ssh -N -L 7860:127.0.0.1:7860 user@server`，将 `user@server` 替换为实际登录地址。

按 `Ctrl+C` 关闭演示。本机模型随演示退出，独立启动的 API 服务继续运行。

## Python 推理示例

在项目根目录运行[文本](../examples/api_text.py)、[图像](../examples/api_image.py)或[视频](../examples/api_video.py)脚本。共用的 [Python 客户端](../examples/api_client.py) 调用 `POST /v1/decisions` 并输出完整响应。加上 `--lang en` 可运行英文示例。

| JSON&nbsp;请求 | 运行命令与示例结果 |
| --- | --- |
| [面单复核](../examples/text.json) | `python examples/api_text.py`<br>`issue.choice` 为 `address`，`loaded.noul` 接近 0，`verification.score` 接近 2 |
| [包裹位置](../examples/image.json) | `python examples/api_image.py`<br>`position.choice` 为 `left`，`parcel.bbox` 给出归一化边界框 |
| [包裹经过顺序](../examples/video.json) | `python examples/api_video.py`<br>`sequence.choice` 为 `blue_red_yellow`，`red_parcel.segment` 给出起止秒数 |
| [识别钓鱼邮件](../examples/email.json) | `python examples/api_text.py email`<br>`category.choice` 为 `phishing` |
| [客服请求分流](../examples/support.json) | `python examples/api_text.py support`<br>`intent.choice` 为 `freeze_card` |
| [审核工具调用](../examples/tool_review.json) | `python examples/api_text.py tool_review`<br>`decision.choice` 为 `block` |
| [收件城市不一致](../request.json) | `python examples/api_text.py route`<br>`route.choice` 为 `review` |
| [收件城市一致](../examples/matched.json) | `python examples/api_text.py matched`<br>`route.choice` 为 `sort` |

表中的结果字段均位于 `answers` 下。要连接其他服务，在命令末尾加上 `--api http://127.0.0.1:18800`，将主机和端口替换为实际值。客户端自动补全接口路径。

### 更换文本并读取预测概率

客服分流示例包含六个候选意图。使用 `--state` 替换客户消息，保留原有问题和候选项。以下请求的预测类别为 `installments`（账单分期）。

```sh
python examples/api_text.py support --state "我想把这笔信用卡账单分六期还款，怎么办理？"
```

在自己的程序中，可以直接调用 `predict`。以下代码从响应中读取预测类别及该类别的概率。

```python
from examples.api_client import load_example, predict

payload = load_example("support.json")
payload["state"] = "我想把这笔信用卡账单分六期还款，怎么办理？"
answer = predict(payload)["answers"]["intent"]
label = answer["choice"]
print(label, answer["probabilities"][label])
```

### 使用自己的图像或视频

用 `--image` 指定 JPEG 或 PNG，用 `--video` 指定 MP4，并用 `--target` 描述目标或事件。只传 `--target` 时使用自带的示例文件。客户端会随请求上传文件，视频推理需在服务端配置[视频处理环境](build.md#视频处理环境)。

```sh
python examples/api_image.py --image examples/assets/parcels.jpg --target "红色包裹"
python examples/api_video.py --video examples/assets/conveyor.mp4 --target "红色包裹经过画面的时间段"
```

指定 `--target` 时，脚本只提交一个问题。图像结果在 `answers.object.bbox` 中，坐标按图像宽高归一化。视频结果在 `answers.event.segment` 中，依次为开始和结束时间，单位为秒。

## 媒体输入

以下为原生 HTTP 格式。图像和视频可随请求上传，也可使用服务端允许访问的媒体文件。每次请求可以包含多张图像或一段视频。请用 `images` 数组传入多张图像，遵守请求体大小限制和每题的上下文上限。图像定位仅支持单张图像。视频推理需要在服务端配置[视频处理环境](build.md#视频处理环境)。

| 输入方式 | 请求字段 | 内容 |
| --- | --- | --- |
| 图像 | `images[0]` | 以 `data:image/png;base64,` 或 `data:image/jpeg;base64,` 开头的 Data URL |
| 视频 | `videos[0].data` | 以 `data:video/mp4;base64,` 开头的 Data URL |
| 视频帧 | `videos[0].frames` | 图像 Data URL 数组，同时提供等长的 `timestamps` 数组和视频总时长 `duration`，单位为秒 |
| 服务端文件 | `images[0].path` 或 `videos[0].path` | 默认仅允许项目内 `examples/assets/` 下的文件，路径相对于项目根目录 |

使用默认配置时，可直接提交[图像示例](../examples/image.json)和[视频示例](../examples/video.json)。

```sh
curl -sS -H "Content-Type: application/json" --data-binary "@examples/image.json" http://127.0.0.1:18777/v1/decisions
curl -sS -H "Content-Type: application/json" --data-binary "@examples/video.json" http://127.0.0.1:18777/v1/decisions
```

也可以使用 Python 客户端上传 Base64 图片并读取目标框。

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
    "questions": {"parcel": {"type": "box", "instructions": "红色包裹"}},
}
print(predict(payload)["answers"]["parcel"]["box"])
```

按问题 ID 从 `answers` 读取结果。同一请求可以同时包含 `bbox` 和 `box`，每个问题保留各自的坐标格式，与问题顺序无关。

| 问题类型 | 结果字段 | 坐标含义 |
| --- | --- | --- |
| `bbox` | `bbox` | 归一化的 `x1`、`y1`、`x2`、`y2` |
| `box` | `box` | 归一化的 `left`、`top`、`right`、`bottom` |
| `temporal_grounding` | `segment`、`start_time`、`end_time` | 起止时间，单位为秒 |

为兼容已有调用，使用 `assets` 且图像定位问题全部为 `bbox` 时，服务仍返回 `box`。需要固定返回 `x1`、`y1`、`x2`、`y2` 时，请使用 `images` 和 `bbox`。

使用 `multipart/form-data` 时，将请求 JSON 放入 `request` 字段，并将 `assets` 中对应资源的 `data_base64` 替换为 `part`，其值为上传文件的表单字段名。服务不主动下载远程媒体。

## 服务配置

将参数追加到启动命令即可。例如，使用 `./run.sh --api --port 18800` 或 `.\run.cmd --api --port 18800` 更改端口，并在客户端使用相同的端口。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址。跨主机访问时，请在受控网络中配置访问控制 |
| `--port` | `18777` | HTTP 端口 |
| `--model-dir` | `model_gguf/` | 包含 `model.gguf` 的目录。显式指定时优先于 `SENSENOVA_DECISION_MODEL` |
| `--safetensors` | 未设置 | 指向本地 `model.safetensors` 或其所在目录，与 `--model-dir` 互斥 |
| `--device` | `auto` | Safetensors 设备，也可选 `cuda`、`mps` 或 `cpu` |
| `--processor-path` | 未设置 | Safetensors 本地分词和预处理文件目录 |
| `--model-name` | `SenseNova-Decision` | 基础服务模型名（`SenseNova-Decision` 或 `sensenova-decision-4b`；未开启 `--enable-profile-routes` 时仅暴露该单一名称） |
| `--profile` | `raw` | Safetensors 默认输出配置：`raw`（别名 `default`）或 `decisive`（强阈值配置）。每次推理响应通过 HTTP 头 `X-SenseNova-Profile`、`X-SenseNova-Profile-Config-Sha256`（以及 `decisive` 生效时的 `X-SenseNova-Noul-Rule` 和 `X-SenseNova-Box-Confidence-Rule`）标识本次实际执行的配置 |
| `--enable-profile-routes` | 未设置 | 显式开启后，在 Safetensors 模式下额外暴露 `<model-name>-raw` 与 `<model-name>-decisive` 锁定路由名（未同时开启 `--allow-request-profile` 时，请求体携带 `"profile"` 仍返回 `400`） |
| `--cuda-graph` | `auto` | Safetensors 单题 CUDA Graph 模式（`auto`、`lazy` 或 `off`，若设置了环境变量 `SENSENOVA_CUDA_GRAPH` 则以环境变量为准）；`auto` 在绑定端口前预热 5 个常用单题一维分桶，量化生效时默认 `off` |
| `--block-bidirectional` | `auto` | Safetensors 共享状态的多问题（`N >= 2`）分块双向注意力模式（`auto`、`on` 或 `off`，`SENSENOVA_BLOCK_BIDIRECTIONAL` 优先级最高）；标准非因果权重在 `auto` 下保持关闭，`N = 1` 单问始终走原生 24 层 GDN 因果 + 8 层 Full-Attention 全双向路径；强制 `on` 时仅对 `N >= 2` 共享前缀多问启用 Shared-KV 分块双向（默认 Eager，避免 32 GiB GPU 三维图池 OOM），生效状态见 `/health` 的 `block_bidirectional` |
| `--no-fast-kernels` | 未设置 | 禁用 Safetensors FLA 调优缓存预填、解码层 BF16 Prefill 融合算子与共享状态多问题分块双向注意力（不影响单题 `--cuda-graph`） |
| `--allow-request-profile` | 未设置 | 允许客户端在 Safetensors 请求体中传入 `"profile"` 覆盖基础模型名的默认配置（与 `-raw` / `-decisive` 后缀锁定路由冲突时返回 `400`） |
| `--image-max-pixels` | `1638400` | Safetensors 默认图像像素上限（默认沿用权重或内置 `1638400` / `1.64M`，可选高分辨率最高 `3276800` / `3.28M`）；也可在单个 JSON 请求中传入 `"image_max_pixels"` 覆盖 |
| `--coarse-to-fine` | 未设置 | 在 Safetensors 模式下默认启用全图优先两阶段 Coarse-to-Fine 定位细化（仅作用于单图 `bbox` / `box` 问题）；也可按请求传入 `"coarse_to_fine": true`、配置对象（省略 `enabled` 时默认启用）或 `false` / `{"enabled": false}` 显式关闭 |
| `--max-forward-passes` | 未设置 | 可选的服务端硬上限，限制单请求总前向次数（覆盖全部问题与精修前向，不可被请求体覆盖）。未设置时保留每题 1 次基础前向，仅将可选精修额外前向封顶为 `16` 次 |
| `--media-root` | 未设置 | 默认从项目根目录解析相对路径，仅允许访问 `examples/assets/` 内的文件。指定目录后，从该目录解析相对路径，且仅允许访问其中的文件 |
| `--max-request-mib` | `256` | 请求体大小上限，单位为 MiB。gzip、zstd 解压前后和原生请求中展开后的图片总字节数均受此限制，结构化请求另有 32 MiB 上限 |
| `--max-inflight` | `64` | 同时接收和处理的请求数上限。单个模型进程按顺序执行推理 |
| `--ready-file` | 未设置 | 预热完成后，将监听地址、端口和进程信息写入指定 JSON 文件 |

读取示例视频时，默认配置使用 `"path": "examples/assets/conveyor.mp4"`。若启动时指定 `--media-root examples/assets`，请改用 `"path": "conveyor.mp4"`。

## 调用验证

服务运行期间，在已配置的 uv 环境中执行以下命令，可验证五类任务的输出。仅验证文本和图像时可省略 `--video`。

```sh
python tests/smoke.py --api http://127.0.0.1:18777 --video
```

遇到错误时查看响应中的 `detail`。请求格式错误或结构化请求缺少图片请求头返回 `400`，请求体过大返回 `413`，不支持的内容类型或编码返回 `415`，部分原生输入超限返回 `422`。服务繁忙时返回 `503`，可按 `Retry-After` 指定的秒数稍后重试。
