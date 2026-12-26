# 请求与响应格式

<div align="center">
  <strong>简体中文</strong>　/　<a href="en/requests.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="build.md">部署指南</a>　·　<a href="api.md">API 指南</a>　·　<a href="validation.md">示例验证</a>
</div>

## 请求结构

请求包含 `state` 和 `questions`。`model` 默认为 `SenseNova-Decision`，可省略或显式传入 `"model": "SenseNova-Decision"`。 使用 `images`、`videos` 等原生媒体字段时，每道选择题至少需要两个选项，评分题至少需要两个等级。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `state` | 字符串、对象或数组 | 输入内容 |
| `questions` | 对象 | 以问题 ID 为键的任务集合 |
| `images` | 字符串数组 | 图像输入，使用 Base64 Data URL |
| `videos` | 数组 | 视频输入，支持指定本地文件路径 |

每个问题通过 `type` 指定题型，通过 `instructions` 描述问题或定位目标。`criteria` 用于定义选项、判断标准或评分等级。

| 题型 | `type` | 输入要求 |
| --- | --- | --- |
| 单项选择（Choice） | `choice` | 1 至 255 个选项，按选项 ID 给出描述 |
| 等级评分（Score） | `score` | 1 至 10 个等级，按得分从低到高排列 |
| 是非判断（Noul） | `noul` | 一条待判断真假的陈述 |
| 图像定位（Box） | `bbox` | 单张图像，`image` 设为 `0` |
| 视频时序定位（Temporal Grounding） | `temporal_grounding` | 单段视频，`video` 设为 `0` |

[HTTP API](api.md#媒体输入) 还支持以 `box` 指定图像定位任务，并支持服务端文件路径和媒体上传。

原生多图请求按 `images` 的顺序提供图片。每题的文字和所有图片共用模型上下文。超出容量时会报错。可减少图片数量、缩小图片尺寸，或按[上下文设置](build.md#上下文设置)调整运行上限。

若要指定插图位置，可在 `state` 中按顺序写入同样数量的 `<image>`。为兼容旧版，PyTorch 可在选项描述中使用裸 `<image>`，前提是 `state` 中恰好有一处与该选项完全对应的文本，格式为 `(选项键) 选项描述`，右括号后保留一个空格。GGUF 原生选项不支持此写法。两个后端都支持在 Structured JSON 的 `criteria` 中直接使用图片资产 ID。PyTorch 原生请求也可以用 `<image:1>` 和 `<image:2>` 分别引用 `images` 的第一张和第二张图片。

## Structured JSON

GGUF、Safetensors 和 HTTP 接口默认支持 `choice`、`score`、`noul` 和 `box`。通过启动参数选择权重。

[结构化示例](../examples/structured/text.json)用一条订单记录同时做分类、判断和评分。`state` 可以是字符串、对象或数组。`questions` 是以题目 ID 为键的非空对象，每题用 `type` 指定类型。`instructions` 可用字符串、对象或数组。

| `type` | 输入 | `answers` 下的同名结果 |
| --- | --- | --- |
| `choice` | `criteria` 是含 1 至 255 项的对象。描述为 `null` 时使用选项名 | `choice` 为最高概率选项，另有 `probabilities` 和 `confidence` |
| `score` | `criteria` 是含 1 至 10 个等级的有序数组 | `score` 为期望得分，另有 `confidence`。`legend` 保留原始等级描述，与 `probabilities` 共用从 `"0"` 开始的字符串键 |
| `noul` | `criteria` 可省略，或仅提供 `"true"`、`"false"` 中的一项，也可同时提供两项 | 默认 `raw` 配置下 `noul` 为命题为真概率，无独立置信度字段；显式启用 `decisive` 配置时 `noul` 为阈值决策分数，并附带 `raw_noul`（原始为真概率）、`noul_rule`、`threshold`、`tie_breaks_true` 与 `decisive_floor` |
| `box` | 在 `state` 和该题的 `instructions` 中合计引用一次图像，不传 `criteria` | `box` 内含归一化的 `left`、`top`、`right`、`bottom`；默认 `raw` 配置下另含 `confidence`（预测 IoU，三字段结构）；显式启用 `decisive` 配置时 `confidence` 为 logit 缩放分数，并附带 `raw_confidence`、`confidence_type="logit_scaled_iou"` 与 `confidence_rule="logit_scale_v1"` |

图像放在顶层 `assets` 对象中。以 `{"photo":"p-7ab3"}` 为例，`p-7ab3` 是图片 ID，直接写入字符串值。系统在 `state`、`instructions`、`criteria` 的字符串值内查找 ID，也能匹配句中的 ID，跳过对象键。每张图片都要引用。共享的 `state` 及题目中的每次引用都会占用该题的上下文，重复引用同一张图片也会重复计入。应选用不会与正文重合的 ID。

在 `assets["p-7ab3"]` 中填写 `format`（`png`、`jpg` 或 `jpeg`）和 `data_base64`（纯 Base64，无 Data URL 前缀）。`type` 可省略，填写时用 `"image"`。请使用静态图，每边最多 1568 像素。[HTTP 上传](api.md#structured-json)也支持 multipart。

视频请按[原生示例](../examples/video.json)单独提交，省略 `model`，使用 `videos` 和 `temporal_grounding`。

结构化响应只包含 `model`、`answers` 和 `usage`。只有一个选项或等级时，`confidence` 为 1。

## 单项选择

[默认请求](../request.json) 模拟包裹分拣。订单收件城市为杭州，面单收件城市为苏州，需要人工复核。问题 ID 为 `route`。 `criteria` 包含 1 至 255 个选项，键为选项标识，值为选项描述。

```json
{
  "state": "包裹外包装完好，条码可正常读取。订单收件城市为杭州，面单上的收件城市为苏州。",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "包裹破损时需重新包装。包装完好时，若面单与订单的收件城市不一致，需人工复核，否则正常分拣。这个包裹应如何处理？",
      "criteria": {
        "sort": "正常分拣",
        "review": "人工复核",
        "repack": "重新包装"
      }
    }
  }
}
```

`answers.route.choice` 为 `review`。`answers.route.probabilities` 给出各选项的概率，`answers.route.confidence` 表示本次选择的置信度。

[对照请求](../examples/matched.json) 只改变面单收件城市，可以用来验证模型是否根据输入调整判断。

| 订单收件城市 | 面单收件城市 | 预测选项 | 处理方式 |
| --- | --- | --- | --- |
| 杭州 | 苏州 | `review` | 人工复核 |
| 杭州 | 杭州 | `sort` | 正常分拣 |

## 多任务文本推理

[面单复核记录](../examples/text.json) 描述了从发现收件城市不一致到重新打印面单、复扫确认的过程。一次请求可以同时分析异常原因、核验装车记录并评估复核进度。

| 题型 | 问题 ID | 输出示例 |
| --- | --- | --- |
| 单项选择 `choice` | `issue` | `choice` 为 `address`，表示面单与订单的收件城市不一致 |
| 是非判断 `noul` | `loaded` | `noul` 约为 0.00019，记录中尚无装车确认 |
| 等级评分 `score` | `verification` | `score` 约为 1.99983，已复扫新面单并确认收件城市一致 |

默认 `raw` 配置下，`noul` 返回命题为真的概率（显式启用 `decisive` 配置时，`noul` 返回阈值决策分数并在 `raw_noul` 中保留原始概率）。可省略 `criteria`，也可使用 `"false"` 和 `"true"` 分别描述否定和肯定条件。

`score` 使用 `criteria` 数组按得分从低到高定义 1 至 10 个等级。`legend` 将从 0 开始的等级编号映射到描述，`probabilities` 给出各等级的概率。本例将发现异常、重新打印、复扫确认分别记为 0、1、2 分，期望得分为 `0 × p(0) + 1 × p(1) + 2 × p(2)`。

## 图像定位

[图像请求](../examples/image.json) 使用同一张图像完成位置判断和边界框预测。`answers.position.choice` 为 `left`，表示红色包裹位于左侧。

![分拣线上的三个包裹，红色包裹位于左侧](../examples/assets/parcels.jpg)

`bbox` 任务使用单张图像。设置 `"image": 0`，在 `instructions` 中描述目标。示例中 `answers.parcel.bbox` 返回以下归一化坐标。

```json
{
  "x1": 0.077,
  "y1": 0.155,
  "x2": 0.342,
  "y2": 0.632
}
```

坐标原点位于图像左上角。`(x1, y1)` 和 `(x2, y2)` 分别表示预测框的左上角和右下角。将横坐标乘以图像宽度、纵坐标乘以图像高度，即可得到像素坐标。

使用 [locate.py](../examples/locate.py) 可从 PNG 或 JPEG 文件生成单项定位请求，结果可从 `answers.object.bbox` 读取。

**Linux 和 macOS**

```sh
python3 examples/locate.py --image examples/assets/parcels.jpg "红色包裹" | ./run.sh -
```

**Windows PowerShell**

```powershell
python examples\locate.py --image examples\assets\parcels.jpg "红色包裹" | .\run.cmd -
```

## 视频时序定位

[视频请求](../examples/video.json) 使用一段 [8 秒的传送带视频](../examples/assets/conveyor.mp4)。蓝色、红色、黄色包裹依次经过画面。红色包裹约在第 2 秒进入画面，第 6 秒完全离开。

`temporal_grounding` 任务使用单个视频。设置 `"video": 0`，在 `instructions` 中描述目标事件。同一请求中，`videos` 与 `images` 互斥。单次推理的 `videos[0].path` 可使用绝对路径或相对于命令执行目录的路径。通过 HTTP 调用时，请参阅 [API 媒体输入](api.md#媒体输入)。

| 响应字段 | 输出示例 | 含义 |
| --- | --- | --- |
| `answers.sequence.choice` | `blue_red_yellow` | 包裹经过画面的顺序 |
| `answers.red_parcel.segment` | `[1.88, 5.36]` | 模型预测红色包裹出现的时间段，单位为秒 |
| `answers.red_parcel.normalized_segment` | `[0.235, 0.670]` | 预测起止时间占视频总时长的比例 |
| `answers.red_parcel.duration` | `8.0` | 视频总时长，单位为秒 |

使用 [locate.py](../examples/locate.py) 可从本地视频生成单项定位请求，结果可从 `answers.event.segment` 读取。

**Linux 和 macOS**

```sh
python3 examples/locate.py --video examples/assets/conveyor.mp4 "红色包裹从画面左侧进入，直到从右侧完全离开的整个过程" | ./run.sh -
```

**Windows PowerShell**

```powershell
python examples\locate.py --video examples\assets\conveyor.mp4 "红色包裹从画面左侧进入，直到从右侧完全离开的整个过程" | .\run.cmd -
```

## 响应字段

| 字段 | 含义 |
| --- | --- |
| `model` | `SenseNova-Decision` |
| `answers` | 各问题的结构化预测结果 |
| `usage.input_tokens` | 所有问题的输入 token 数之和 |
| `usage.output_tokens` | 生成的 token 数。直接返回结构化预测结果时，该值可为 0 |
| `wall_ms` | 仅原生 HTTP 响应包含，表示排队和推理总耗时，单位为毫秒 |

## 置信度解读

| 题型 | 结果含义 |
| --- | --- |
| 单项选择 | `confidence` 表示最高选项概率相对均匀分布的提升幅度。对于 `n` 个选项，计算公式为 `(p_max − 1/n) / (1 − 1/n)`。 |
| 等级评分 | `score` 为期望得分。各等级的概率越集中在最可能的等级附近，置信度越高。 |
| 是非判断 | 默认 `raw` 配置下，`noul` 表示命题为真的概率，越接近 0.5 表示越不确定（无独立置信度字段）。显式启用 `decisive` 配置时，`noul` 为按 `noul_rule` 计算的阈值决策分数，原始概率保留在 `raw_noul`。 |
| 图像定位 | 默认 `raw` 配置下，`predicted_iou` 表示模型对预测框与真实框交并比的估计（结构化 `box` 以 `confidence` 返回该估计值）。显式启用 `decisive` 配置时，`confidence` 为固定 logit 缩放分数，标签设为 `confidence_type="logit_scaled_iou"`（规则 `confidence_rule="logit_scale_v1"`），原始预测 IoU 保留在 `raw_confidence`。 |
| 视频时序定位 | `predicted_temporal_iou` 表示模型对预测时间段与真实时间段交并比的估计。 |

原生定位任务通过 `confidence_type` 标识指标，`confidence` 给出对应数值。各类任务及不同输出配置下的数值含义不同，概率校准请使用默认 `raw` 输出，业务阈值请结合实际标注数据分别确定。
