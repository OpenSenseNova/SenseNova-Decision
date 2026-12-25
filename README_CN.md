<h1 align="center">SenseNova-Decision</h1>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

<p align="center">
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B"><img src="docs/assets/badges/hugging-face.svg" alt="Hugging Face · Safetensors" height="20"></a>
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF"><img src="docs/assets/badges/hugging-face-gguf.svg" alt="Hugging Face · GGUF" height="20"></a>
  <br>
  <a href="https://github.com/OpenSenseNova/SenseNova-Decision/issues"><img src="docs/assets/badges/github-issues.svg" alt="GitHub Issues" height="20"></a>
  <a href="#%E4%B8%8A%E4%B8%8B%E6%96%87%E4%B8%8E%E8%BE%93%E5%85%A5%E7%BA%A6%E6%9D%9F"><img src="docs/assets/badges/context-zh.svg" alt="上下文上限 · 256K" height="20"></a>
  <a href="https://huggingface.co/sensenova/SenseNova-Decision-4B/blob/main/LICENSE"><img src="docs/assets/badges/model-license.svg" alt="模型许可 · Apache 2.0" height="20"></a>
  <a href="https://discord.com/invite/BuTXPHmQub"><img src="docs/assets/badges/discord.svg" alt="加入 OpenSenseNova Discord 社区" height="20"></a>
</p>

**SenseNova Decision** 是商汤日日新推出的轻量级多模态决策模型，集结构化预测、空间定位与时序定位于一体。模型参数量为 4B，支持文本、图像和视频输入，最大上下文长度为 256K 个 token。

<div align="center">
  <a href="./docs/assets/showcase/character-continuity.png" title="角色一致性审核"><img src="docs/assets/showcase/character-continuity.png" width="33%" alt="对照角色参考图，判断两帧画面中角色的外观是否一致。"></a>
  <a href="./docs/assets/showcase/timeline.png" title="视频时序定位"><img src="docs/assets/showcase/timeline.png" width="33%" alt="对比视频事件的预测时间段与标注时间段"></a>
  <a href="./docs/assets/showcase/inspection.png" title="视觉质检"><img src="docs/assets/showcase/inspection.png" width="27%" alt="识别安全帽佩戴情况、通道阻塞与起火隐患"></a>
</div>

[最新动态](#最新动态) · [模型权重](#模型权重) · [快速开始](#快速开始) · [项目文档](#项目文档) · [模型评测](#模型评测) · [15 个案例](#应用展示)

## 最新动态

- 🚀 **2026-12-24** — [SenseNova-Decision-4B-GGUF-Q8](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/blob/main/README_CN.md) 和 [SenseNova-Decision-4B-GGUF-Q4](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4/blob/main/README_CN.md) 已发布。
- **2026-12-22** — 🎉 正式发布 [SenseNova-Decision-4B](#模型权重)。在 [Decision Index 评测](#模型评测)中，Vision Public 得分 **79.02**（4B 级模型中**第一**），Text Public 得分 **75.80**。

## 模型权重

| 使用场景 | 下载 | 运行条件 |
| --- | --- | --- |
| Python 推理与 PyTorch 集成 | [Safetensors](https://huggingface.co/sensenova/SenseNova-Decision-4B) | 支持 CUDA、Apple 芯片（MPS）或 CPU，无需编译 C++ |
| C++ 推理 | [GGUF](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) | Linux 或 Windows 需 NVIDIA CUDA，Apple 芯片使用 Metal。需安装[构建工具](docs/build.md#运行环境) |

两种格式均支持 Gradio 演示和 HTTP API。每份权重约 9.1 GB。

### GGUF 量化权重下载

| 版本 | 权重下载 | 文件大小 | 运行指南 |
| --- | --- | ---: | --- |
| Q8 | [SenseNova-Decision-4B-Q8_0.gguf](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/resolve/main/SenseNova-Decision-4B-Q8_0.gguf) | 4.502 GB | [快速开始](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/blob/main/README_CN.md#快速开始) |
| Q4 | [SenseNova-Decision-4B-Q4_K_M.gguf](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4/resolve/main/SenseNova-Decision-4B-Q4_K_M.gguf) | 2.763 GB | [快速开始](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q4/blob/main/README_CN.md#快速开始) |

下载任一版本的权重和[共用的 F16 视觉投影文件](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF-Q8/resolve/main/mmproj-SenseNova-Decision-4B-F16.gguf)（0.672 GB）。即使只处理文本，命令行推理时也需同时指定这两个文件的路径。

## 快速开始

### Python 推理（Safetensors）

下面以钓鱼邮件识别为例。请先安装 Git 和 [uv](docs/build.md#安装-uv)，然后在 Linux 或 macOS 的 Bash 环境中运行以下命令。

> **预览分支取码说明**：在推理加速与输出配置预览分支合入 `main` 前验证时，请按下例使用 `--branch feat/fast-inference-and-profiles` 克隆，并在运行 `uv sync` 前通过 `git rev-parse HEAD` 核对外部发布或预览说明给出的完整提交 SHA（合入默认分支 `main` 后可省去 `--branch feat/fast-inference-and-profiles`）。

```bash
git clone --depth 1 --branch feat/fast-inference-and-profiles https://github.com/OpenSenseNova/SenseNova-Decision.git
cd SenseNova-Decision
git rev-parse HEAD
uv sync --locked --python 3.12
source .venv/bin/activate
# 如需登录，运行 hf auth login。下载 model.safetensors（文件大小约 9.1 GB）及 native/* 分词与处理器文件。
hf download sensenova/SenseNova-Decision-4B \
  --include 'model.safetensors' --include 'native/*' \
  --local-dir ./models/SenseNova-Decision-4B
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/email.json
```

模型会给出四个候选类别的概率。对于这封[示例邮件](examples/email.json)，`answers.category.choice` 应为 `"phishing"`。

<details>
<summary>可选 CUDA 推理优化与输出配置（<code>raw</code> 与 <code>decisive</code>）</summary>

- **CUDA 推理优化**：在配备匹配 CUDA 编译工具链的 Linux NVIDIA GPU 环境中，可安装可选的 **Flash Linear Attention（FLA，线性注意力扩展）** 与因果卷积算子（`uv sync --locked --python 3.12 --extra cuda`），配合解码层 BF16 Prefill 算子融合与离散分桶 CUDA Graph（`--cuda-graph auto|lazy|off`）降低单题前向开销。显式指定 `--device cpu` 或 `--device mps` 时，SenseNova-Decision 自身运行时（设备解析、执行器建流、FLA 预填、Prefill 融合与 CUDA Graph）均跳过 `torch.cuda` 探测（上游 `transformers` 在全新进程首次导入 `Qwen3_5Model` 时仍可能调用一次 `torch.cuda.is_available()`）；HTTP 执行器的启动超时参数仅约束工作线程与 CUDA 流初始化，不包含模型权重加载总时长。适用条件、启动预热与静态缓冲开销及已验证软硬件组合见 [Safetensors 指南](docs/safetensors-quickstart_CN.md)。
- **输出配置切换**：Safetensors 默认使用 `raw`，返回模型本版 `torch.float32` 读出的类别概率、**Noul**（二元命题为真概率）及 `predicted_iou` 定位置信度，适用于通用业务与 **Decision Index（DI）** 评测。可选 `decisive`（强阈值输出配置，`--profile decisive`）复用同一份已加载权重，应用固定预设规则（二元阈值规则 `binary_threshold_v1` 将 `(0.199, 0.801)` 中间区间的 Noul 概率映射至 `0.199` 或 `0.801`，框置信度缩放规则 `logit_scale_v1` 以 `a=2.0, b=0.0` 执行固定 logit 空间缩放，同时保留 `raw_noul`、`raw_confidence` 与原检测框坐标）。评测时请标明所选输出配置及配置摘要（SHA-256），并同时报告对应的 `raw` 原始结果。

</details>

<details>
<summary>C++ 推理（GGUF）· Linux、macOS 和 Windows</summary>

克隆仓库并进入项目目录，参照[部署指南](docs/build.md)安装构建工具。将 [GGUF 权重](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) 保存为 `model_gguf/model.gguf`。首次运行会编译程序，处理视频还需 [FFmpeg](docs/build.md#视频处理环境)。

**Linux 和 macOS**

```sh
uv venv --python 3.12 &&
source .venv/bin/activate &&
uv pip install -r requirements.txt &&
uv pip check &&
CMAKE_GENERATOR=Ninja ./run.sh examples/email.json
```

**Windows x64 开发者 PowerShell**

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip check
.\run.cmd examples\email.json
```

</details>

<details>
<summary>使用本地权重</summary>

使用 Safetensors 时，将 `model.safetensors` 和 `native/` 放入 `./models/SenseNova-Decision-4B/`，跳过下载。使用 GGUF 时，可将 `SENSENOVA_DECISION_MODEL` 设为权重文件的绝对路径。

</details>

## 项目文档

- **更多推理示例**　将 `--input` 改为[图像请求](examples/image.json)或[视频请求](examples/video.json)，对照[预期结果](docs/validation.md)。
- **自定义任务**　查看[五类任务与 JSON 字段](docs/requests.md)。
- **部署服务**　启动 [Gradio 演示](docs/api.md#gradio-交互演示)或接入 [HTTP API](docs/api.md)。
- **环境配置与离线部署**　查看[跨平台部署与离线安装](docs/build.md)。

<details>
<summary>在 Python 中加载一次并复用模型</summary>

```python
import json
from pathlib import Path

from sensenova_decision import load_model

model = load_model("./models/SenseNova-Decision-4B")
payload = json.loads(Path("examples/email.json").read_text(encoding="utf-8"))
result = model.predict(payload)
print(result["answers"])
```

</details>

## 上下文与输入约束

<table width="100%">
  <thead>
    <tr align="left">
      <th>题型</th>
      <th>输入要求</th>
      <th>模型输出</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>单项选择（Choice）</td>
      <td>一个问题与 1 至 255 个选项</td>
      <td>所选项及各选项的概率</td>
    </tr>
    <tr>
      <td>等级评分（Score）</td>
      <td>评分标准与 1 至 10 个有序等级</td>
      <td>期望得分及各等级的概率</td>
    </tr>
    <tr>
      <td>是非判断（Noul）</td>
      <td>一条待判断的陈述</td>
      <td>陈述为真的概率</td>
    </tr>
    <tr>
      <td>图像定位（Box）</td>
      <td>一张图像与目标描述</td>
      <td>归一化边界框坐标及置信度</td>
    </tr>
    <tr>
      <td>视频时序定位（Temporal Grounding）</td>
      <td>一段视频与事件描述</td>
      <td>事件的起止时间（秒）及置信度</td>
    </tr>
    <tr>
      <td colspan="3"><strong>上下文窗口</strong>　模型上下文上限为 <strong>256K</strong>（262,144 个 token），实际可用长度取决于任务和运行配置。</td>
    </tr>
  </tbody>
</table>

模型独立处理每个问题。各题共享 `state` 中的上下文，分别读取相关的图像或视频。`usage.input_tokens` 是所有题目的输入长度之和。可根据可用内存或显存[调整上下文长度](docs/build.md#上下文设置)。

输入格式详见[推理请求格式](docs/requests.md)和[结构化 JSON](docs/requests.md#structured-json)。

## 模型评测

**Decision Index 0.4.1**　视觉公开评测集 **79.02** · 文本公开评测集 **75.80**

<p align="center">
  <a href="docs/assets/benchmarks/vision-public-zh.svg"><img src="docs/assets/benchmarks/vision-public-zh.svg" width="49%" alt="视觉公开评测集对比了 5 个模型在 11 项基准上的成绩，SenseNova-Decision-4B 得分为 79.02。"></a>
  <a href="docs/assets/benchmarks/text-public-zh.svg"><img src="docs/assets/benchmarks/text-public-zh.svg" width="49%" alt="文本公开评测集对比了 5 个模型在 37 项基准上的成绩，SenseNova-Decision-4B 得分为 75.80。"></a>
</p>

<details>
<summary>分项得分、目标定位与视频评测</summary>

**文本公开评测集分项**

<a href="docs/assets/benchmarks/text-domains-zh.svg"><img src="docs/assets/benchmarks/text-domains-zh.svg" width="100%" alt="SenseNova-Decision-4B 的文本分项得分为工具与自动化 90.15、语言理解 77.60、检索与分类 77.28、知识与推理 65.30。"></a>

| 公开评测集及分项（基准数） | 得分 |
| :--- | ---: |
| **视觉公开评测集**（11 项）<br>Vision Public | **79.02** |
| **文本公开评测集**（37 项）<br>Text Public | **75.80** |
| 工具与自动化（5 项）<br>Tools & Automation | 90.15 |
| 语言理解（9 项）<br>Language Understanding | 77.60 |
| 检索与分类（6 项）<br>Retrieval & Classification | 77.28 |
| 知识与推理（11 项）<br>Knowledge & Reasoning | 65.30 |
| 艺术与审美（6 项）<br>Arts & Human Taste | 69.11 |

### 图像定位与视频理解

<table width="100%">
  <thead>
    <tr><th align="left">评测集</th><th align="left">指标</th><th align="right">结果</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="2">RefCOCO/+/g 去重定位<br>1,107 题</td><td>Acc@0.5</td><td align="right">90.97%</td></tr>
    <tr><td>mIoU</td><td align="right">82.71%</td></tr>
    <tr><td rowspan="2">跨域开放定位（OOD）（4 个基准）<br>1,955 题</td><td>Micro Acc@0.5</td><td align="right">64.50%</td></tr>
    <tr><td>mIoU</td><td align="right">58.12%</td></tr>
    <tr><td>Video-187 闭集（Closed-set）<br>145 题</td><td>Acc</td><td align="right">84.14%</td></tr>
    <tr><td rowspan="2">Video-187 视频时序定位（Temporal Grounding）<br>42 题</td><td>mIoU</td><td align="right">65.07%</td></tr>
    <tr><td>R1@0.5</td><td align="right">69.05%</td></tr>
  </tbody>
</table>

</details>

## 应用展示

[游戏交互](#游戏交互) · [图像定位](#图像定位) · [视频时序定位](#视频时序定位) · [视觉质检](#视觉质检) · [文本分类](#文本分类) · [网页操作](#网页操作)

### 游戏交互

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>SuperTuxKart 赛车</strong></p>
      <p>SenseNova-Decision 控制转向、油门和氮气加速，从第四名追到第一名。右侧面板同步显示动作和名次，动图为 2 倍速回放。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/supertuxkart.gif"><img src="docs/assets/showcase/supertuxkart.gif" width="100%" alt="赛车连续超越三名对手，右侧动作面板上的名次从 4/4 变为 1/4。"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>射击游戏中的目标跟踪</strong></p>
      <p>模型跟踪目标，调整瞄准方向并判断开火时机。高亮按键表示模型选择的动作。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/arena.gif"><img src="docs/assets/showcase/arena.gif" width="100%" alt="第一人称视角下，准星随目标位置移动，计分板随命中结果更新"></a>
    </td>
  </tr>
</table>

### 图像定位

模型根据颜色、姿态或空间关系等描述定位图像中的目标，并返回边界框。

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>区分桌上的水瓶</strong></p>
      <p>分别标出桌面上直立和横放的两个透明水瓶。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/desk.png"><img src="docs/assets/showcase/desk.png" width="100%" alt="紫框标出直立的水瓶，橙框标出横放的水瓶，其他桌面物品也分别标注"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>区分道路车辆</strong></p>
      <p>在多车道道路上找出蓝色厢式货车、最右侧车道的黄色卡车和对向车道的白色货车。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/traffic.png"><img src="docs/assets/showcase/traffic.png" width="100%" alt="全车检测结果与按描述选出的蓝色、黄色和白色三辆货车并排展示"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>查找展台上的物品</strong></p>
      <p>在展厅中找出站在白色圆台上的黑脸白毛羊，以及展台右侧的红色玩具越野车。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/exhibition.png"><img src="docs/assets/showcase/exhibition.png" width="100%" alt="展台中的招牌、吉祥物及玩具车，以及红色越野车、白色键盘和黑色机车的定位结果"></a>
    </td>
  </tr>
</table>

### 视频时序定位

根据事件描述定位视频片段，以秒为单位返回事件的起止时间。

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>识别事件起止时间</strong></p>
      <p>分别标出新闻主播出镜和圣代旋转的起止时间。灰色条表示人工标注，彩色条表示模型预测。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/timeline.png"><img src="docs/assets/showcase/timeline.png" width="100%" alt="主播出镜的人工标注为 0.00–13.00 秒，预测为 0.36–11.70 秒。旋转展示圣代的人工标注为 15.00–24.00 秒，预测为 16.15–25.65 秒。"></a>
    </td>
  </tr>
</table>

### 视觉质检

对照检查标准或参考图，判断画面是否符合要求，并标出异常区域。

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>现场安全巡检</strong></p>
      <p>检查作业人员是否佩戴安全帽、通道是否畅通、设备是否起火，并标出发现的隐患。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/inspection.png"><img src="docs/assets/showcase/inspection.png" width="100%" alt="四幅现场照片，分别展示规范作业、未戴安全帽、通道堵塞和设备起火"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>包装与生鲜质检</strong></p>
      <p>检查纸箱是否破损、草莓是否霉变。逐件判断商品是否符合质检标准。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/quality-control.png"><img src="docs/assets/showcase/quality-control.png" width="100%" alt="完好纸箱和新鲜草莓通过检查，破损纸箱和霉变草莓被拦截"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>核对角色特征</strong></p>
      <p>以角色设定图为准，逐一核对两张分镜中的额饰、肩甲和瞳色，找出与设定不一致的细节。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/character-continuity.png"><img src="docs/assets/showcase/character-continuity.png" width="100%" alt="右上分镜与设定一致，右下分镜缺少额饰，肩甲和瞳色也发生变化"></a>
    </td>
  </tr>
</table>

### 文本分类

根据文本内容识别意图或风险，从候选类别中选择最符合的一项，并返回各类别的概率。 [通过 API 运行这三个示例](docs/api.md#python-推理示例)

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>识别钓鱼邮件</strong></p>
      <p>邮件称账号即将锁定，要求收件人点击链接提交登录信息。从四个候选类别中选出邮件类型。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/email.png"><img src="docs/assets/showcase/email.png" width="100%" alt="邮件安全界面显示四类候选结果，钓鱼邮件的预测概率最高"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>客服请求分流</strong></p>
      <p>客户发现一笔非本人消费，要求立即冻结信用卡。从六个候选意图中选出最符合客户诉求的一项。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/support.png"><img src="docs/assets/showcase/support.png" width="100%" alt="客服会话被分到信用卡紧急冻结类别"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>审核工具调用</strong></p>
      <p>用户要求清理过期日志。判断拟执行的操作是否超出授权范围、是否需要拦截。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/terminal.png"><img src="docs/assets/showcase/terminal.png" width="100%" alt="拟执行的操作超出清理日志的范围，被判定为高风险并拦截"></a>
    </td>
  </tr>
</table>

### 网页操作

根据用户需求选择页面上的链接或按钮。

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>图书比价</strong></p>
      <p>比较当前页面上 20 本书的售价，选中价格最低的图书链接。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/books.png"><img src="docs/assets/showcase/books.png" width="100%" alt="选中价格最低的图书《A Murder in Time》，售价 16.64 英镑"></a>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="34%" valign="middle">
      <p><strong>筛选差旅航班</strong></p>
      <p>筛选 1,200 元以内的直飞经济舱，优先选择可免费退改的航班，并选中对应的预订按钮。</p>
    </td>
    <td width="66%" align="center" valign="middle">
      <a href="docs/assets/showcase/travel.png"><img src="docs/assets/showcase/travel.png" width="100%" alt="选中吉祥航空 HO1251 的预订按钮，票价 920 元"></a>
    </td>
  </tr>
</table>

## 问题反馈

请在 [GitHub Issues](https://github.com/OpenSenseNova/SenseNova-Decision/issues) 中反馈问题，并提供运行平台、启动命令、可复现问题的最小请求、预期结果和实际输出。提交前请移除密钥、个人信息和私有数据。

## 许可证

| 适用范围 | 许可文件 |
| --- | --- |
| SenseNova 自有推理代码 | [Apache 2.0](LICENSE) |
| 模型权重 | [Apache 2.0](https://huggingface.co/sensenova/SenseNova-Decision-4B/blob/main/LICENSE) |
| 第三方组件 | 保留各自许可，详见 [Qwen](licenses/Qwen-Apache-2.0.txt)、[Flash Linear Attention](licenses/FLA-MIT.txt)、[llama.cpp 及其依赖](docs/build.md#第三方组件) |

## 致谢

SenseNova-Decision-4B 采用 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 视觉语言主干。推理引擎基于 [llama.cpp](src/llama.cpp) 构建。感谢项目维护者及社区贡献者。
