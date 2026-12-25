# Safetensors 指南：PyTorch 运行时、CUDA 推理优化与输出配置

<div align="center">
  <strong>简体中文</strong>　/　<a href="safetensors-quickstart.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="build.md">部署指南</a>　·　<a href="requests.md">请求与响应格式</a>　·　<a href="api.md">API 服务</a>　·　<a href="validation.md">示例验证</a>
</div>

本文说明本地 PyTorch（`model.safetensors`）环境安装、可选 NVIDIA CUDA 推理优化（**Flash Linear Attention（FLA，线性注意力扩展）**、解码层 BF16 Prefill 算子融合与离散分桶 CUDA Graph），以及读出后的输出配置（`raw` 与 `decisive`）。

## 1. 锁定环境安装与离线权重目录清单

> - **预览分支取码说明**：在本预览合入 `main` 前取码验证时，请使用 `--branch feat/fast-inference-and-profiles` 克隆，并在执行 `uv sync` 前运行 `git rev-parse HEAD` 与外部发布或预览说明给出的完整提交 SHA 核对一致（合入 `main` 后可省去 `--branch feat/fast-inference-and-profiles`）。
> - 若需在已有虚拟环境中按约束表安装基础依赖，可参见 [`requirements-safetensors.txt`](../requirements-safetensors.txt)。

在项目根目录按 `uv.lock` 创建并同步 Python 3.12 环境：

```bash
git clone --depth 1 --branch feat/fast-inference-and-profiles https://github.com/OpenSenseNova/SenseNova-Decision.git
cd SenseNova-Decision
git rev-parse HEAD
uv sync --locked --python 3.12
source .venv/bin/activate
```

下载权重与配套分词/预处理器文件：

```bash
hf download sensenova/SenseNova-Decision-4B \
  --include 'model.safetensors' --include 'native/*' \
  --local-dir ./models/SenseNova-Decision-4B
```

- `model.safetensors` 单文件大小约为 **9.1 GB**。
- 在无外网的离线环境中运行时，`./models/SenseNova-Decision-4B/` 目录需包含 `model.safetensors` 以及 `native/config.json`、`native/tokenizer.json`、`native/tokenizer_config.json`、`native/preprocessor_config.json`、`native/video_preprocessor_config.json`（或通过 `--processor-path` 指定包含上述文件的本地目录）。
- 首次运行自检（若当前机器无可用 GPU，可显式加 `--device cpu`）：

```bash
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/email.json
```

对于 `examples/email.json`，输出中的 `answers.category.choice` 应为 `"phishing"`。

## 2. 可选 CUDA 推理优化

SenseNova-Decision-4B 由 32 层 `torch.bfloat16` 混合骨干（24 层 Gated DeltaNet 线性注意力 + 8 层基于 PyTorch SDPA 的双向全注意力）与全程保持 `torch.float32` 参数和计算的最终归一化层（`final_norm`）、分类头（`lm_head`）及四个定位/置信度头（`ScalarHead`）组成。

### 安装线性注意力扩展（Linux + NVIDIA CUDA）

安装 `flash-linear-attention` 与 `causal-conv1d` 后，线性注意力层可调用编译态算子，避免长序列回退到纯 PyTorch 递推。从源码构建 `causal-conv1d` 需要 Linux、与当前 PyTorch 匹配的 CUDA Toolkit（`nvcc`）以及 C++ 编译器。请从以下两套方案中**二选一**（请勿在 `uv sync --locked` 锁定环境上再混跑手动 `uv pip install`）：

```bash
# 方案 A（使用 uv.lock 时推荐）：按仓库锁文件同步可选 cuda 依赖组
uv sync --locked --python 3.12 --extra cuda
```

```bash
# 方案 B（备选手动方案：面向未使用 uv.lock 的已有 PyTorch CUDA 虚拟环境）
uv pip install "flash-linear-attention>=0.4.2"
uv pip install --no-build-isolation "causal-conv1d>=1.5"
```

### 各组件生效条件、资源开销与已验证组合

| 组件 | 默认策略 | 行为说明与适用边界 |
| :--- | :--- | :--- |
| FP32 读出链路 | 全设备默认开启 | 在骨干转换为 `torch.bfloat16` 时保留 `final_norm`、`lm_head` 与四个 `ScalarHead` 的 `torch.float32` 参数、计算与输出精度，减少读出阶段的 16-bit 舍入平票。 |
| FLA 调优缓存预填 | 未传 `--no-fast-kernels` 时开启 | 仅在单架构 CUDA 进程、所有可见 GPU 属性可读且已验证每块共享内存 `>=200 KiB`（如 NVIDIA H100 `sm_90` 227 KiB）、并且已安装版本、有序 `tuner.keys` 签名与正整数 `(num_warps, num_stages, num_ctas)` 严格匹配已验证组合（`flash-linear-attention 0.4.x` + `Triton 3.2.x`）时写入 8 个 FLA 内核的 12 条特化记录（共 `13` 个缓存键）。仓库 `uv.lock` 锁定的 `--extra cuda` 组合（`flash-linear-attention 0.6.2` / `Triton 3.9.0`）、每块共享内存 `<200 KiB` 或容量未知的显卡（如 `sm_89`、`sm_120`）、以及同进程混卡或任一可见卡属性查询异常的环境，均保守跳过预填（写入 `0` 个键）并直接走原生 Triton autotune。 |
| 解码层 BF16 Prefill 融合 | 未传 `--no-fast-kernels` 时开启（CUDA BF16 + Triton） | 仅对解码层 `input_layernorm` 与 `post_attention_layernorm` 启用 `(1 + weight)` RMSNorm 融合，并将 `gate_proj.weight` 与 `up_proj.weight` 拼接为共享存储的 `packed_gate_up`（64 位行偏移 `silu(gate) * up`；超过 `32768` 词元时自动走分算分支）。初始化逐层拼接期间会短暂分配约 `90 MiB` 拼接缓冲，随后重绑为同一底层存储视图。 |
| 离散分桶 CUDA Graph | CLI：`off`；Python：`lazy`；HTTP：`auto` | 提供 10 个离散序列长度桶（`192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096`）共享图内存池捕获前向，每个已捕获分桶持有固定大小的输入、位置、掩码与 4 槽位读出静态缓冲，并在侧流完成预热同步。`auto` 模式下 HTTP 服务在绑定端口前显式预热 5 个常用分桶（`256, 512, 1024, 2048, 4096`），其余分桶在首次命中时按需捕获。超过 `4096` 词元、视频输入、非 CUDA 设备或检测到 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 时改走 Eager。环境变量 `SENSENOVA_CUDA_GRAPH=auto\|lazy\|off` 优先级高于命令行与 Python 参数（包括覆盖显式 `--cuda-graph off`）；`--no-fast-kernels` 仅关闭 FLA 预填与 Prefill 融合，关闭 CUDA Graph 需单独传 `--cuda-graph off`（且未设环境变量覆盖）。 |

> **显式 CPU / MPS 冷启动导入与执行器超时边界**：当显式传入 `--device cpu` 或 `--device mps` 时，SenseNova-Decision 自身运行时链路（设备解析、执行器建流、FLA 预填、Prefill 融合与 CUDA Graph）均跳过 `torch.cuda` 探测与建流；但上游 `transformers`（`Qwen3_5Model`）在全新 Python 进程首次导入模块时仍可能调用一次 `torch.cuda.is_available()`。此外，`serve_sensenova_decision.py` 中执行器的 `startup_timeout`（默认 `30 s`）仅限制工作线程启动与 CUDA 流初始化，不包含 `model.safetensors` 权重加载及可选 `auto` 图预捕获的总耗时，外部部署探针请按完整权重加载时间单独设置总超时。

## 3. 输出配置：`raw`（默认）与 `decisive`（强阈值）

输出配置在 `torch.float32` 读出完成后对结果字典进行后处理，两种配置共用同一份已加载的模型权重实例：

| 配置名 | Noul（二元是非判断） | Box / BBox 定位置信度 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `raw` *（默认；别名 `default`）* | 原样返回模型本版读出的 `torch.float32` 概率 `p in [0, 1]`。 | 原样返回模型预测 IoU（原生 `bbox` 含 `confidence_type="predicted_iou"`；v1 结构化 `box` 保持 `{"type", "box", "confidence"}` 三字段结构）。 | 常规业务服务、概率校准指标（Brier / NLL / ECE）及 **Decision Index（DI）** 评测。 |
| `decisive` *（强阈值配置，`sensenova_decision/profile_decisive.json`）* | 应用二元阈值决策规则 `noul_rule="binary_threshold_v1"`（`threshold=0.5`、`tie_breaks_true=True`、`decisive_floor=0.801`）：`[0, 0.199]` 与 `[0.801, 1]` 保持原值；`(0.199, 0.5)` 映射为 `0.199`；`[0.5, 0.801)` 映射为 `0.801`，统一保留 `raw_noul`、`noul_rule`、`threshold`、`tie_breaks_true` 与 `decisive_floor`。 | 应用固定 logit 空间缩放 `box_confidence_rule="logit_scale_v1"`（`a=2.0, b=0.0`）：按 `sigmoid(2.0 * logit(clip(p, 1e-6, 1 - 1e-6)))` 以 `0.5` 为中心锐化标量分数，原生 `bbox` 与结构化 `box` 统一设置 `confidence_type="logit_scaled_iou"`、`confidence_rule="logit_scale_v1"` 并保留 `raw_confidence`，检测框坐标保持不变。 | 下游流程需要明确二元决断及围绕 `0.5` 锐化定位分数的场景（注：单一标量分数不能在不做分布假设的前提下直接等同于命中概率 `P(IoU >= 0.5)`）。 |

> **预设参数来源与评测报告约定**：`binary_threshold_v1` 中的 `decisive_floor=0.801`（`threshold=0.5`、`tie_breaks_true=True`）以及 `logit_scale_v1` 中的 `a=2.0, b=0.0` 均为固定人工预设规则参数（并非在评测集上训练拟合所得）。阈值决策分数服务于离散二元决策，不应替代严格概率评分规则（如 Brier / NLL，概率校准请使用 `raw`）；发布评测结果时请明确记录实际生效的 profile 与配置摘要（SHA-256），并在报告 `decisive` 结果时同步列出对应的 `raw` 原始结果。

### 无需模型权重复核后处理规则

无需下载 4B 权重，即可在纯 Python 标准库环境中直接验证 `decisive` 的输出与保留原值：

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

### Python 与命令行调用示例

```bash
# 默认 raw 输出
python inference.py --model_path ./models/SenseNova-Decision-4B --input examples/text.json

# 显式启用 decisive 强阈值配置并输出 profile_meta 审计元数据
python inference.py \
  --model_path ./models/SenseNova-Decision-4B \
  --profile decisive \
  --include-profile-meta \
  --input examples/text.json
```

```python
import json
from pathlib import Path

from sensenova_decision import load_model

payload = json.loads(Path("examples/text.json").read_text(encoding="utf-8"))
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    profile="raw",
    fast_kernels=True,
    cuda_graph="lazy",
)
raw_result = predictor.predict(payload)
decisive_result = predictor.predict(payload, profile="decisive", include_profile_meta=True)
```

### HTTP 服务契约与可选多路由模式

默认启动 `serve_sensenova_decision.py` 时严格保持 v1 契约：`GET /v1/models` 仅返回 `SenseNova-Decision`，结构化响应体仅包含 `{"model", "answers", "usage"}` 三个顶层字段，实际生效配置通过 HTTP 响应头 `X-SenseNova-Profile` 与 `X-SenseNova-Profile-Config-Sha256` 返回：

```bash
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777
```

```bash
curl -sS http://127.0.0.1:18777/health
curl -sS http://127.0.0.1:18777/v1/models
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"state":"包裹未装车。","questions":{"loaded":{"type":"noul","instructions":"包裹是否已装车？"}}}' \
  http://127.0.0.1:18777/v1/decisions
```

如需在同一服务进程内同时暴露 `<model>-raw` 与 `<model>-decisive` 锁定路由名，可显式传入 `--enable-profile-routes`：

```bash
# 仅开启后缀路由（--enable-profile-routes，未开启 --allow-request-profile）
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777 \
  --enable-profile-routes
```

```bash
# 通过后缀路由请求 -decisive 返回 200，并携带全部四个配置响应头：
# X-SenseNova-Profile、X-SenseNova-Profile-Config-Sha256、
# X-SenseNova-Noul-Rule 与 X-SenseNova-Box-Confidence-Rule。
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision-decisive","state":"包裹未装车。","questions":{"loaded":{"type":"noul","instructions":"包裹是否已装车？"}}}' \
  http://127.0.0.1:18777/v1/decisions

# 未开启 --allow-request-profile 时，任何请求体携带 JSON "profile" 字段均返回 HTTP 400。
```

若还需允许在基础模型名上通过请求体 `"profile"` 字段按请求切换配置，可同时传入 `--enable-profile-routes` 与 `--allow-request-profile`：

```bash
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --port 18777 \
  --enable-profile-routes \
  --allow-request-profile
```

```bash
# 基础路由搭配请求体 "profile": "decisive" -> HTTP 200（返回四个 X-SenseNova-* 响应头）
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision","profile":"decisive","state":"包裹未装车。","questions":{"loaded":{"type":"noul","instructions":"包裹是否已装车？"}}}' \
  http://127.0.0.1:18777/v1/decisions

# 后缀锁定路由（-raw）与请求体 "profile": "decisive" 冲突 -> HTTP 400
curl -i -sS -H 'Content-Type: application/json' \
  --data '{"model":"SenseNova-Decision-raw","profile":"decisive","state":"包裹未装车。","questions":{"loaded":{"type":"noul","instructions":"包裹是否已装车？"}}}' \
  http://127.0.0.1:18777/v1/decisions
```
