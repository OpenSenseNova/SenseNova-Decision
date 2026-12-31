# Safetensors 指南：PyTorch 运行时、CUDA 推理优化与输出配置

<div align="center">
  <strong>简体中文</strong>　/　<a href="safetensors-quickstart.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="build.md">部署指南</a>　·　<a href="requests.md">请求与响应格式</a>　·　<a href="api.md">API 服务</a>　·　<a href="validation.md">示例验证</a>
</div>

本文说明本地 PyTorch（`model.safetensors`）环境安装、可选 NVIDIA CUDA 推理优化（**Flash Linear Attention（FLA，线性注意力扩展）**、解码层 BF16 Prefill 算子融合与离散分桶 CUDA Graph），以及读出后的输出配置（`raw` 与 `decisive`）。

## 1. 锁定环境安装与离线权重目录清单

> 若需在已有虚拟环境中按约束表安装基础依赖，可参见 [`requirements-safetensors.txt`](../requirements-safetensors.txt)。

在项目根目录按 `uv.lock` 创建并同步 Python 3.12 环境：

```bash
git clone --depth 1 https://github.com/OpenSenseNova/SenseNova-Decision.git
cd SenseNova-Decision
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
| 离散分桶 CUDA Graph（单题） | BF16 — CLI：`off`、Python：`lazy`、HTTP：`auto`；量化生效时默认 `off`（显式指定才开启） | 提供 10 个离散一维序列长度桶（`192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096`）共享图内存池捕获前向，每个已捕获分桶持有固定大小的输入、位置、掩码（因果权重自动叠加下三角与有效列掩码）与 4 槽位读出静态缓冲，并在侧流完成预热同步。`auto` 模式下 HTTP 服务在绑定端口前显式预热 5 个常用分桶（`256, 512, 1024, 2048, 4096`），其余分桶在首次命中时按需捕获。当量化实际生效（`effective_mode != "none"`）时默认走无填充 Eager（`cuda_graph="off"`），需显式传 `cuda_graph="lazy"\|"auto"`、`--cuda-graph` 或设 `SENSENOVA_CUDA_GRAPH` 才启用 CUDA Graph；BF16 模式（含 `quantization="auto"` 回退至 BF16）保持原有默认策略不变。超过 `4096` 词元、视频输入、非 CUDA 设备或检测到 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 时改走 Eager。环境变量 `SENSENOVA_CUDA_GRAPH=auto\|lazy\|off` 优先级高于命令行与 Python 参数（包括覆盖显式 `--cuda-graph off`）；`--no-fast-kernels` 会同步关闭 FLA 预填、Prefill 融合与多问题分块双向注意力，但不会关闭单题 CUDA Graph，关闭 CUDA Graph 需单独传 `--cuda-graph off`（且未设环境变量覆盖）。 |
| 共享状态分块双向注意力（`N >= 2` 多问） | CLI / Python / HTTP：`auto` | 针对同 `State` 下 `N >= 2` 道题共享已校验状态前缀（支持 `--block-bidirectional auto\|on\|off`、`block_bidirectional=...` 与优先级最高的 `SENSENOVA_BLOCK_BIDIRECTIONAL`）。在 `SenseNova-Decision-4B` 原生 **24 层因果 Gated DeltaNet + 8 层全双向 Full-Attention** 混合架构上，24 层 GDN 天然单向复用前缀状态零漂移，8 层 Full-Attention 将 `State` 块内双向、各 `Question` 块内双向且单向看 `State`（各题完全隔离，0 跨题串扰）。**`N == 1` 单问严格绕过 `BlockBidirectionalRunner`**，保留原生 24 因果 + 8 全双向路径。`auto` 在标准非因果权重（`is_causal=False`）下保持关闭，仅当 `fast_kernels=True` 且权重配置声明 `is_causal=True`、`block_bidirectional_prefix=True` 或 `attention_mode="block_bidirectional"` 时自动启用；显式传 `on` 后对 `N >= 2` 生效（RTX 5090 全量多问提速 **`4.46×`**、长 State `~3.1k` tok `N=16` 提速 **`9.42×`** vs eager / **`12.02×`** vs `bf16_fast`，官方 DI 0.4.1 **`DI Avg 77.23 (-0.16)`**、逆序翻转 **`0.000%`**，详见 [实测报告](block-bidirectional-report_CN.md)）。多问三维 CUDA Graph 默认关闭（Eager）以避免 32 GiB GPU 私有图池 OOM 及三维分桶填充开销，并在量化生效或 `cuda_graph="off"` 时严格禁用。 |
| 可选 NVFP4 / FP8 量化 | 默认关闭（`none`） | 零外部依赖（不依赖 `torchao`）的加载后量化插件，基于原生 PyTorch `torch._scaled_mm` 与 Triton 内核支持 `none`、`auto`、`nvfp4_fp8down`、`nvfp4`、`fp8` 模式，并在量化前融合同源 QKV / GDN / GateUp 线性层（自动向 `install_fast_prefill` 传 `fuse_ffn=False`）。在 NVIDIA Blackwell（`sm_120`，如 RTX 5090）上，`auto` 自动启用 `nvfp4_fp8down`（NVFP4 W4A4 + FP8 `down_proj`）；在 Ada / Hopper（`sm_89` / `sm_90`）上自动选择 `fp8`；在不支持的 GPU、CPU 或 MPS 上，`auto` 优雅降级为 BF16（`none`）并在 `runtime_status()` / `/health` 中记录原因，而显式请求不可用模式时按 fail-closed 原则抛出 `RuntimeError`。词嵌入、所有归一化层（含 `final_norm`）、GDN `in_proj_a`/`in_proj_b`、视觉 `merger` 及全部五个 FP32 读出头（`lm_head`、`bbox_head`、`bbox_confidence_head`、`temporal_head`、`temporal_confidence_head`）均严格豁免量化并在量化后执行审计；量化权重与缩放因子缓冲同时受 `_apply()` 保护，不受 `.bfloat16()` / `.half()` / `.to()` 误转换影响。环境变量 `SENSENOVA_QUANTIZATION` 可覆盖命令行与参数默认值。 |

### 可选 GPU 量化（`sm_120` NVFP4 与 `sm_89+` FP8）

量化默认关闭（`quantization="none"`），无需额外量化权重文件或 `torchao` 依赖。当量化实际生效（`effective_mode != "none"`）时，`load_model()` / `Predictor` / `serve_sensenova_decision.py` 默认走无填充 Eager（`cuda_graph="off"`），避免序列分桶填充引入单题数值扰动；如需短序列极致加速（`short_300` 延迟降低 **3.78×–6.11×**，且 CUDA Graph 重放本身零状态泄漏、与同桶填充 Eager 逐位一致），可显式传入 `cuda_graph="lazy"` / `"auto"`、`--cuda-graph lazy|auto` 或设置 `SENSENOVA_CUDA_GRAPH`。`sensenova_decision/fast_runtime/quantization/nvfp4.py` 采用可扩展 SM Backend 注册机制（`NVFP4BackendSpec`、`register_nvfp4_backend`、`resolve_nvfp4_backend`、`list_registered_nvfp4_backends`），首批内置注册 NVIDIA Blackwell `sm_120` 后端，`DirectFP8Linear` 通用支持 `sm_89+`；后续扩展其他 SM 架构仅需注册新后端，无需改动 `Predictor`、CLI、HTTP、`policy.py` 或 `fusion.py`。完整精度、校准、延迟、显存与分桶填充/重放诊断见 [Blackwell (`sm_120`) NVFP4 与 FP8 量化实测报告](nvfp4-quantization-report_CN.md)，也可直接运行 `python tests/benchmark_quantization.py --model ./models/SenseNova-Decision-4B` 复现：

```bash
# 按硬件自动选择（RTX 5090 sm_120 -> nvfp4_fp8down；sm_89/sm_90 -> fp8；其余设备优雅降级为 BF16）
python inference.py --model_path ./models/SenseNova-Decision-4B --quantization auto --input examples/text.json

# 在 Blackwell sm_120 上通过 HTTP 服务显式启用混合 NVFP4 + FP8 down_proj（默认走 Eager）
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --quantization nvfp4_fp8down --port 18777

# 量化模式下显式启用 CUDA Graph 以获取最低短序列延迟
python serve_sensenova_decision.py --safetensors ./models/SenseNova-Decision-4B --quantization nvfp4_fp8down --cuda-graph auto --port 18777
```

```python
from sensenova_decision import load_model

# 量化生效时默认走无填充 Eager（cuda_graph="off"）；
# 若 quantization="auto" 回退至 BF16，则自动保留 cuda_graph="lazy"。
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    quantization="auto",
    fast_kernels=True,
)

# 或在量化模式下显式启用 CUDA Graph：
predictor_graphed = load_model(
    "./models/SenseNova-Decision-4B",
    quantization="nvfp4_fp8down",
    fast_kernels=True,
    cuda_graph="lazy",
)
```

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
    block_bidirectional="auto",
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

## 4. 高分辨率（`3.28M`）与可选 Coarse-to-Fine（`coarse_to_fine`）定位细化

默认情况下，SenseNova-Decision 保持 `image_max_pixels = 1638400`（`1.64M`）与单次前向推理，确保与既有调用和权重完全向后兼容。针对高分辨率屏幕、细密界面或超长页面，可按需开启以下两项能力：

- **可配置高分辨率输入（`image_max_pixels` 最高支持 `3276800` / `3.28M`）**：支持通过权重目录 `config.json`、Python `load_model(..., image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)`、命令行 `--image-max-pixels 3276800` 或单次请求 JSON 字段 `"image_max_pixels": 3276800` 覆盖。注意 Structured JSON 资产仍受单边 `1568 px` 上限约束，4K / `3.28M` 输入请使用原生 `images` 格式。
- **Coarse-to-Fine（`coarse_to_fine`）全图优先单次定位细化**：默认关闭，仅作用于单图 `bbox` / `box` 定位问题。省略 `coarse_to_fine`（或在 `load_model()` 传入 `None` / `False`）时默认关闭；传入 `True`、`CoarseToFineConfig(...)` 或 JSON 配置对象时自动启用（除非显式设置 `enabled=False`；JSON 请求如需关闭请省略字段或传入 `false`，不要传 `null`）。第一阶段执行全图粗定位；仅当目标在实际处理分辨率下偏小且能带余量完整包入不超过 `refine_max_pixels` 的原生分辨率裁剪窗口（零二次下采样）时，第二阶段执行单次精修，并通过内边触碰、退化框与置信度门控及精确逆映射还原至全图 `[0, 1]` 坐标（否则保留全图粗框）。

```python
import json
from pathlib import Path

from sensenova_decision import load_model
from sensenova_decision.coarse_to_fine import CoarseToFineConfig, HIGHRES_IMAGE_MAX_PIXELS

payload = json.loads(Path("examples/image.json").read_text(encoding="utf-8"))
predictor = load_model(
    "./models/SenseNova-Decision-4B",
    image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS,
    coarse_to_fine=CoarseToFineConfig(
        coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS,
        refine_max_pixels=1_638_400,
    ),
)
result = predictor.predict(payload)
print(result["answers"])
```

命令行与 HTTP 服务示例：

```bash
# 生成高分辨率 C2F 定位请求并通过本地 CLI 执行
python examples/locate.py --image photo.png --image-max-pixels 3276800 --coarse-to-fine "提交按钮" \
  | python inference.py --model ./models/SenseNova-Decision-4B --input -

# 或在 Safetensors HTTP 服务中默认启用高分辨率与 Coarse-to-Fine
python serve_sensenova_decision.py \
  --safetensors ./models/SenseNova-Decision-4B \
  --image-max-pixels 3276800 \
  --coarse-to-fine
```
