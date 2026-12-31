# Shared-State Block-Bidirectional Multi-Question Evaluation Report

<div align="center">
  <a href="block-bidirectional-report_CN.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../README.md">Overview</a>　·　<a href="safetensors-quickstart.md">Safetensors Guide</a>　·　<a href="en/validation.md">Validation</a>
</div>

This report evaluates zero-retraining multi-question inference strategies on the released `SenseNova-Decision-4B` checkpoint across the full official **Decision Index (DI) 0.4.1** benchmark (`di_text`: 110,087 rows / 272,229 questions / 37 benchmarks; `di_vision`: 12,210 rows / 11 benchmarks) and single-GPU **NVIDIA GeForce RTX 5090 (32 GiB)** latency & order-invariance stress tests.

## 1. Architecture Context & Evaluated Strategies

`SenseNova-Decision-4B` uses a hybrid 32-layer decoder backbone:
- **24 causal Gated DeltaNet (GDN) layers**: inherently unidirectional recurrent/convolutional state updates, allowing exact state reuse across shared prefixes with zero architectural drift.
- **8 bidirectional Full-Attention layers** (`text_config.is_causal = False`): natively allow every token in a single-question prompt (`State` + `Question`) to attend bidirectionally.

When a request asks `N >= 2` questions over the same `State`, we evaluate four zero-retraining strategies against the exact released BF16 weights:

1. **Baseline (`bf16_eager`, sequential)**: Native independent full-bidirectional forward pass per question (`N` passes).
2. **Concat-Full-Bi (`N >= 2`)**: Pack all `N` questions into one native full-bidirectional prompt (`multiturn_numbered`, verified lossless at `N = 1` with `max |Δp| = 1.19e-7` and selected as the strongest of 4 prompt templates).
3. **Block-Bi All-N (`N >= 1`)**: Force Shared-KV block-bidirectional attention on *all* requests including `N = 1` (preventing `State` tokens from attending to `Question` tokens on the 8 Full-Attention layers even for single questions).
4. **Hybrid Shared-KV (`N >= 2` Block-Bi, `N = 1` native — implemented in PR #7)**:
   - **`N == 1` strictly bypasses `BlockBidirectionalRunner`** and executes on the native 24-causal + 8-full-bidirectional path (zero behavioral drift).
   - **`N >= 2` with a validated shared state prefix** runs Shared-KV block-bidirectional attention: the 24 GDN layers compute the shared `State` recurrent/conv state once and fork it across all `N` questions; the 8 Full-Attention layers attend bidirectionally within `State`, bidirectionally within each `Question`, and unidirectionally from each `Question` to `State` (strictly isolating questions from one another with zero cross-question leakage).

## 2. Official Decision Index 0.4.1 Summary (37 Text + 11 Vision Benchmarks)

All four full-scale runs achieved **100.00% coverage** (`0` missing, `0` duplicates, `0` errors, `0` OOM) against the released BF16 weights (`bf16_eager` reference: `DI Text = 75.81`, `DI Vision = 78.96`, `DI Avg = 77.39`).

### 2.1 Four-Way Headline Comparison

| Strategy | DI Text (`Δ`) | DI Vision (`Δ`) | **DI Avg (`Δ`)** | `N >= 2` Acc (`Δ`, 171,499 Qs) | `N >= 2` Top-1 Flip Rate (Flips) | `N >= 2` Prob MAE / KL | Long-State `N=16` P50 / Speedup (vs Base) | Reverse-Order Flip Rate (`N=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Sequential `bf16_eager`)** | **75.81** (`0.00`) | **78.96** (`0.00`) | **77.39** (`0.00`) | 80.069% (`0.000%`) | 0.000% (0) | 0.00000 / 0.00000 | 2,521.4 ms (`1.00×`) | 0.000% |
| **Concat-Full-Bi (`N >= 2`)** | 67.24 (`-8.57`) | 78.96 (`0.00`) | 73.10 (`-4.28`) | 78.022% (`-2.047%`) | 3.869% (6,635) | 0.05451 / 0.09265 | 245.4 ms (`10.27×`) | 6.681% (31/464) |
| **Block-Bi All-N (`N >= 1`)** | 74.85 (`-0.96`) | 76.11 (`-2.85`) | 75.48 (`-1.90`) | 80.031% (`-0.038%`) | 0.517% (887) | 0.00633 / 0.00462 | 267.6 ms (`9.42×`) | **0.000%** (0/464) |
| **Hybrid Shared-KV (`N >= 2` only)** | **75.49** (**`-0.32`**) | **78.96** (**`0.00`**) | **77.23** (**`-0.16`**) | **80.031%** (`-0.038%`) | **0.517%** (887) | **0.00633 / 0.00462** | **267.6 ms (`9.42×`)** | **0.000%** (0/464) |

> **Kernel consistency reference**: Native `bf16_fast` (`fast_kernels=True`) scores `DI Text = 75.82 (+0.01)` / `DI Vision = 78.94 (-0.02)` / `DI Avg = 77.38 (-0.01)`. Routing `N = 1` through `bf16_fast` alongside `N >= 2` Shared-KV yields `DI Text = 75.49 (-0.32)` / `DI Vision = 78.94 (-0.02)` / `DI Avg = 77.21 (-0.17)`.

**Key findings:**
1. **Direct concatenation (`Concat-Full-Bi`) collapses without retraining (`DI Text -8.57`)**: Cross-question attention bleed on the 8 bidirectional layers and recurrent-state overwrite across the 24 GDN layers degrade both later questions and even Question 1 (`7.919%` Top-1 flip rate at `pos 1`), causing severe collapse on joint-accuracy multi-question tasks and **`6.681%` reverse-order flips** (`max |Δp| = 0.8990`).
2. **Hybrid `N >= 2` Shared-KV delivers `4.46×–9.42×` speedup at near-zero accuracy cost (`DI Avg -0.16`)**: Across all 171,499 multi-question items (`63.00%` of all `di_text` questions across `9,357` rows), accuracy shifts by only **`-0.038%`** with **`99.483%` Top-1 agreement**, **`20.1×` lower KL divergence** than concatenation (`0.00462` vs `0.09265`), and **`0.000%` order sensitivity**.
3. **Never apply block-bidirectional masking to `N = 1`**: Forcing block masks onto `N = 1` requests drops `DI Vision` by **`-2.85`** (`78.96 -> 76.11`, `5.790%` flips across 12,210 vision rows) and adds an extra **`-0.64`** drop on `DI Text` (`75.49 -> 74.85`, `-0.96` total), proving that stock single-question prompts (especially vision tasks) rely on `State -> Question` backward attention.

### 2.2 All 10 Multi-Question `di_text` Benchmarks (Official Skill %)

In DI 0.4.1 `di_text`, 10 of 37 benchmarks contain multi-question rows (`9,357` rows / `171,499` questions, `max N = 64`):

| Benchmark | Multi-Q Rows (`N` Range) | Multi-Q Count | Baseline | Concat-Full-Bi (`Δ`) | **Hybrid Shared-KV `N>=2` (`Δ`)** | Block-Bi All-N (`Δ`) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| BFCL | 1,037 (`N=2..37`) | 4,111 | 98.17 | 70.20 (`-27.97`) | **98.33** (`+0.16`) | 98.33 (`+0.16`) |
| ToolRet | 685 (`N=31..32`) | 21,919 | 69.91 | 66.67 (`-3.24`) | **69.29** (`-0.62`) | 69.29 (`-0.62`) |
| Home appliance simulator | 88 (`N=17..19`) | 1,590 | 100.00 | 0.00 (`-100.00`) | **94.32** (`-5.68`) | 94.32 (`-5.68`) |
| ContractNLI | 123 (`N=17`) | 2,091 | 80.67 | 23.59 (`-57.08`) | **80.06** (`-0.61`) | 80.06 (`-0.61`) |
| SATA-Bench | 1,650 (`N=3..16`) | 15,517 | 56.46 | 42.64 (`-13.82`) | **56.64** (`+0.18`) | 56.64 (`+0.18`) |
| BRIGHT | 220 (`N=32`) | 7,040 | 40.21 | 32.43 (`-7.78`) | **40.89** (`+0.68`) | 40.89 (`+0.68`) |
| ACOS | 1,565 (`N=39..64`) | 91,092 | 61.06 | 0.00 (`-61.06`) | **57.75** (`-3.31`) | 57.75 (`-3.31`) |
| FinEntity | 589 (`N=2..17`) | 1,739 | 94.38 | 90.84 (`-3.54`) | **94.01** (`-0.37`) | 93.73 (`-0.65`) |
| iSarcasmEval | 1,400 (`N=6`) | 8,400 | 63.37 | 63.37 (`0.00`) | **63.37** (`0.00`) | 57.12 (`-6.25`) |
| PhishNChips phishing decisions | 2,000 (`N=9`) | 18,000 | 99.30 | 98.80 (`-0.50`) | **98.50** (`-0.80`) | 98.50 (`-0.80`) |

> Note: `iSarcasmEval`'s headline score is evaluated on its `N = 1` track (hence `0.00` delta for Hybrid Shared-KV vs `-6.25` when forcing Block-Bi on `N = 1`). `Home appliance simulator` (case exact match across all questions) and `ACOS` (joint aspect-sentiment quadruple F1 across 39–64 questions) amplify cross-question interference, causing `Concat-Full-Bi` to collapse to `0.00` Skill while Shared-KV stays close to Baseline.

### 2.3 Why `N = 1` Must Preserve Native Full-Bidirectional Attention (`di_vision` 11 Benchmarks)

All 12,210 rows in DI 0.4.1 `di_vision` are `N = 1`, so Hybrid Shared-KV (`N >= 2` only) has **exact `0.00` delta (`78.96`)**. Forcing block-bidirectional masking onto `N = 1` (`Block-Bi All-N`) degrades 9 of 11 vision benchmarks (`Acc: 81.810% -> 80.229%`, `5.790%` Top-1 flip rate, `Prob MAE = 0.02707`, `KL = 0.04601`):

| Vision Benchmark (`Rows`, `Weight`) | Baseline / Hybrid `N>=2` Skill % | Block-Bi All-N Skill % | `Δ` (Forcing `N=1`) |
| :--- | :---: | :---: | :---: |
| CV-Bench (`2,038`, `1.0×`) | 81.38 | 76.93 | `-4.45` |
| BLINK (`961`, `1.0×`) | 80.35 | 77.61 | `-2.74` |
| RealWorldQA (`589`, `1.0×`) | 72.25 | 69.76 | `-2.49` |
| CharXiv (`532`, `1.0×`) | 78.20 | 74.69 | `-3.51` |
| InfographicVQA (`244`, `1.0×`) | 93.99 | 94.54 | `+0.55` |
| Mind2Web (`973`, `1.0×`) | 86.98 | 80.68 | `-6.30` |
| Winoground (`800`, `1.0×`) | 89.75 | 86.75 | `-3.00` |
| KIE (CORD+FUNSD) (`2,465`, `1.0×`) | 96.13 | 95.12 | `-1.01` |
| Moderation (Hateful Memes) (`1,213`, `1.0×`) | 61.58 | 55.98 | `-5.60` |
| R-Bench-M (`665`, `0.5×`) | 38.46 | 40.08 | `+1.62` |
| MMMU-Pro vision (`1,730`, `0.25×`) | 40.13 | 40.07 | `-0.06` |
| **`DI Vision` Weighted Total** | **78.96** | **76.11** | **`-2.85`** |

## 3. Single-GPU RTX 5090 Latency, Speedup & Order-Invariance Benchmarks

### 3.1 Full Multi-Question Corpus (9,357 Rows / 171,499 Questions, Cumulative Single-GPU Time)

| Strategy | Cumulative Single-GPU Time (s) | Speedup vs `bf16_eager` | Request Latency Mean / P50 / P95 (ms) |
| :--- | ---: | :---: | :---: |
| Baseline (`bf16_eager`, sequential) | 8,721.4 s | `1.00×` | 932.07 / 432.72 / 3,086.65 |
| Baseline (`bf16_fast`, sequential) | 5,252.6 s | `1.66×` | 561.36 / 217.03 / 1,522.17 |
| Concat-Full-Bi (eager) | 1,561.7 s | `5.58×` | 166.90 / 52.79 / 481.57 |
| **Shared-KV Block-Bi (`fast_kernels=True`, eager)** | **1,957.6 s** | **`4.46×`** | **209.21 / 80.84 / 770.98** |

### 3.2 Real Long-State Queue (`~3,169` Tokens Mean / `3,133` P50, `N = 1, 2, 4, 8, 16`)

Measured on a single NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB) with warmup and `torch.cuda.synchronize()` across 10 real long-state `ContractNLI` / `BRIGHT` samples (`2,836–3,826` tokens):

| `N` | Baseline `bf16_eager` P50 / Mean / P95 (ms) | Baseline `bf16_fast` P50 (ms) | Concat-Full-Bi (eager) P50 / Speedup | **Shared-KV Block-Bi (eager) P50 / Mean / P95 (ms)** | **Shared-KV Speedup (vs eager / vs `bf16_fast`)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 158.1 / 160.8 / 185.5 | 201.5 | 158.2 ms (`1.00×`) | 159.7 / 161.2 / 183.6 *(bypassed to native at `N=1`)* | `0.99×` / `1.26×` |
| **2** | 314.3 / 320.4 / 370.5 | 400.6 | 161.3 ms (`1.95×`) | **167.9 / 173.6 / 211.9** | **`1.87×` / `2.39×`** |
| **4** | 628.3 / 640.9 / 739.9 | 802.7 | 167.9 ms (`3.74×`) | **177.0 / 187.0 / 240.1** | **`3.55×` / `4.54×`** |
| **8** | 1,262.4 / 1,283.3 / 1,480.6 | 1,608.2 | 182.1 ms (`6.93×`) | **198.4 / 230.7 / 377.6** | **`6.36×` / `8.11×`** |
| **16** | 2,521.4 / 2,579.3 / 3,013.6 | 3,217.1 | 245.4 ms (`10.27×`) | **267.6 / 333.3 / 642.5** | **`9.42×` / `12.02×`** |

### 3.3 Heterogeneous Multi-Domain Queue (29 Real `N >= 16` Samples, State P50 `342` / Mean `929.5` Tokens)

| `N` | Baseline `bf16_eager` P50 / Mean / P95 (ms) | Baseline `bf16_fast` P50 (ms) | **Shared-KV Block-Bi (eager) P50 / Mean / P95 (ms)** | **Shared-KV Speedup (vs eager)** |
| :---: | :---: | :---: | :---: | :---: |
| **2** | 100.4 / 139.9 / 354.7 | 95.8 | **79.9 / 101.1 / 185.8** | **`1.26×`** |
| **4** | 199.5 / 283.7 / 709.7 | 191.2 | **85.4 / 121.7 / 224.4** | **`2.34×`** |
| **8** | 402.0 / 560.2 / 1,417.1 | 383.3 | **122.8 / 168.3 / 381.3** | **`3.27×`** |
| **16** | 802.3 / 1,113.4 / 2,840.5 | 766.1 | **190.7 / 283.3 / 582.8** | **`4.21×`** |

### 3.4 Cross-Question Interference: Forward `[Q1..QN]` vs Reverse `[QN..Q1]` Order

Measured across the 29 real heterogeneous multi-question samples (`870` total question pairs):

| `N` (`Total Questions`) | Concat-Full-Bi Reverse Flips / Rate | Concat-Full-Bi Prob MAE / Max Drift | **Shared-KV Block-Bi Reverse Flips / Rate** | **Shared-KV Block-Bi Prob MAE / Max Drift** |
| :---: | :---: | :---: | :---: | :---: |
| **2** (`58`) | 2 / 3.448% | 0.03266 / 0.457989 | **0 / 0.000%** | **0.000000 / 0.000000** |
| **4** (`116`) | 6 / 5.172% | 0.02874 / 0.561041 | **0 / 0.000%** | **0.000000 / 0.000000** |
| **8** (`232`) | 11 / 4.741% | 0.04229 / 0.775840 | **0 / 0.000%** | **0.000000 / 0.000000** |
| **16** (`464`) | 31 / 6.681% | 0.05005 / 0.899037 | **0 / 0.000%** | **0.000000 / 0.000002** |

## 4. 32 GiB GPU 3D CUDA Graph Pool Safety Finding & Production Policy

In steady-state testing on a 32 GiB RTX 5090 (`State = 3,175` tokens, `N = 16`), **Shared-KV eager (`268.2 ms`, `9.43×`) outperformed 3D CUDA Graph (`332.7 ms`, `7.60×`)** because 3D `(P_bucket, M_bucket, S_bucket)` bucketing pads both prefix and suffix dimensions to coarse boundaries. Worse, caching multiple 3D CUDA Graph buckets under heterogeneous multi-length traffic allocated **`>21 GiB`** of non-reclaimable private graph pool memory and triggered **OOM** on 32 GiB GPUs.

Consequently, `BlockBidirectionalRunner` enforces the following safe defaults:
- **Eager by default for `N >= 2` Shared-KV**: `Predictor` defaults multi-question 3D CUDA Graphs to `off` (`cuda_graph_disabled_reason="eager_default"`), delivering peak long-state throughput (`9.4×`) with zero 3D graph pool memory overhead.
- **Strict quantization & `cuda_graph="off"` alignment**: When NVFP4/FP8 quantization is active (`quantization != "none"`) or `cuda_graph="off"` is set, 3D CUDA Graphs stay strictly disabled (`quantization_active` / `mode_off`).
- **Hard caps if explicitly opted in (`SENSENOVA_BLOCK_BIDIR_CUDA_GRAPH=lazy`)**: Even on explicit opt-in (non-quantized BF16 only), 3D graph caching enforces `DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS = 2`, `DEFAULT_BLOCK_BIDIR_MAX_GRAPH_TOTAL_TOKENS = 4096`, and a live `torch.cuda.mem_get_info` headroom check (`>= 4 GiB` free VRAM reserve) before capturing any 3D bucket.
