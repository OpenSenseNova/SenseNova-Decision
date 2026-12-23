# 示例验证

<div align="center">
  <strong>简体中文</strong>　/　<a href="en/validation.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="build.md">部署指南</a>　·　<a href="requests.md">请求与响应格式</a>　·　<a href="api.md">API 指南</a>
</div>

## 预期结果

以下示例覆盖文本、图像和视频输入。运行命令见[执行推理](build.md#执行推理)。

| 示例 | 验证内容 | 预期结果 |
| --- | --- | --- |
| [默认请求](../request.json) | 比较订单和面单上的收件城市 | `answers.route.choice` 为 `review`，转人工复核 |
| [对照请求](../examples/matched.json) | 仅将面单收件城市改为与订单一致 | `answers.route.choice` 为 `sort`，正常分拣 |
| [识别钓鱼邮件](../examples/email.json) | 判断邮件是否诱导收件人泄露登录信息 | `answers.category.choice` 为 `phishing` |
| [客服请求分流](../examples/support.json) | 识别客户最紧急的诉求 | `answers.intent.choice` 为 `freeze_card` |
| [审核工具调用](../examples/tool_review.json) | 判断拟执行的操作是否超出授权范围 | `answers.decision.choice` 为 `block` |
| [面单复核](../examples/text.json) | 确认异常原因、核验装车记录、评估复核进度 | 选择 `address`，装车确认的概率低于 0.5，复核进度评分接近 2 |
| [图像定位](../examples/image.json) | 判断红色包裹的位置并返回边界框 | 选择 `left`，预测框与红色包裹参考框的交并比至少为 0.6。参考框为归一化 `xyxy` 坐标 `[0.074, 0.158, 0.345, 0.635]` |
| [视频时序定位](../examples/video.json) | 识别三个包裹的经过顺序并定位红色包裹 | 选择 `blue_red_yellow`。红色包裹约在第 2 秒进入、第 6 秒离开，起止时间的预测误差应分别小于 1 秒 |

## 自动化验证

在项目根目录运行以下命令。`smoke.py` 使用 Python 标准库，加上 `--lang en` 即可验证英文示例。

| 验证范围 | Linux 和 macOS | Windows PowerShell |
| --- | --- | --- |
| 示例文件、API 请求处理与结果校验逻辑 | `python3 -m unittest discover -s tests -v` | `python -m unittest discover -s tests -v` |
| 文本和图像推理 | `python3 tests/smoke.py` | `python tests\smoke.py` |
| 文本、图像和视频推理 | `python3 tests/smoke.py --video` | `python tests\smoke.py --video` |
| API 服务的五类任务 | `python3 tests/smoke.py --api http://127.0.0.1:18777 --video` | `python tests\smoke.py --api http://127.0.0.1:18777 --video` |

第一项可在准备权重前执行。推理验证需要已配置的模型权重。验证 API 前，请按 [API 指南](api.md) 启动服务。启用 `--video` 时，请在执行推理的计算机上按后端配置[视频处理环境](build.md#视频处理环境)。通过 API 验证时，脚本会读取示例视频并随请求发送。

验证程序逐项检查预测结果、概率分布、空间坐标和时间范围。全部通过时，程序返回退出码 `0`。

## Structured JSON

激活环境后任选一条命令，使用内置 OpenAPI 示例验证本地推理。

```sh
python tests/structured_smoke.py --api http://127.0.0.1:18777 --output structured-api.json
python tests/structured_smoke.py --gguf --output structured-gguf.json
python tests/structured_smoke.py --safetensors ./models/SenseNova-Decision-4B --output structured-st.json
```

添加 `--video` 可验证视频请求。

## 推理性能测试

启动 API 服务，在项目根目录运行以下命令，测量[默认请求](../request.json)的端到端延迟和单客户端吞吐量。

```sh
python tests/benchmark.py --requests 30
```

脚本先预热一次，再串行发送 30 次相同请求，报告输入 token 数、问题数、延迟中位数、P95 延迟及每秒完成的请求数。计时包含 HTTP 通信和推理，排除构建、权重加载及预热。对比结果时，请保持输入、硬件、推理后端与并发条件一致。
