# Validation

<div align="center">
  <a href="../validation.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../../README.md">Overview</a>　·　<a href="build.md">Setup</a>　·　<a href="requests.md">Requests and responses</a>　·　<a href="api.md">API guide</a>
</div>

## Expected results

Use the [inference commands](build.md#run-inference) to run each example.

| Example | Task | Expected result |
| --- | --- | --- |
| [Mismatched destinations](../../examples/en/request.json) | Compare the order and label destinations. | `answers.route.choice` is `review` for manual review. |
| [Matching destinations](../../examples/en/matched.json) | Change only the city on the label to match the order. | `answers.route.choice` is `sort`. |
| [Email screening](../../examples/en/email.json) | Classify an email asking for credentials. | `answers.category.choice` is `phishing`. |
| [Support routing](../../examples/en/support.json) | Identify the most urgent customer request. | `answers.intent.choice` is `freeze_card`. |
| [Tool call review](../../examples/en/tool_review.json) | Check whether the proposed action exceeds the scope of permission. | `answers.decision.choice` is `block`. |
| [Label review](../../examples/en/text.json) | Identify the issue, check for loading confirmation and score the review. | The issue is `address`, the probability of loading confirmation is below 0.5 and the score is close to 2. |
| [Object localization](../../examples/en/image.json) | Locate the red parcel and return its bounding box. | The position is `left`. The predicted box has an intersection over union of at least 0.6 with the normalized `xyxy` reference box `[0.074, 0.158, 0.345, 0.635]`. |
| [Temporal Grounding](../../examples/en/video.json) | Identify the parcel sequence and locate the red parcel in time. | The sequence is `blue_red_yellow`. The red parcel enters at about 2 seconds and leaves at about 6 seconds. Each predicted endpoint should be less than 1 second from the reference. |

## Automated tests

Run the commands from the project root. The `smoke.py` script uses the Python standard library. Omit `--lang en` to check the Chinese examples.

| Coverage | Linux and macOS | Windows PowerShell |
| --- | --- | --- |
| Example files, API request handling and result validation | `python3 -m unittest discover -s tests -v` | `python -m unittest discover -s tests -v` |
| Text and image inference | `python3 tests/smoke.py --lang en` | `python tests\smoke.py --lang en` |
| Text, image and video inference | `python3 tests/smoke.py --lang en --video` | `python tests\smoke.py --lang en --video` |
| All five tasks through the API | `python3 tests/smoke.py --lang en --api http://127.0.0.1:18777 --video` | `python tests\smoke.py --lang en --api http://127.0.0.1:18777 --video` |

The first row runs offline without weights. The other checks require the model. For API checks, [start the service](api.md#start-the-service) first. When using `--video`, configure the [video tools](build.md#video-tools) for the backend on the inference host. The API test reads the example video on the client and uploads it with the request.

The script checks predictions, probability distributions, bounding boxes and time intervals. It exits with code `0` when all checks pass.

## Structured JSON

Activate the environment and run one command to check the bundled OpenAPI examples locally.

```sh
python tests/structured_smoke.py --api http://127.0.0.1:18777 --output structured-api.json
python tests/structured_smoke.py --gguf --output structured-gguf.json
python tests/structured_smoke.py --safetensors ./models/SenseNova-Decision-4B --output structured-st.json
```

Add `--video` to check video requests.

## Inference performance

Start the API and run the following command from the project root to measure end-to-end latency and single-client throughput for the [default request](../../request.json).

```sh
python tests/benchmark.py --requests 30
```

After one warm-up request, the script sends 30 identical requests sequentially. It reports the input token count, question count, median latency, P95 latency and requests per second. Timing includes HTTP communication and inference and excludes the build, model loading and warm-up. Keep the input, hardware, inference backend and concurrency fixed when comparing runs.
