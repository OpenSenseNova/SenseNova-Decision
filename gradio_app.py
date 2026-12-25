"""Run the SenseNova-Decision demo with a local model or a running HTTP API."""
import argparse
from contextlib import ExitStack, closing
from functools import partial
from html import escape
import json
import os
from pathlib import Path
import signal
import socket
import sys
from urllib.parse import urlsplit

from examples.api_client import HERE, load_example, predict, video_data
from examples.locate import image_data, make_request
from serve_sensenova_decision import MODEL, RequestError, create_worker, parse_args as service_args

ASSETS = HERE / "assets"
QUESTION_TYPES = {"choice": "Choice", "score": "Score", "noul": "Noul",
                  "bbox": "Box", "box": "Box", "temporal_grounding": "Temporal Grounding"}
LOCALIZATION = {"image": "bbox", "video": "temporal_grounding"}
TEXT_CASES = {
    "text": ("面单复核", "Label review"),
    "support": ("客服请求分流", "Support routing"),
    "email": ("识别钓鱼邮件", "Email screening"),
    "tool_review": ("审核工具调用", "Tool call review"),
    "route": ("收件城市不一致", "Mismatched destinations"),
    "matched": ("收件城市一致", "Matching destinations"),
}


def text_example(case, lang="zh"):
    if case not in TEXT_CASES:
        raise ValueError("Unknown example.")
    payload = load_example("request.json" if case == "route" else case + ".json", lang)
    return payload["state"], json.dumps(payload["questions"], ensure_ascii=False, indent=2)


def question_types(kind):
    return {key: name for key, name in QUESTION_TYPES.items()
            if key not in LOCALIZATION.values() or key == LOCALIZATION.get(kind)}


def editor_example(kind, case, lang="zh"):
    """Read the same State and Questions as the API examples, without embedding the media."""
    if case == "custom":
        qtype = LOCALIZATION.get(kind, "choice")
        question = {"type": qtype, "instructions": ""}
        if qtype == "choice":
            question["criteria"] = {"a": "", "b": ""}
        return "", json.dumps({"q1": question})
    if kind == "text":
        return text_example(case, lang)
    request = load_example(kind + ".json", lang)
    if case != kind:
        video = kind == "video"
        if lang == "en":
            target = (f"From the moment the {case} parcel enters on the left until it leaves the frame on the right"
                      if video else f"The {case} parcel")
        else:
            color = {"blue": "蓝色", "yellow": "黄色", "brown": "棕色"}[case]
            target = color + ("包裹从画面左侧进入，直到从右侧完全离开的整个过程" if video else "包裹")
        request["questions"] = {"event" if video else "object": {
            "type": LOCALIZATION[kind], "instructions": target, kind: 0}}
    return request["state"], json.dumps(request["questions"], ensure_ascii=False)


def parse_questions(raw, kind, lang="zh"):
    """Keep edits as ordered rows until IDs are validated, so duplicates cannot overwrite a question."""
    def tr(zh, en):
        return zh if lang == "zh" else en

    def clean(value):
        return value.strip() if isinstance(value, str) else ""

    rows = json.loads(raw)
    # Native example files and Gradio API clients use the keyed object form.
    if isinstance(rows, dict):
        rows = [dict(q, id=key) if isinstance(q, dict) else None for key, q in rows.items()]
    if not isinstance(rows, list) or not rows:
        raise ValueError(tr("请至少添加一道题。", "Add at least one question."))
    allowed = question_types(kind)
    questions = {}
    for i, row in enumerate(rows, 1):
        key = clean(row.get("id")) if isinstance(row, dict) else ""
        if not key or key in questions:
            raise ValueError(tr(f"第 {i} 题的 Question ID 不能为空或重复。",
                                f"Question {i} needs a unique, nonempty Question ID."))
        qtype = row.get("type")
        if qtype == "box":
            qtype = "bbox"
        if not isinstance(qtype, str) or qtype not in allowed:
            raise ValueError(tr(f"「{key}」的题型不适用于当前输入。", f"Unsupported Type for “{key}”."))
        prompt = clean(row.get("instructions"))
        if not prompt:
            raise ValueError(tr(f"请填写「{key}」的 Instructions。", f"Enter Instructions for “{key}”."))
        question = {"type": qtype, "instructions": prompt}
        criteria = row.get("criteria")
        if qtype == "choice":
            entries = list(criteria.items()) if isinstance(criteria, dict) else criteria
            if not isinstance(entries, list) or not 2 <= len(entries) <= 255:
                raise ValueError(tr(f"「{key}」需包含 2 至 255 个选项。", f"Provide 2–255 options for “{key}”."))
            options = {}
            for pair in entries:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(tr(f"请检查「{key}」的选项。", f"Check the options for “{key}”."))
                label, description = map(clean, pair)
                if not label or label in options or not description:
                    raise ValueError(tr(f"请补全「{key}」的选项 ID 和描述，选项 ID 不能重复。",
                                        f"Each option in “{key}” needs a unique ID and a description."))
                options[label] = description
            question["criteria"] = options
        elif qtype == "score":
            if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10 or not all(map(clean, criteria)):
                raise ValueError(tr(f"请为「{key}」从低到高填写 2 至 10 个等级。",
                                    f"Enter 2–10 levels from low to high for “{key}”."))
            question["criteria"] = [clean(c) for c in criteria]
        elif qtype == "noul":
            if criteria:
                if not isinstance(criteria, dict) or set(criteria) != {"false", "true"}:
                    raise ValueError(tr(f"请检查「{key}」的判断条件。", f"Check the criteria for “{key}”."))
                rules = {name: clean(value) for name, value in criteria.items()}
                if any(rules.values()):
                    if not all(rules.values()):
                        raise ValueError(tr(f"「{key}」的 false 和 true 需同时填写或同时留空。",
                                            f"Fill in both false and true for “{key}”, or leave both blank."))
                    question["criteria"] = rules
        else:
            question[kind] = 0
        questions[key] = question
    return questions


def build_request(kind, state, raw, filename=None, lang="zh"):
    if not isinstance(state, str) or not state.strip():
        raise ValueError("请填写 State。" if lang == "zh" else "Enter a State.")
    payload = {"state": state, "questions": parse_questions(raw, kind, lang)}
    if kind != "text":
        if not filename:
            raise ValueError("请上传文件或还原示例。" if lang == "zh" else "Upload a file or reset the example.")
        if kind == "image":
            payload["images"] = [image_data(Path(filename))]
        else:
            payload["videos"] = [{"data": video_data(Path(filename))}]
    return payload


def text_request(state, questions):
    return build_request("text", state, questions)


def media_request(kind, filename, target, lang="zh"):
    """Keep the original Gradio client shorthand for a single media target."""
    if not filename:
        raise ValueError("Upload a file or restore the example.")
    if not (target or "").strip():
        return build_request(kind, *editor_example(kind, kind, lang), filename, lang)
    path = Path(filename)
    payload = make_request(path, target.strip(), video=kind == "video")
    if kind == "video":
        payload["videos"] = [{"data": video_data(path)}]
    return payload


def evaluate(infer, kind, state, raw, filename=None, lang="zh"):
    """Submit the whole form once, then render the returned answers in question order."""
    if kind != "text" and not (raw or "").lstrip().startswith(("{", "[")):
        # Existing Gradio clients can still pass a file and a target.
        payload = media_request(kind, filename, raw, lang)
    else:
        payload = build_request(kind, state, raw, filename, lang)
    result = infer(payload)
    questions = payload["questions"]
    boxed = draw_box(filename, result["answers"], questions) if kind == "image" else None
    return render_answers(result, questions, lang), result, boxed


def probability(value):
    if 0 < value < 0.0001:
        return "&lt;0.01%"
    if 0.9999 < value < 1:
        return "&gt;99.99%"
    return f"{value:.2%}"


def render_answers(result, questions, lang="zh"):
    """Show the decision first. User-provided questions and labels are plain text."""
    def tr(zh, en):
        return zh if lang == "zh" else en

    tokens = result["usage"]["input_tokens"]
    timing = f' · {result["wall_ms"]/1000:.2f} s' if "wall_ms" in result else ""
    parts = [f'<div class="result-title"><h3>Answers</h3>'
             f'<small>{tokens:,} tokens{timing}</small></div>']
    answers = result["answers"]
    box_index = 0
    multiple_boxes = sum(answer["type"] in ("bbox", "box") for answer in answers.values()) > 1
    for key in dict.fromkeys([*questions, *answers]):
        answer = answers[key]
        kind = answer["type"]
        question = questions.get(key, {})
        prompt = escape(str(question.get("instructions", "")))
        parts.append("<section>")
        name = QUESTION_TYPES[kind]
        if kind in ("bbox", "box") and multiple_boxes:
            box_index += 1
            name += f" {box_index}"
        parts.append(f'<div class="answer-key"><b>{escape(key)}</b><span>{name}</span></div>')
        if prompt:
            parts.append(f'<p>{prompt}</p>')
        if kind == "choice":
            criteria = question.get("criteria", {})
            labels = criteria if isinstance(criteria, dict) else {}
            choices = sorted(answer["probabilities"].items(),
                             key=lambda item: (item[0] != answer["choice"], -item[1]))
            for i, (option, p) in enumerate(choices):
                if i == 1:
                    title = tr("其他选项", "Other options")
                    parts.append(f'<details><summary>{title} ({len(choices)-1})</summary>')
                label = escape(str(labels.get(option, option)))
                style = "winner" if option == answer["choice"] else "other"
                parts.append(f'<div class="{style}"><span>{label}</span><b>{probability(p)}</b>'
                             f'<div class="track"><i style="width:{p:.4%}"></i></div></div>')
            if len(choices) > 1:
                parts.append("</details>")
        elif kind == "score":
            parts.append(f'<strong>{answer["score"]:.3f} / {len(answer["legend"]) - 1}</strong>')
        elif kind == "noul":
            if "raw_noul" in answer:
                parts.append(
                    f'<strong>{tr("原始为真概率", "Raw P(true)")} · {probability(answer["raw_noul"])}</strong>'
                )
                if "noul_rule" in answer:
                    rule_name = escape(str(answer["noul_rule"]))
                    meta_items = [rule_name]
                    if "threshold" in answer:
                        meta_items.append(f'threshold={answer["threshold"]:g}')
                    if "tie_breaks_true" in answer:
                        tie_text = (
                            tr("平票归真", "tie -> true")
                            if answer["tie_breaks_true"]
                            else tr("平票归假", "tie -> false")
                        )
                        meta_items.append(tie_text)
                    score_label = tr("阈值决策分数", "Threshold decision score")
                    meta_suffix = f" ({', '.join(meta_items)})"
                else:
                    score_label = tr("变换后分数", "Transformed score")
                    meta_suffix = ""
                parts.append(
                    f'<div class="decision-score"><span>{score_label}{meta_suffix}</span> · '
                    f'<b>{answer["noul"]:.3f}</b></div>'
                )
            else:
                parts.append(f'<strong>{tr("为真概率", "P(true)")} · {probability(answer["noul"])}</strong>')
        elif kind in ("bbox", "box"):
            if "bbox" in answer:
                box = answer["bbox"]
                coords = ", ".join(f'{box[k]:.3f}' for k in ("x1", "y1", "x2", "y2"))
            else:
                box = answer["box"]
                coords = ", ".join(f'{box[k]:.3f}' for k in ("left", "top", "right", "bottom"))
            if "confidence" in answer and answer["confidence"] is not None:
                confidence = answer["confidence"]
                if "raw_confidence" in answer:
                    raw_conf = answer["raw_confidence"]
                    rule_name = escape(str(answer.get("confidence_rule", "logit_scale_v1")))
                    parts.append(
                        f'<div class="box-result"><span>{tr("原始预测 IoU", "Raw predicted IoU")}</span>'
                        f'<b>{probability(raw_conf)}</b>'
                        f'<div class="track"><i style="width:{raw_conf:.4%}"></i></div></div>'
                    )
                    parts.append(
                        f'<div class="box-result"><span>{tr("变换定位分数", "Scaled box score")} ({rule_name})</span>'
                        f'<b>{confidence:.3f}</b></div>'
                    )
                else:
                    parts.append(f'<div class="box-result"><span>{tr("定位置信度", "Confidence")}</span>'
                                 f'<b>{probability(confidence)}</b>'
                                 f'<div class="track"><i style="width:{confidence:.4%}"></i></div></div>')
            parts.append(f'<details><summary>{tr("归一化坐标", "Normalized coordinates")}</summary>'
                         f'<code>({coords})</code></details>')
        elif kind == "temporal_grounding":
            start, end = answer["segment"]
            duration = answer["duration"]
            parts.append(f'<strong>{start:.2f} – {end:.2f} s</strong>'
                         f'<div class="track time"><i style="margin-left:{start/duration:.3%};'
                         f'width:{(end-start)/duration:.3%}"></i></div>'
                         f'<div class="axis"><span>0 s</span><span>{duration:.2f} s</span></div>')
        parts.append("</section>")
    return '<div class="answers" aria-live="polite">' + "".join(parts) + '</div>'


def draw_box(path, answers, questions):
    boxes = [answers[key]["bbox"] for key in questions if answers[key]["type"] == "bbox"]
    if not boxes:
        return None
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    size = max(16, w // 35)
    for index, b in enumerate(boxes, 1):
        xy = (b["x1"] * w, b["y1"] * h, b["x2"] * w, b["y2"] * h)
        draw.rectangle(xy, outline="#132b30", width=max(4, w // 160))
        draw.rectangle(xy, outline="#7affe0", width=max(2, w // 260))
        if len(boxes) > 1:
            x, y = xy[:2]
            draw.rectangle((x, y, x + size, y + size), fill="#7affe0")
            draw.text((x + size / 2, y + size / 2), str(index), fill="#132b30",
                      font=ImageFont.load_default(size=int(size * .7)), anchor="mm")
    return image


def build_demo(gr, infer, remote=False, lang="en"):
    def tr(zh, en):
        return zh if lang == "zh" else en

    private = dict(queue=False, api_visibility="private", show_progress="hidden")
    editor_js = Path(__file__).with_name("gradio_questions.js").read_text(encoding="utf-8")

    def panel(kind):
        is_text, is_image = kind == "text", kind == "image"
        if is_text:
            cases = [(tr(*labels), key) for key, labels in TEXT_CASES.items()]
        else:
            filename = str(ASSETS / ("parcels.jpg" if is_image else "conveyor.mp4"))
            cases = [(tr("包裹位置", "Parcel positions") if is_image else tr("传送带分拣", "Conveyor belt"), "example"),
                     (tr("棕色包裹", "Brown parcel"), "brown") if is_image else (tr("黄色包裹", "Yellow parcel"), "yellow"),
                     (tr("蓝色包裹", "Blue parcel"), "blue")]
        cases.append((tr("空白任务", "Blank task"), "custom"))
        initial_state, initial_questions = editor_example(kind, kind, lang)
        outputs = []
        with gr.Row(elem_classes=["workspace", kind + "-panel"], equal_height=False):
            with gr.Column(min_width=0, elem_classes="material"):
                with gr.Row(elem_classes="toolbar"):
                    gr.HTML('<h2>State</h2>', apply_default_css=False, min_width=70)
                    case = gr.Dropdown(cases, value=cases[0][1], label=tr("示例", "Example"), show_label=False,
                                       interactive=True, filterable=False, min_width=125, elem_classes="examples")
                    reset = gr.Button(tr("还原示例", "Reset"), scale=0, min_width=80, elem_classes="reset")
                if not is_text:
                    options = dict(value=filename, interactive=False, show_label=False, elem_classes="original")
                    if is_image:
                        source = gr.Image(type="filepath", label=tr("图像", "Image"), buttons=["fullscreen"], **options)
                        outputs.append(gr.Image(label=tr("目标边界框", "Bounding box"), interactive=False,
                                                type="pil", visible=False, format="png", show_label=False,
                                                elem_classes="boxed", buttons=["fullscreen", "download"]))
                    else:
                        source = gr.Video(label=tr("视频", "Video"), buttons=[], **options)
                    with gr.Row(elem_classes="media-tools"):
                        if is_image:
                            compare = gr.Checkbox(label=tr("查看原图", "Show original"), value=False, interactive=True,
                                                  container=False, min_width=85, scale=0, elem_classes="compare")
                        upload = gr.UploadButton(tr("更换图片", "Replace image") if is_image else tr("更换视频", "Replace video"),
                                                 file_types=[".jpg", ".jpeg", ".png"] if is_image else [".mp4"],
                                                 min_width=90, scale=0, size="sm", elem_classes="replace")
                state = gr.Textbox(value=initial_state, label="State", show_label=False, lines=4 if is_text else 2,
                                   placeholder=tr("填写所有问题共用的背景信息", "Enter the shared context for all questions"),
                                   max_lines=12, interactive=True, elem_classes="passage")

            with gr.Column(min_width=0, elem_classes=["controls", lang]):
                field = gr.HTML(value=initial_questions, label="Questions", html_template='<div class="editor"></div>',
                                js_on_load=editor_js, apply_default_css=False, lang_code=lang,
                                question_types=question_types(kind), elem_classes="questions")
                with gr.Row(elem_classes="actions"):
                    submit = gr.Button(tr("运行推理", "Run inference"), variant="primary", min_width=125)
            with gr.Column(elem_classes="results", min_width=0):
                report = gr.HTML(value="", elem_classes="report", apply_default_css=False)
                outputs.append(report)
                with gr.Accordion(tr("完整响应", "Full response"), open=False, elem_classes="response"):
                    outputs.append(gr.JSON(show_label=False, open=False, visible=False))

        def display(summary="", result=None, boxed=None):
            values = [summary, gr.update(value=result, visible=result is not None)]
            if is_image:
                values.insert(0, gr.update(value=boxed, visible=boxed is not None))
            return values

        def run(value, task, context=None):
            try:
                text, filename = (value, None) if is_text else (context, value)
                return display(*evaluate(infer, kind, text, task, filename, lang))
            except json.JSONDecodeError:
                message = tr("请检查问题格式和 API 响应。", "Check Questions and the API response.")
                return display(f'<p role="alert">{message}</p>')
            except (OSError, RequestError, ValueError, TypeError, KeyError) as exc:
                return display(f'<p role="alert">{escape(str(exc))}</p>')

        inputs = [state, field] if is_text else [source, field, state]
        job = submit.click(run, inputs, outputs, api_name=kind, concurrency_id="model",
                           concurrency_limit=1, show_progress="full", show_progress_on=report)
        events = dict(**private, cancels=[job])
        clear_outputs = [compare, *outputs] if is_image else outputs

        def clear():
            return [*([False] if is_image else []), *display()]

        def restore(selected):
            return [*editor_example(kind, kind if selected == "example" else selected, lang), *clear()]

        gr.on([field.change, state.input], clear, [], clear_outputs, trigger_mode="always_last", **events)
        changes = [state, field, *clear_outputs]
        case.input(restore, case, changes, **events)
        if is_text:
            reset.click(restore, case, changes, **events)
        else:
            # Replacing a file keeps the current questions, including unsaved edits.
            upload.upload(lambda path: [path, *clear()], upload, [source, *clear_outputs], **events)
            reset.click(lambda selected: [filename, *restore(selected)], case, [source, *changes], **events)

    mode = "HTTP API" if remote else tr("本地模型", "Local model")
    wordmark = escape(MODEL).replace("Decision", "<em>Decision</em>")
    with gr.Blocks(title=MODEL, analytics_enabled=False,
                   delete_cache=(3600, 86400)) as demo:
        appearance = tr("浅色外观", "Light appearance")
        gr.HTML(f"""
            <header id="mast">
              <h1>{wordmark}</h1>
              <div class="utilities">
                <span class="mode">{mode}</span>
                <button type="button" aria-label="{appearance}" aria-pressed="false">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"
                       stroke-linecap="round" aria-hidden="true">
                    <g class="sun"><circle cx="12" cy="12" r="4"/>
                      <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4L19 5"/>
                    </g>
                    <path class="moon" d="M20.8 14.2A9 9 0 0 1 9.8 3.2a9 9 0 1 0 11 11Z"/>
                  </svg>
                </button>
              </div>
            </header>
        """, apply_default_css=False, js_on_load="""
            const button = element.querySelector("button");
            const key = "sensenova-decision-appearance";
            function apply(light) {
                document.body.classList.toggle("dark", !light);
                button.setAttribute("aria-pressed", String(light));
            }
            let theme = new URLSearchParams(location.search).get("__theme");
            try { theme ??= localStorage.getItem(key); } catch {}
            apply(theme === "light");
            button.addEventListener("click", () => {
                const light = button.getAttribute("aria-pressed") !== "true";
                apply(light);
                try { localStorage.setItem(key, light ? "light" : "dark"); } catch {}
            });
        """)
        with gr.Tabs(elem_id="tasks"):
            for key, title in (("image", tr("图像", "Image")), ("text", tr("文本", "Text")),
                               ("video", tr("视频", "Video"))):
                with gr.Tab(title):
                    panel(key)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--api", help="Use a running service, e.g. http://127.0.0.1:18777")
    backend.add_argument("--safetensors", help="Use a local model.safetensors file or directory")
    parser.add_argument("--host", default="127.0.0.1", help="Gradio listen address (default: %(default)s)")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port (default: %(default)s)")
    parser.add_argument("--lang", choices=("zh", "en"), default="en", help="Language of the interface and examples (default: %(default)s)")
    parser.add_argument("--open", action="store_true", help="Open the demo in your default browser")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Expected a port between 1 and 65535.")
    if args.api is not None:
        api = urlsplit(args.api)
        if api.scheme not in ("http", "https") or not api.hostname or api.query or api.fragment:
            parser.error("Provide an HTTP(S) service base URL with --api.")
    # Avoid loading a second model when the demo is already running.
    family, _, _, _, address = socket.getaddrinfo(args.host, args.port, type=socket.SOCK_STREAM)[0]
    with socket.socket(family, socket.SOCK_STREAM) as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            check.bind(address)
        except OSError as exc:
            parser.error(f"{args.host}:{args.port} 无法监听，请检查已启动的服务或用 --port 指定其他端口。"
                         if args.lang == "zh" else f"Cannot listen on {args.host}:{args.port} ({exc}). Check running services or use --port.")
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    try:
        import gradio as gr
    except ImportError as exc:
        sys.exit(f"{exc}. Run 'uv pip install -r requirements-gradio.txt' in the project environment.")
    if not gr.__version__.startswith("6.") or int(gr.__version__.split(".")[1]) < 10:
        sys.exit("Update the demo environment with 'uv pip install -r requirements-gradio.txt'.")

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as stack:
        if args.api:
            infer = partial(predict, api=args.api)
        else:
            options = ["--safetensors", args.safetensors] if args.safetensors else []
            worker = stack.enter_context(closing(create_worker(service_args(options))))
            worker.warmup()
            infer = partial(worker.predict, parts={})
        demo = build_demo(gr, infer, remote=bool(args.api), lang=args.lang)
        theme = gr.themes.Base(primary_hue="orange", neutral_hue="stone", radius_size="sm",
                               font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"]).set(
            body_background_fill="#f6f5f1", body_background_fill_dark="#171717",
            body_text_color_subdued="#66615b", body_text_color_subdued_dark="#b4b2af",
        )
        demo.launch(server_name=args.host, server_port=args.port, inbrowser=args.open, share=False, footer_links=[],
                    allowed_paths=[str(ASSETS / "parcels.jpg"), str(ASSETS / "conveyor.mp4")],
                    theme=theme, css=Path(__file__).with_name("gradio.css").read_text(encoding="utf-8"),
                    max_file_size="190mb", enable_monitoring=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RequestError, RuntimeError, ValueError) as error:
        sys.exit(f"Cannot start Gradio: {error}")
