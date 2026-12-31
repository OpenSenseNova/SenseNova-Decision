"""OpenAPI descriptions for the local decision service. No runtime dependencies."""

MODEL = "SenseNova-Decision"
IMAGE_HEADER = "SenseNova-Danger-Zone-Images"


def ref(name):
    return {"$ref": "#/components/schemas/" + name}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields)}


def array(item, **limits):
    return {"type": "array", "items": item, **limits}


def mapping(values, **limits):
    return {"type": "object", "additionalProperties": values, **limits}


def schemas(
    allowed_models=(MODEL,),
    *,
    base_model=None,
    default_profile="raw",
    enable_profile_routes=False,
    allow_request_profile=False,
):
    text = {"type": "string"}
    names = tuple(allowed_models) if allowed_models else (MODEL,)
    default_model = base_model if base_model else names[0]
    model = (
        {"type": "string", "const": default_model}
        if len(names) == 1
        else {"type": "string", "enum": list(names)}
    )
    if enable_profile_routes:
        profile_prop = {
            "type": "string",
            "enum": ["raw", "default", "decisive"],
            "description": (
                f"Optional per-request output profile override. When omitted, the bare model "
                f"route ({default_model}) defaults to '{default_profile}', while suffix-locked "
                f"routes ({default_model}-raw and {default_model}-decisive) use their locked "
                f"suffix profile and reject conflicting values with HTTP 400."
            ),
        }
    else:
        profile_prop = {
            "type": "string",
            "enum": ["raw", "default", "decisive"],
            "default": default_profile,
            "description": (
                f"Optional per-request output profile override on {default_model} "
                f"(defaults to '{default_profile}' when omitted)."
            ),
        }
    number = {"type": "number"}
    probability = {"type": "number", "minimum": 0, "maximum": 1}
    index = {"type": "integer", "const": 0}
    seconds = {"type": "number", "minimum": 0}
    px_budget = {"type": "integer", "minimum": 65536, "maximum": 3276800, "default": 1638400}
    c2f_config = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "enabled": {
                "type": "boolean",
                "default": True,
                "description": (
                    "Defaults to true when a coarse_to_fine config object is provided "
                    "(pass false to disable); requests omitting coarse_to_fine inherit "
                    "the server default (disabled unless --coarse-to-fine is set)."
                ),
            },
            "coarse_max_pixels": px_budget,
            "refine_max_pixels": px_budget,
            "trigger_area_ratio": {**probability, "default": 0.15},
            "trigger_min_image_pixels": {"type": "integer", "minimum": 0, "default": 1638400},
            "crop_expand_ratio": {"type": "number", "minimum": 1, "default": 4.0},
            "min_crop_size": {"type": "integer", "minimum": 1, "default": 1024},
        },
    }
    coarse_to_fine = {"oneOf": [{"type": "boolean"}, ref("CoarseToFineConfig")]}
    content = {"type": ["string", "object", "array"]}
    description = {"type": ["string", "object", "array", "null"]}
    options = mapping(description, minProperties=1, maxProperties=255)
    levels = array(content, minItems=1, maxItems=10)
    media = {
        "type": "object",
        "properties": {"format": text, "data_base64": text, "data": text, "path": text, "part": text},
        "oneOf": [{"required": [key]} for key in ("data_base64", "data", "path", "part")],
    }
    frames = obj(frames=array(text), timestamps=array(seconds), duration=seconds)
    asset = {"type": "object", "properties": {"type": {"enum": ["image", "video"]}},
             "allOf": [{"anyOf": [ref("Media"), ref("VideoFrames"), {"required": ["part"]}]}]}
    structured_asset = {
        "type": "object",
        "properties": {"type": {"const": "image"}, "format": {"enum": ["png", "jpg", "jpeg"]},
                       "data_base64": text, "part": text},
        "anyOf": [{"required": ["format", "data_base64"]}, {"required": ["part"]}],
    }

    def question(kind, required=(), **fields):
        return {"type": "object", "required": ["type", *required],
                "properties": {"type": {"const": kind}, "instructions": description, **fields}}

    questions = [
        question("choice", ["criteria"], criteria=options),
        question("score", ["criteria"], criteria=levels),
        question("noul", criteria={"type": ["object", "null"],
                                   "properties": {"true": description, "false": description}}),
        question("bbox", ["instructions"], image=index),
        question("box", image=index),
        question("temporal_grounding", ["instructions"], video=index),
    ]
    inputs = {
        "model": {**model, "default": default_model},
        "state": content,
        "image": {"oneOf": [text, ref("Media")]},
        "images": array({"oneOf": [text, ref("Media")]}),
        "videos": array({"oneOf": [text, ref("Media"), ref("VideoFrames")]}, maxItems=1),
        "assets": mapping(ref("Asset"), minProperties=1),
        "image_max_pixels": px_budget,
    }
    if allow_request_profile:
        inputs["profile"] = profile_prop
    route_note = (
        f" Exposed routes: {', '.join(names)} (suffixes -raw and -decisive lock the active profile)."
        if enable_profile_routes
        else ""
    )
    request_forbidden = [
        ["image", "videos"],
        ["image", "assets"],
        ["images", "videos"],
        ["images", "assets"],
        ["videos", "assets"],
    ]
    if not allow_request_profile:
        request_forbidden.append(["profile"])
    request = {
        "type": "object", "required": ["questions"],
        "description": "Requests use the structured format by default. Native media fields or bbox and "
                       "temporal_grounding questions select the native format. Native choice and score require "
                       "at least two options or levels." + route_note,
        "properties": {**inputs, "coarse_to_fine": coarse_to_fine, "questions": {"oneOf": [
            mapping(ref("Question"), minProperties=1), array(ref("Question"), minItems=1)]}},
        "not": {"anyOf": [{"required": pair} for pair in request_forbidden]},
    }
    structured_props = {
        "model": inputs["model"],
        "state": content,
        "questions": mapping(ref("StructuredQuestion"), minProperties=1),
        "assets": mapping(ref("StructuredAsset"), minProperties=1),
        "image_max_pixels": px_budget,
        "coarse_to_fine": coarse_to_fine,
    }
    if allow_request_profile:
        structured_props["profile"] = profile_prop
    structured_forbidden = ["images", "image", "videos", "audio", "files"]
    if not allow_request_profile:
        structured_forbidden.append("profile")
    structured_request = {
        "type": "object", "required": ["state", "questions"],
        "description": "Use image asset IDs in string values. Each image reference uses part of the question’s context budget. "
                       "A box question requires exactly one image reference." + route_note,
        "properties": structured_props,
        "not": {"anyOf": [{"required": [key]} for key in structured_forbidden]},
    }
    choice_request = {
        "type": "object", "required": ["options"],
        "properties": {**inputs, "question": text, "options": array(text, minItems=2, maxItems=255)},
    }
    if not allow_request_profile:
        choice_request["not"] = {"required": ["profile"]}

    def answer(kind, optional=None, **fields):
        schema = obj(type={"const": kind}, **fields)
        if optional:
            schema["properties"] = {**schema["properties"], **optional}
        return schema

    def coordinates(*names):
        return obj(**{name: probability for name in names})

    location = {
        "image": index,
        "confidence": probability,
        "confidence_type": {"type": "string", "enum": ["predicted_iou", "logit_scaled_iou"]},
    }
    unit = {"const": "seconds"}
    noul_decisive_meta = {
        "raw_noul": probability,
        "noul_rule": {"type": "string", "enum": ["binary_threshold_v1", "piecewise_smooth_v1"]},
        "threshold": probability,
        "tie_breaks_true": {"type": "boolean"},
        "decisive_floor": probability,
    }
    box_decisive_meta = {
        "raw_confidence": probability,
        "confidence_rule": {"type": "string", "const": "logit_scale_v1"},
    }
    prob_decisive_meta = {"raw_probabilities": mapping(probability)}
    answers = [
        answer("choice", optional=prob_decisive_meta, choice=text,
               probabilities=mapping(probability), confidence=probability),
        answer("score", optional=prob_decisive_meta, score=number, legend=mapping(content),
               probabilities=mapping(probability), confidence=probability),
        answer("noul", optional=noul_decisive_meta, noul=probability),
        answer("bbox", optional=box_decisive_meta, bbox=coordinates("x1", "y1", "x2", "y2"),
               coordinate_format={"const": "normalized_xyxy"}, **location),
        answer("box", optional={
            "image": index,
            "confidence_type": {"type": "string", "enum": ["predicted_iou", "logit_scaled_iou"]},
            **box_decisive_meta,
        }, box=coordinates("left", "top", "right", "bottom"),
               confidence={"anyOf": [probability, {"type": "null"}]}),
        answer("temporal_grounding", video=index, duration=seconds, unit=unit,
               segment=array(seconds, minItems=2, maxItems=2), start_time=seconds, end_time=seconds,
               normalized_segment=array(probability, minItems=2, maxItems=2),
               time_segment=obj(start=seconds, end=seconds, unit=unit),
               confidence=probability, confidence_type={"const": "predicted_temporal_iou"}),
    ]
    structured_box_answer = answer(
        "box",
        optional={**box_decisive_meta, "confidence_type": {"const": "logit_scaled_iou"}},
        box=coordinates("left", "top", "right", "bottom"),
        confidence={"anyOf": [probability, {"type": "null"}]},
    )
    count = {"type": "integer", "minimum": 0}
    usage_schema = obj(input_tokens=count, output_tokens=count)
    common = {"model": model, "wall_ms": number, "usage": usage_schema}
    structured_answers = {"oneOf": [answers[0], answers[1], answers[2], structured_box_answer]}
    structured_result = {
        "type": "object",
        "required": ["model", "answers", "usage"],
        "additionalProperties": False,
        "description": "Strict three-field v1 structured response without wall_ms.",
        "properties": {
            "model": model,
            "answers": mapping(ref("StructuredAnswer"), minProperties=1),
            "usage": usage_schema,
        },
    }
    native_result = {
        "type": "object",
        "required": ["model", "answers", "usage", "wall_ms"],
        "additionalProperties": False,
        "description": "Native HTTP response including wall_ms timing.",
        "properties": {
            "answers": mapping(ref("Answer"), minProperties=1),
            **common,
        },
    }
    shorthand_result = {
        "type": "object",
        "required": [
            "model",
            "answers",
            "usage",
            "wall_ms",
            "choice",
            "choice_index",
            "probabilities",
         ],
        "additionalProperties": False,
        "description": (
            "Shorthand choice response on /v1/decisions or /v1/systemone "
            "including answers, wall_ms, and top-level choice fields."
        ),
        "properties": {
            "answers": mapping(ref("Answer"), minProperties=1),
            "choice": text,
            "choice_index": count,
            "probabilities": array(probability),
            **common,
        },
    }
    model_entry = {
        "type": "object",
        "required": ["name"],
        "additionalProperties": False,
        "properties": {
            "name": model,
            "profile": {"type": "string", "enum": ["raw", "decisive"]},
        },
    }
    precision_entry = obj(param_dtype=text, compute_dtype=text, output_dtype=text)
    block_bidirectional_status = {
        "type": "object",
        "description": (
            "Runtime status and counters for shared-state block-bidirectional attention on "
            "N>=2 multi-question requests (configured mode, effective mode, active flag, "
            "activation reason, capability config source, and hit/fallback counters; N=1 "
            "single-question requests strictly keep the native 24-GDN + 8-Full-Attention path)."
        ),
        "properties": {
            "mode": {"type": "string", "enum": ["off", "auto", "on"]},
            "configured_mode": {"type": "string", "enum": ["off", "auto", "on"]},
            "enabled": {"type": "boolean"},
            "reason": text,
            "capability_source": text,
            "checkpoint_is_causal": {"type": "boolean"},
            "checkpoint_declares_block_bidirectional": {"type": "boolean"},
            "exact_for_unmasked_bidirectional": {"type": "boolean"},
            "state_causal": {"type": "boolean"},
            "question_causal": {"type": "boolean"},
            "fast_path_calls": count,
            "fast_path_questions": count,
            "fallback_calls": count,
            "fallback_reasons": mapping(count),
            "cuda_graph_enabled": {"type": "boolean"},
            "cuda_graph_mode": {"type": "string", "enum": ["off", "lazy", "auto"]},
            "cuda_graph_disabled_reason": {"type": ["string", "null"]},
            "cuda_graph_hits": count,
            "cuda_graph_fallbacks": count,
            "cuda_graph_captured_buckets": array(array(count, minItems=3, maxItems=3)),
            "cuda_graph_capture_s": number,
        },
        "example": {
            "mode": "auto",
            "configured_mode": "auto",
            "enabled": False,
            "reason": "auto_unmasked_bidirectional_checkpoint",
            "capability_source": "builtin_config",
            "checkpoint_is_causal": False,
            "checkpoint_declares_block_bidirectional": False,
            "exact_for_unmasked_bidirectional": False,
            "state_causal": False,
            "question_causal": False,
            "fast_path_calls": 0,
            "fast_path_questions": 0,
            "fallback_calls": 0,
            "fallback_reasons": {},
            "cuda_graph_enabled": False,
            "cuda_graph_mode": "off",
            "cuda_graph_disabled_reason": "auto_unmasked_bidirectional_checkpoint",
            "cuda_graph_hits": 0,
            "cuda_graph_fallbacks": 0,
            "cuda_graph_captured_buckets": [],
            "cuda_graph_capture_s": 0.0,
        },
    }
    health_ok = {
        "type": "object",
        "required": ["status"],
        "properties": {
            "status": {"const": "ok"},
            "default_profile": {"type": "string", "enum": ["raw", "decisive"]},
            "enable_profile_routes": {"type": "boolean"},
            "allow_request_profile": {"type": "boolean"},
            "models": array(ref("ModelEntry"), minItems=1),
            "fla_fast_path": {"type": "object"},
            "prefill_fusion": {"type": "object"},
            "quantization": {"type": "object"},
            "cuda_graph": {"type": "object"},
            "block_bidirectional": block_bidirectional_status,
            "fp32_heads": mapping(text),
            "readout_precision": mapping(precision_entry),
            "image_max_pixels": px_budget,
            "coarse_to_fine": {
                **c2f_config,
                "required": list(c2f_config["properties"]),
                "properties": {
                    **c2f_config["properties"],
                    "enabled": {
                        "type": "boolean",
                        "description": "Whether coarse-to-fine refinement is enabled by default on this server.",
                    },
                },
            },
            "max_forward_passes": {"type": ["integer", "null"], "minimum": 1, "default": None},
        },
    }
    health_unavailable = {
        "type": "object",
        "required": ["status"],
        "properties": {
            "status": {"const": "unavailable"},
            "reason": text,
        },
    }
    error_schema = {
        "type": "object",
        "required": ["detail"],
        "properties": {"detail": text, "request_id": text},
    }
    return {
        "Media": media, "VideoFrames": frames, "Asset": asset, "StructuredAsset": structured_asset,
        "CoarseToFineConfig": c2f_config,
        "Question": {"oneOf": questions}, "Answer": {"oneOf": answers},
        "StructuredAnswer": structured_answers,
        "StructuredQuestion": {"oneOf": [questions[i] for i in (0, 1, 2, 4)]},
        "StructuredRequest": structured_request, "DecisionRequest": request, "ChoiceRequest": choice_request,
        "StructuredDecisionResult": structured_result,
        "NativeDecisionResult": native_result,
        "ShorthandDecisionResult": shorthand_result,
        "DecisionResult": {
            "type": "object",
            "required": ["model", "answers", "usage"],
            "description": (
                "Structured results strictly contain model, answers, and usage (no wall_ms). "
                "Native results add wall_ms, and shorthand ChoiceRequest submissions also "
                "include top-level choice, choice_index, and probabilities."
            ),
            "properties": {
                "answers": mapping(ref("Answer"), minProperties=1),
                "choice": text,
                "choice_index": count,
                "probabilities": array(probability),
                **common,
            },
            "oneOf": [
                ref("StructuredDecisionResult"),
                ref("NativeDecisionResult"),
                ref("ShorthandDecisionResult"),
            ],
        },
        "ChoiceResult": obj(choice=text, choice_index=count, probabilities=array(probability), **common),
        "ModelEntry": model_entry,
        "HealthStatus": health_ok,
        "HealthUnavailable": health_unavailable,
        "Error": error_schema,
        "CapacityError": obj(detail=array(obj(loc=array(text), msg=text, type=text))),
    }


def response(description, schema, headers=None):
    out = {"description": description, "content": {"application/json": {"schema": schema}}}
    if headers:
        out["headers"] = headers
    return out


def request_examples(route, *, base_model=MODEL):
    png = ("iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
           "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg==")
    return {name: {"value": value} for name, value in {
        "routing": route,
        "noul": {"state": "The parcel was not loaded.", "questions": {
            "loaded": {"type": "noul", "instructions": "Was the parcel loaded?"}}},
        "choice": {"model": base_model, "state": "The label is torn.", "questions": {
            "action": {"type": "choice", "criteria": {"scan": "Scan the label", "replace": "Replace the label"}}}},
        "score": {"state": {"checks": ["Scan passed", "Destination confirmed"]}, "questions": {
            "review": {"type": "score", "criteria": ["Pending", {"status": "Confirmed"}]}}},
        "box": {"state": "Find the red region in parcel-photo.", "questions": {"target": {"type": "box"}},
                "assets": {"parcel-photo": {"format": "png", "data_base64": png}}},
    }.items()}


def build_spec(
    example,
    endpoints,
    *,
    allowed_models=(MODEL,),
    base_model=None,
    default_profile="raw",
    enable_profile_routes=False,
    allow_request_profile=False,
):
    names = tuple(allowed_models) if allowed_models else (MODEL,)
    default_model = base_model if base_model else names[0]
    route = example["questions"]["route"]
    single = {"state": example["state"], "question": route["instructions"],
              "options": list(route["criteria"].values())}
    paths = {
        "/health": {"get": {"responses": {
            "200": response("Ready", ref("HealthStatus")),
            "503": response("Unavailable", ref("HealthUnavailable")),
        }}},
        "/v1/models": {"get": {"responses": {
            "200": response("Loaded model routes", obj(models=array(ref("ModelEntry"), minItems=1))),
        }}},
    }
    profile_headers = {
        "X-SenseNova-Profile": {
            "description": "Effective post-readout output profile for this response (raw or decisive).",
            "schema": {"type": "string", "enum": ["raw", "decisive"]},
        },
        "X-SenseNova-Profile-Config-Sha256": {
            "description": "SHA-256 hex digest of the effective profile configuration.",
            "schema": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
        "X-SenseNova-Noul-Rule": {
            "description": "Present when X-SenseNova-Profile is decisive; names the active Noul rule.",
            "required": False,
            "schema": {"type": "string", "enum": ["binary_threshold_v1", "piecewise_smooth_v1"]},
        },
        "X-SenseNova-Box-Confidence-Rule": {
            "description": "Present when X-SenseNova-Profile is decisive and box confidence scaling is active.",
            "required": False,
            "schema": {"type": "string", "const": "logit_scale_v1"},
        },
    }
    errors = {code: response(message, ref("Error")) for code, message in (
        ("400", "Invalid request"), ("408", "Request timed out"), ("413", "Request too large"),
        ("415", "Unsupported media type or encoding"), ("500", "Inference failed"),
        ("503", "Service unavailable or queue full"))}
    errors["422"] = response("Input exceeds model capacity", ref("CapacityError"))
    for path in endpoints:
        legacy = path == "/v1/decide"
        schema = ref("ChoiceRequest") if legacy else {
            "anyOf": [ref("StructuredRequest"), ref("DecisionRequest"), ref("ChoiceRequest")]}
        result = ref("ChoiceResult" if legacy else "DecisionResult")
        upload = obj(request={"type": "string", "contentMediaType": "application/json", "contentSchema": schema})
        upload["additionalProperties"] = {"type": "string", "format": "binary"}
        sample = (
            {"example": single}
            if legacy
            else {"examples": request_examples(example, base_model=default_model)}
        )
        paths[path] = {"post": {
            "requestBody": {"required": True, "content": {
                "application/json": {"schema": schema, **sample},
                "multipart/form-data": {"schema": upload},
            }},
            "responses": {"200": response("Decision results", result, headers=profile_headers), **errors},
        }}
        if not legacy:
            paths[path]["post"]["parameters"] = [{
                "name": IMAGE_HEADER, "in": "header",
                "description": "Required for structured requests with assets or box questions.",
                "schema": {"type": "string", "const": "true"},
            }]
    return {
        "openapi": "3.1.0",
        "info": {"title": default_model, "version": "v1"},
        "paths": paths,
        "components": {
            "schemas": schemas(
                names,
                base_model=default_model,
                default_profile=default_profile,
                enable_profile_routes=enable_profile_routes,
                allow_request_profile=allow_request_profile,
            )
        },
    }
