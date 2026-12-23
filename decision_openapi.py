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


def schemas():
    text = {"type": "string"}
    model = {"type": "string", "const": MODEL}
    number = {"type": "number"}
    probability = {"type": "number", "minimum": 0, "maximum": 1}
    index = {"type": "integer", "const": 0}
    seconds = {"type": "number", "minimum": 0}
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
        "model": {**model, "default": MODEL},
        "state": content,
        "image": {"oneOf": [text, ref("Media")]},
        "images": array({"oneOf": [text, ref("Media")]}),
        "videos": array({"oneOf": [text, ref("Media"), ref("VideoFrames")]}, maxItems=1),
        "assets": mapping(ref("Asset"), minProperties=1),
    }
    request = {
        "type": "object", "required": ["questions"],
        "description": "Requests use the structured format by default. Native media fields or bbox and "
                       "temporal_grounding questions select the native format. Native choice and score require "
                       "at least two options or levels.",
        "properties": {**inputs, "questions": {"oneOf": [
            mapping(ref("Question"), minProperties=1), array(ref("Question"), minItems=1)]}},
        "not": {"anyOf": [{"required": pair} for pair in
                          (["image", "videos"], ["image", "assets"], ["images", "videos"],
                           ["images", "assets"], ["videos", "assets"])]},
    }
    structured_request = {
        "type": "object", "required": ["state", "questions"],
        "description": "Use image asset IDs in string values. Each image reference uses part of the question’s context budget. "
                       "A box question requires exactly one image reference.",
        "properties": {"model": inputs["model"], "state": content,
                       "questions": mapping(ref("StructuredQuestion"), minProperties=1),
                       "assets": mapping(ref("StructuredAsset"), minProperties=1)},
        "not": {"anyOf": [{"required": [key]} for key in ("images", "image", "videos", "audio", "files")]},
    }
    choice_request = {
        "type": "object", "required": ["options"],
        "properties": {**inputs, "question": text, "options": array(text, minItems=2, maxItems=255)},
    }

    def answer(kind, **fields):
        return obj(type={"const": kind}, **fields)

    def coordinates(*names):
        return obj(**{name: probability for name in names})

    location = {"image": index, "confidence": probability, "confidence_type": {"const": "predicted_iou"}}
    unit = {"const": "seconds"}
    answers = [
        answer("choice", choice=text, probabilities=mapping(probability), confidence=probability),
        answer("score", score=number, legend=mapping(content), probabilities=mapping(probability),
               confidence=probability),
        answer("noul", noul=probability),
        answer("bbox", bbox=coordinates("x1", "y1", "x2", "y2"),
               coordinate_format={"const": "normalized_xyxy"}, **location),
        answer("box", box=coordinates("left", "top", "right", "bottom"),
               confidence={"anyOf": [probability, {"type": "null"}]}),
        answer("temporal_grounding", video=index, duration=seconds, unit=unit,
               segment=array(seconds, minItems=2, maxItems=2), start_time=seconds, end_time=seconds,
               normalized_segment=array(probability, minItems=2, maxItems=2),
               time_segment=obj(start=seconds, end=seconds, unit=unit),
               confidence=probability, confidence_type={"const": "predicted_temporal_iou"}),
    ]
    count = {"type": "integer", "minimum": 0}
    common = {"model": model, "wall_ms": number, "usage": obj(input_tokens=count, output_tokens=count)}
    return {
        "Media": media, "VideoFrames": frames, "Asset": asset, "StructuredAsset": structured_asset,
        "Question": {"oneOf": questions}, "Answer": {"oneOf": answers},
        "StructuredQuestion": {"oneOf": [questions[i] for i in (0, 1, 2, 4)]},
        "StructuredRequest": structured_request, "DecisionRequest": request, "ChoiceRequest": choice_request,
        "DecisionResult": {"type": "object", "required": ["model", "answers", "usage"],
                           "description": "Structured results have model, answers and usage. Native results also include wall_ms.",
                           "properties": {"answers": mapping(ref("Answer"), minProperties=1), **common}},
        "ChoiceResult": obj(choice=text, choice_index=count, probabilities=array(probability), **common),
        "Error": obj(detail=text),
        "CapacityError": obj(detail=array(obj(loc=array(text), msg=text, type=text))),
    }


def response(description, schema):
    return {"description": description, "content": {"application/json": {"schema": schema}}}


def request_examples(route):
    png = ("iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
           "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg==")
    return {name: {"value": value} for name, value in {
        "routing": route,
        "noul": {"state": "The parcel was not loaded.", "questions": {
            "loaded": {"type": "noul", "instructions": "Was the parcel loaded?"}}},
        "choice": {"model": MODEL, "state": "The label is torn.", "questions": {
            "action": {"type": "choice", "criteria": {"scan": "Scan the label", "replace": "Replace the label"}}}},
        "score": {"state": {"checks": ["Scan passed", "Destination confirmed"]}, "questions": {
            "review": {"type": "score", "criteria": ["Pending", {"status": "Confirmed"}]}}},
        "box": {"state": "Find the red region in parcel-photo.", "questions": {"target": {"type": "box"}},
                "assets": {"parcel-photo": {"format": "png", "data_base64": png}}},
    }.items()}


def build_spec(example, endpoints):
    route = example["questions"]["route"]
    single = {"state": example["state"], "question": route["instructions"],
              "options": list(route["criteria"].values())}
    paths = {
        "/health": {"get": {"responses": {
            "200": response("Ready", obj(status={"const": "ok"})),
            "503": response("Unavailable", obj(status={"const": "unavailable"})),
        }}},
        "/v1/models": {"get": {"responses": {
            "200": response("Loaded model", obj(models=array(obj(name={"const": MODEL})))),
        }}},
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
        sample = {"example": single} if legacy else {"examples": request_examples(example)}
        paths[path] = {"post": {
            "requestBody": {"required": True, "content": {
                "application/json": {"schema": schema, **sample},
                "multipart/form-data": {"schema": upload},
            }},
            "responses": {"200": response("Decision results", result), **errors},
        }}
        if not legacy:
            paths[path]["post"]["parameters"] = [{
                "name": IMAGE_HEADER, "in": "header",
                "description": "Required for structured requests with assets or box questions.",
                "schema": {"type": "string", "const": "true"},
            }]
    return {"openapi": "3.1.0", "info": {"title": MODEL, "version": "v1"},
            "paths": paths, "components": {"schemas": schemas()}}
