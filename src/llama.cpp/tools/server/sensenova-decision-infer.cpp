#include "common.h"
#include "gguf.h"
#include "llama-ext.h"
#include "log.h"
#include "mtmd-helper.h"
#include "server-decision.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static constexpr const char * memory_hint =
    "Shorten the input or reduce media size. To limit future requests, lower "
    "SENSENOVA_DECISION_MAX_CTX and restart the process.";

struct inference_memory_error : std::runtime_error {
    explicit inference_memory_error(const std::string & reason)
        : std::runtime_error(reason + ". " + memory_hint) {}
};

static int default_n_threads() {
    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int count = hw > 0 ? hw : 8;
    return static_cast<int>(std::max<unsigned int>(1, std::min<unsigned int>(16, count)));
}

static size_t parse_env_positive_size(const char * name) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return 0;
    }
    const std::string s(raw);
    for (unsigned char c : s) {
        if (!std::isdigit(c)) {
            throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
        }
    }
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v == 0 || v > SIZE_MAX) {
        throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
    }
    return static_cast<size_t>(v);
}

static int read_vision_stride_from_gguf(const char * path) {
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(gguf_init_from_file(path, gp), gguf_free);
    if (!ctx) {
        return 0;
    }
    auto get_pos = [&](const char * key) -> int {
        const int64_t idx = gguf_find_key(ctx.get(), key);
        if (idx < 0) { return 0; }
        switch (gguf_get_kv_type(ctx.get(), idx)) {
            case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(ctx.get(), idx));
            case GGUF_TYPE_INT32:  return static_cast<int>(gguf_get_val_i32(ctx.get(), idx));
            case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(ctx.get(), idx));
            case GGUF_TYPE_INT64:  return static_cast<int>(gguf_get_val_i64(ctx.get(), idx));
            default:               return 0;
        }
    };
    const int patch_size = get_pos("clip.vision.patch_size");
    const int merge_size = get_pos("clip.vision.spatial_merge_size");
    if (patch_size > 0 && merge_size > 0) {
        return patch_size * merge_size;
    }
    if (patch_size > 0) {
        const int64_t pidx = gguf_find_key(ctx.get(), "clip.projector_type");
        const char * ptype = (pidx >= 0 && gguf_get_kv_type(ctx.get(), pidx) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(ctx.get(), pidx) : "";
        const int default_merge = std::string(ptype).find("qwen") != std::string::npos ? 2 : 1;
        return patch_size * default_merge;
    }
    return 0;
}

static mtmd::batch_ptr encode_media(mtmd_context * vision, const server_tokens & tokens, size_t first, size_t max_chunks) {
    mtmd::batch_ptr batch(mtmd_batch_init(vision));
    mtmd_batch_add_chunk(batch.get(), tokens.find_chunk(first).get());
    size_t count = 1;
    for (auto next = tokens.find_next_media_chunk(first); next.first && count < max_chunks; next = tokens.find_next_media_chunk(next.second)) {
        if (mtmd_batch_add_chunk(batch.get(), next.first->get()) != 0) {
            break;
        }
        ++count;
    }
    if (mtmd_batch_encode(batch.get()) != 0) {
        throw std::runtime_error("mtmd_batch_encode failed");
    }
    return batch;
}

static void append_task(common_batch & batch, mtmd_context * vision, const server_task & task,
                        llama_seq_id seq_id, size_t width, size_t max_media_chunks,
                        std::vector<mtmd::batch_ptr> & media) {
    const size_t first_media = media.size();
    llama_pos position = 0;

    for (size_t i = 0; i < task.tokens.size();) {
        if (task.tokens[i] != LLAMA_TOKEN_NULL) {
            const int row = batch.add(task.tokens[i], position++, seq_id, true);
            const int span = task.decision.span.empty() ? 0 : task.decision.span[i];
            if (span) {
                batch.tokens[row].span = span;
                batch.tokens[row].span_type = task.decision.span_types[span - 1];
            }
            ++i;
            continue;
        }

        const auto * chunk = task.tokens.find_chunk(i).get();
        float * features = media.size() == first_media ? nullptr : mtmd_batch_get_output_embd(media.back().get(), chunk);
        if (!features) {
            media.push_back(encode_media(vision, task.tokens, i, max_media_chunks));
            features = mtmd_batch_get_output_embd(media.back().get(), chunk);
        }
        const auto * image = mtmd_input_chunk_get_tokens_image(chunk);
        const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
        for (size_t j = 0; j < count; ++j) {
            const auto p = mtmd_image_tokens_get_decoder_pos(image, position, j);
            const llama_pos axes[] = {llama_pos(p.t), llama_pos(p.y), llama_pos(p.x), llama_pos(p.z)};
            batch.add_embd({features + j * width, 1, width}, axes, seq_id, true);
        }
        position += mtmd_input_chunk_get_n_pos(chunk);
        i += count;
    }

}

static void run_batch(llama_context * ctx, common_batch & batch) {
    const int32_t status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (status == -2 || status == 1) {
        throw std::runtime_error(string_format(
            "llama_process failed (status %d). If memory is low, try the following. %s", status, memory_hint));
    }
    if (status != 0) {
        throw std::runtime_error("llama_process failed");
    }
}

static std::vector<float> forward(llama_context * ctx, mtmd_context * vision, const server_task & task, size_t max_media_chunks) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch(ctx);
    std::vector<mtmd::batch_ptr> media;
    append_task(batch, vision, task, 0, llama_model_n_embd_inp(llama_get_model(ctx)), max_media_chunks, media);
    run_batch(ctx, batch);
    if (task.decision.pooled_classes) {
        const float * logits = llama_get_embeddings_seq(ctx, 0);
        return std::vector<float>(logits, logits + task.decision.pooled_classes);
    }
    const size_t coordinates = task.decision.span_types.size();
    std::vector<float> result(coordinates + 1);
    for (size_t i = 0; i < coordinates; ++i) {
        const float * readout = llama_get_embeddings_pool_span(ctx, i + 1);
        result[i] = readout[0];
        result.back() = readout[1];
    }
    return result;
}

static raw_buffer read_local_video_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() <= 0) { throw std::invalid_argument("could not read local video file: " + path); }
    raw_buffer bytes(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), bytes.size())) { throw std::runtime_error("incomplete video file"); }
    return bytes;
}

static json cached_video_origin(const json & source) {
    namespace fs = std::filesystem;
    const auto & frames = source.at("frames");
    if (frames.empty() || !frames.front().is_string() ||
        string_starts_with(frames.front().get<std::string>(), "data:")) { return nullptr; }
    const auto dir = fs::weakly_canonical(frames.front().get<std::string>()).parent_path();
    for (const auto & frame : frames) {
        if (fs::weakly_canonical(frame.get<std::string>()).parent_path() != dir) {
            throw std::invalid_argument("cached frames must share one provenance directory");
        }
    }
    for (auto sidecar : {"receipt.json", "view-provenance.json"}) {
        std::ifstream input(dir / sidecar);
        if (!input) { continue; }
        json receipt = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
        const auto view = receipt.value("source_view", json::object());
        const auto name = receipt.value("source_video", view.value("path", std::string{}));
        if (name.empty()) { continue; }
        fs::path original(name);
        if (original.is_relative()) {
            fs::path resolved;
            if (const char * roots = std::getenv("SENSENOVA_DECISION_VIDEO_ROOTS")) {
                std::istringstream list(roots);
                for (std::string root; std::getline(list, root, ':');) {
                    if (!root.empty() && fs::is_regular_file(fs::path(root) / original)) {
                        resolved = fs::path(root) / original;
                        break;
                    }
                }
            }
            original = resolved.empty() ? dir / original : resolved;
        }
        if (!fs::is_regular_file(original)) { continue; }
        const auto cached = receipt.value("video", json::object());
        if (!cached.empty() && (cached.at("frames") != frames || cached.at("timestamps") != source.at("timestamps"))) {
            throw std::invalid_argument("original-video receipt does not describe these cached frames");
        }
        const double duration = receipt.value("input_duration_sec", receipt.value("duration",
                                view.value("input_duration_sec", cached.value("duration", -1.0))));
        if (duration <= 0 || std::abs(duration - source.at("duration").get<double>()) > .1) {
            throw std::invalid_argument("original-video receipt has a different duration");
        }
        receipt["source_video"] = original.string();
        return receipt;
    }
    return nullptr;
}

// The native decoder tolerates partial images and ignores PNG chunk checksums.
// Reject broken uploads and animation before passing structured stills to that decoder.
static bool complete_still_image(const raw_buffer & bytes) {
    if (bytes.size() < 8) {
        return false;
    }
    if (std::memcmp(bytes.data(), "\xff\xd8\xff", 3) == 0) {
        const uint8_t end[] = {0xff, 0xd9};
        return std::search(bytes.begin() + 3, bytes.end(), end, end + 2) != bytes.end();
    }
    if (std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) != 0) {
        return false;
    }
    const auto be32 = [](const uint8_t * p) {
        return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
    };
    for (size_t off = 8; off + 12 <= bytes.size();) {
        const auto * chunk = bytes.data() + off;
        const size_t size = be32(chunk);
        if (size > bytes.size() - off - 12 || std::memcmp(chunk + 4, "acTL", 4) == 0) {
            return false;
        }
        uint32_t crc = 0xffffffffu;
        for (size_t i = 4; i < 8 + size; ++i) {
            crc ^= chunk[i];
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
            }
        }
        if (~crc != be32(chunk + 8 + size)) {
            return false;
        }
        if (std::memcmp(chunk + 4, "IEND", 4) == 0) {
            return size == 0;
        }
        off += size + 12;
    }
    return false;
}

// Translate structured content before parsing the questions, so generated defaults (for
// example the missing side of a Noul) are never matched as user references.
struct structured_input {
    static constexpr size_t mib = 1024 * 1024;
    struct image {
        std::string id;
        raw_buffer bytes;
        bool used = false;
    };
    std::vector<image> images;
    std::map<std::string, std::vector<size_t>> slots;
    size_t expanded = 0;
    const size_t context_limit;

    explicit structured_input(size_t limit) : context_limit(limit) {}

    void load(const json & assets) {
        if (!assets.is_object() || assets.empty()) {
            throw std::invalid_argument("assets must be a non-empty object");
        }
        size_t key_bytes = 0, total = 0;
        for (const auto & [id, asset] : assets.items()) {
            key_bytes += id.size();
            if (id.find_first_not_of(" \t\r\n\f\v") == std::string::npos || id.size() > 1024 || key_bytes > 65536) {
                throw std::invalid_argument("invalid or oversized image asset ID");
            }
            const auto fmt = asset.value("format", "");
            if (!asset.is_object() || asset.value("type", "image") != "image" || asset.contains("part") ||
                (fmt != "png" && fmt != "jpeg" && fmt != "jpg")) {
                throw std::invalid_argument("JSON assets require a PNG or JPEG image with data_base64");
            }
            const auto data = asset.value("data_base64", "");
            if (data.empty() || data.size() % 4 || data.size() > 4 * ((16 * mib + 2) / 3)) {
                throw std::invalid_argument("invalid or oversized image data_base64");
            }
            const size_t padding = string_ends_with(data, "==") ? 2 : (data.back() == '=' ? 1 : 0);
            if (data.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") < data.size() - padding) {
                throw std::invalid_argument("invalid image data_base64");
            }
            std::vector<raw_buffer> decoded;
            handle_media(decoded, "data:image/" + fmt + ";base64," + data, "");
            auto & img = decoded.back();
            total += img.size();
            mtmd_helper_media_meta meta;
            if (img.size() > 16 * mib || total > 32 * mib || !complete_still_image(img) ||
                mtmd_helper_get_media_meta(img.data(), img.size(), mtmd_helper_init_opt_default(), &meta) ||
                meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || meta.width > 1568 || meta.height > 1568) {
                throw std::invalid_argument("expected a valid PNG or JPEG within the image limits");
            }
            images.push_back({id, std::move(img)});
        }
    }

    // Walk only values, in the same order as the prompt. Match the longest ID
    // at the leftmost position. Each occurrence consumes a separate image slot.
    void expand(json & value, std::vector<size_t> & order, int depth = 0) {
        if (depth > 64) {
            throw std::invalid_argument("structured content exceeds 64 nesting levels");
        }
        if (value.is_object() || value.is_array()) {
            for (auto & child : value) {
                expand(child, order, depth + 1);
            }
            return;
        }
        if (!value.is_string()) {
            return;
        }
        const auto text = value.get<std::string>();
        std::string out;
        for (size_t start = 0; start < text.size();) {
            size_t pos = std::string::npos, match = 0, length = 0;
            for (size_t i = 0; i < images.size(); ++i) {
                const auto & id = images[i].id;
                const size_t next = text.find(id, start);
                if (next < pos || (next == pos && id.size() > length)) {
                    pos = next;
                    match = i;
                    length = id.size();
                }
            }
            auto literal = text.substr(start, pos - start);
            string_replace_all(literal, "<image>", "＜image＞");
            string_replace_all(literal, get_media_marker(), " ");
            out += literal;
            if (pos == std::string::npos) {
                break;
            }
            expanded += images[match].bytes.size();
            if (order.size() >= context_limit) {
                throw std::invalid_argument("image references exceed the context limit");
            }
            if (expanded > 32 * mib) {
                throw std::invalid_argument("expanded images exceed 32 MiB");
            }
            images[match].used = true;
            order.push_back(match);
            out += get_media_marker();
            start = pos + length;
        }
        value = std::move(out);
    }

    json prepare(const json & request) {
        if (request.contains("assets")) {
            load(request.at("assets"));
        }
        json body = {{"state", request.at("state")}, {"questions", request.at("questions")}};
        std::vector<size_t> shared;
        expand(body["state"], shared);
        for (auto && [id, q] : body["questions"].items()) {
            auto & order = slots[id];
            order = shared;
            if (q.contains("instructions")) {
                expand(q["instructions"], order);
            }
            if (q.contains("criteria")) {
                expand(q["criteria"], order);
            }
            if (q.value("type", "") == "box") {
                if (order.size() != 1) {
                    throw std::invalid_argument("box requires exactly one image reference in state or instructions");
                }
                if (!q.contains("instructions") || q["instructions"].is_null() ||
                    (q["instructions"].is_string() && q["instructions"].get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos)) {
                    q["instructions"] = "Locate the target object.";
                }
            }
        }
        if (std::any_of(images.begin(), images.end(), [](const image & img) { return !img.used; })) {
            throw std::invalid_argument("unreferenced image asset");
        }
        return body;
    }
};

// Keep the weights resident. Per-request contexts, media and answers stay local to infer().
struct decision_model {
    common_params params;
    common_init_result_ptr model;
    mtmd::context_ptr vision;
    server_decision_context decision;
    size_t n_ctx_train;
    size_t max_ctx;

    decision_model(const char * model_path, const char * vision_path);
    json infer(const json & request, const decision_video_files & local = {});
    json infer_batch(const json & requests);
};

decision_model::decision_model(const char * model_path, const char * vision_path) try {
    const int n_threads = default_n_threads();
    params.model.path = model_path;
    params.n_gpu_layers = 99;
    params.embedding = true;
    params.warmup = false;
    params.fit_params = false;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = n_threads;

    model = common_init_from_params(params, true);
    if (!model || !model->model()) {
        throw std::runtime_error("could not load language model. Check the GGUF file and available RAM or VRAM for the weights.");
    }

    const int32_t raw_ctx_train = llama_model_n_ctx_train(model->model());
    n_ctx_train = raw_ctx_train > 0 ? static_cast<size_t>(raw_ctx_train) : 262144;
    const size_t env_max_ctx = parse_env_positive_size("SENSENOVA_DECISION_MAX_CTX");
    max_ctx = env_max_ctx ? std::min(n_ctx_train, env_max_ctx) : n_ctx_train;

    auto options = mtmd_context_params_default();
    options.media_marker = get_media_marker();
    options.warmup = false;
    options.print_timings = false;
    options.n_threads = n_threads;
    vision.reset(mtmd_init_from_file(vision_path, model->model(), options));
    if (!vision) {
        throw std::runtime_error("could not load vision model. Check the GGUF file and available RAM or VRAM for the weights.");
    }

    decision.init(model->model(), max_ctx);
    if (std::string(vision_path) != std::string(model_path)) {
        const int mmproj_stride = read_vision_stride_from_gguf(vision_path);
        if (mmproj_stride > 0) {
            decision.set_vision_stride(mmproj_stride);
        }
    }
} catch (const std::bad_alloc &) {
    throw std::runtime_error("out of memory loading model weights. Free RAM or VRAM and retry.");
}

json decision_model::infer(const json & request, const decision_video_files & local) try {
    constexpr const char * model_name = "SenseNova-Decision";
    if (request.contains("model") && request.at("model") != model_name) {
        throw std::invalid_argument("model must be SenseNova-Decision when provided");
    }
    bool structured = true;
    for (const char * key : {"images", "image", "videos", "audio", "files"}) {
        if (request.contains(key)) {
            structured = false;
            break;
        }
    }
    if (structured && request.contains("questions") && request.at("questions").is_object()) {
        for (const auto & q : request.at("questions")) {
            if (q.contains("type") && (q.at("type") == "bbox" || q.at("type") == "temporal_grounding")) {
                structured = false;
                break;
            }
        }
    }
    if (!structured && request.contains("assets")) {
        throw std::invalid_argument("assets cannot be combined with native media or localization questions");
    }
    structured_input input(max_ctx);
    json normalized;
    if (structured) {
        normalized = input.prepare(request);
    }
    const bool video = request.contains("videos") && !request["videos"].empty();
    const auto input_options = mtmd_helper_init_opt_default();
    auto questions = decision.parse_questions(structured ? normalized : request, false, structured);
    decision.attach_video(request, vision.get(), input_options, questions, local);

    llama_context_ptr infer_context;
    size_t ctx_capacity = 0;
    std::vector<raw_buffer> files;
    const auto state = structured ? normalized.at("state") : decision.prepare_state(decision.parse_state(request, files));
    json answers = json::object();
    size_t input_tokens = 0;
    for (const auto & question : questions) {
        if (structured) {
            files.clear();
            for (size_t i : input.slots.at(question.id)) {
                files.push_back(input.images[i].bytes);
            }
        }
        server_task task(SERVER_TASK_TYPE_DECISION);
        decision.fill_task(state, questions, question, 0, files, vision.get(), input_options, task);
        if (task.tokens.empty()) {
            throw std::runtime_error("tokenized request is empty");
        }
        if (task.tokens.size() > n_ctx_train) {
            throw std::invalid_argument(string_format(
                "request requires %zu tokens, exceeding the model limit of %zu. Shorten the input.",
                task.tokens.size(), n_ctx_train));
        }
        if (task.tokens.size() > max_ctx) {
            throw std::invalid_argument(string_format(
                "request requires %zu tokens, exceeding max context capacity %zu. Shorten the input "
                "or set SENSENOVA_DECISION_MAX_CTX to at least %zu (model limit %zu) and restart the process.",
                task.tokens.size(), max_ctx, task.tokens.size(), n_ctx_train));
        }
        if (!infer_context || task.tokens.size() > ctx_capacity) {
            const size_t padded = ((task.tokens.size() + 64 + 255) / 256) * 256;
            ctx_capacity = std::min(max_ctx, std::max<size_t>(256, padded));
            if (ctx_capacity < task.tokens.size()) {
                ctx_capacity = task.tokens.size();
            }
            auto context_params = common_context_params_to_llama(params);
            context_params.n_ctx = context_params.n_batch = context_params.n_ubatch = ctx_capacity;
            context_params.n_outputs_max = ctx_capacity;
            context_params.n_outputs_max_per_seq = 1;
            context_params.embeddings = true;
            infer_context.reset();
            infer_context.reset(llama_init_from_model(model->model(), context_params));
            if (!infer_context) {
                throw inference_memory_error(string_format(
                    "could not allocate inference context (%zu tokens)", ctx_capacity));
            }
        }
        const auto scores = forward(infer_context.get(), vision.get(), task,
                                    video ? std::max<size_t>(1, decision.video_config().chunk_frames / 2) : SIZE_MAX);
        answers[question.id] = decision.format_answer(question, {scores}, !files.empty());
        if (structured && question.type == SERVER_DECISION_QUESTION_SCORE) {
            const auto & criteria = request.at("questions").at(question.id).at("criteria");
            for (size_t i = 0; i < criteria.size(); ++i) {
                answers[question.id]["legend"][std::to_string(i)] = criteria.at(i);
            }
        }
        input_tokens += task.tokens.size();
    }
    return {{"model", model_name},
            {"answers", answers}, {"usage", {{"input_tokens", input_tokens}, {"output_tokens", 0}}}};
} catch (const std::bad_alloc &) {
    throw inference_memory_error("out of memory during inference");
}

static json request_error(const std::exception & error) {
    const bool invalid = dynamic_cast<const std::invalid_argument *>(&error) != nullptr ||
                         dynamic_cast<const common_json_error *>(&error) != nullptr;
    json result = {{"error", error.what()}, {"status", invalid ? 400 : 500}};
    if (dynamic_cast<const inference_memory_error *>(&error)) {
        result["code"] = "out_of_memory";
    }
    return result;
}

json decision_model::infer_batch(const json & requests) {
    constexpr size_t max_requests = 8;
    constexpr size_t max_batched_tokens = 4096;
    if (requests.empty() || requests.size() > max_requests) {
        throw std::invalid_argument("a worker batch must contain between 1 and 8 requests");
    }

    struct pending_request {
        size_t index;
        server_decision_question question;
        std::unique_ptr<server_task> task;
        bool has_media;
    };
    std::map<size_t, std::vector<pending_request>> groups;
    std::vector<json> results(requests.size());
    const auto run_one = [&](size_t index) {
        try {
            results[index] = infer(requests[index]);
        } catch (const std::exception & error) {
            results[index] = request_error(error);
        }
    };
    const auto input_options = mtmd_helper_init_opt_default();

    for (size_t index = 0; index < requests.size(); ++index) {
        const auto & request = requests[index];
        // Use the existing request path for structured, multimodal-video, and multi-question requests.
        if (!request.is_object() || !request.contains("state") || !request.contains("images") ||
                !request.contains("questions") || !request["questions"].is_object() ||
                request["questions"].size() != 1 || request.size() != 3 + size_t(request.contains("model")) ||
                (request.contains("model") && request["model"] != "SenseNova-Decision")) {
            run_one(index);
            continue;
        }

        try {
            auto questions = decision.parse_questions(request, false, false);
            if (questions.size() != 1 || questions.front().type != SERVER_DECISION_QUESTION_NOUL) {
                run_one(index);
                continue;
            }
            std::vector<raw_buffer> files;
            auto state = decision.prepare_state(decision.parse_state(request, files));
            auto task = std::make_unique<server_task>(SERVER_TASK_TYPE_DECISION);
            decision.fill_task(state, questions, questions.front(), 0, files, vision.get(), input_options, *task);
            const size_t length = task->tokens.size();
            if (length == 0 || length > std::min(max_ctx, n_ctx_train) ||
                    length > max_batched_tokens / 2 || !task->decision.pooled_classes ||
                    !task->decision.span.empty()) {
                run_one(index);
                continue;
            }
            groups[length].push_back({index, std::move(questions.front()), std::move(task), !files.empty()});
        } catch (const std::exception & error) {
            results[index] = request_error(error);
        }
    }

    // Non-causal attention and recurrent layers each need every token of their sequence in one ubatch.
    for (auto & [length, group] : groups) {
        const size_t capacity = ((length + 255) / 256) * 256;
        const size_t per_batch = max_batched_tokens / capacity;
        for (size_t begin = 0; begin < group.size(); begin += per_batch) {
            const size_t count = std::min(per_batch, group.size() - begin);
            if (count == 1) {
                run_one(group[begin].index);
                continue;
            }
            try {
                auto cp = common_context_params_to_llama(params);
                cp.n_seq_max = count;
                cp.n_ctx = cp.n_batch = cp.n_ubatch = cp.n_outputs_max = capacity * count;
                cp.n_outputs_max_per_seq = 1;
                cp.embeddings = true;
                cp.kv_unified = false;
                llama_context_ptr ctx(llama_init_from_model(model->model(), cp));
                if (!ctx) {
                    throw inference_memory_error("could not allocate the batch inference context");
                }
                common_batch batch(ctx.get());
                std::vector<mtmd::batch_ptr> media;
                const size_t width = llama_model_n_embd_inp(model->model());
                for (size_t seq = 0; seq < count; ++seq) {
                    append_task(batch, vision.get(), *group[begin + seq].task, seq, width, SIZE_MAX, media);
                }
                run_batch(ctx.get(), batch);
                for (size_t seq = 0; seq < count; ++seq) {
                    const auto & item = group[begin + seq];
                    const float * logits = llama_get_embeddings_seq(ctx.get(), seq);
                    if (!logits) {
                        throw std::runtime_error("missing batch classification output");
                    }
                    std::vector<float> scores(logits, logits + item.task->decision.pooled_classes);
                    results[item.index] = {
                        {"model", "SenseNova-Decision"},
                        {"answers", {{item.question.id, decision.format_answer(item.question, {scores}, item.has_media)}}},
                        {"usage", {{"input_tokens", length}, {"output_tokens", 0}}},
                    };
                }
            } catch (const std::exception &) {
                // Preserve per-request errors and allow smaller individual contexts under memory pressure.
                for (size_t seq = 0; seq < count; ++seq) {
                    run_one(group[begin + seq].index);
                }
            }
        }
    }
    return results;
}

// Each input line yields one JSON response. Batches return an array in input order.
static void serve_worker(decision_model & engine) {
    std::cout << R"({"ready":true})" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto input = json::parse(line);
            std::cout << (input.is_array() ? engine.infer_batch(input) : engine.infer(input)).dump() << std::endl;
        } catch (const std::exception & error) {
            std::cout << request_error(error).dump() << std::endl;
        }
    }
}

static void print_usage(std::ostream & os) {
    os << "Usage: sensenova-decision-infer MODEL.gguf [MMPROJ.gguf] < request.json\n"
       << "       sensenova-decision-infer MODEL.gguf --worker\n"
       << "       sensenova-decision-infer --help\n\n"
       << "Input: Structured JSON (optional model: SenseNova-Decision) with inline PNG/JPEG assets, or native media JSON.\n\n"
       << "Multiple images share the context budget for each question.\n"
       << "The worker also accepts arrays of up to eight requests and returns one response per item.\n\n"
       << "Environment variables:\n"
       << "  SENSENOVA_DECISION_MAX_CTX      Optional per-question token cap (defaults to the model context)\n"
       << "  SENSENOVA_DECISION_VIDEO_ROOTS  Colon-separated roots for relative cached-frame source videos\n";
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage(std::cout);
            return 0;
        }
    }
    if (argc != 2 && argc != 3) {
        print_usage(std::cerr);
        return 2;
    }
    const bool worker = argc == 3 && std::string(argv[2]) == "--worker";
    const char * vision_path = argc == 3 && !worker ? argv[2] : argv[1];
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    llama_log_set(common_log_default_callback, nullptr);
    mtmd_helper_log_set(common_log_default_callback, nullptr);
    llama_backend_init();
    int exit_code = 0;
    try {
        if (worker) {
            decision_model engine(argv[1], vision_path);
            serve_worker(engine);
        } else {
            const std::string input(std::istreambuf_iterator<char>(std::cin), {});
            const auto request = json::parse(input);
            decision_model engine(argv[1], vision_path);
            std::cout << engine.infer(request, {read_local_video_file, cached_video_origin}).dump() << '\n';
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        exit_code = 1;
    }
    llama_backend_free();
    return exit_code;
}
