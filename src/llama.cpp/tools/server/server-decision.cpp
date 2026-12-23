#include "server-decision.h"
#include "mtmd-helper-timeline.h"
#include "hash/hash.h"

#include "../../src/llama-ext.h" // staging API: llama_pool_span_type

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

static const char * decision_question_type_name(server_decision_question_type type) {
    switch (type) {
        case SERVER_DECISION_QUESTION_BBOX: return "bbox";
        case SERVER_DECISION_QUESTION_TEMPORAL: return "temporal_grounding";
        case SERVER_DECISION_QUESTION_CHOICE: return "choice";
        case SERVER_DECISION_QUESTION_SCORE:  return "score";
        case SERVER_DECISION_QUESTION_NOUL:   return "noul";
    }
    return "";
}

// the recursive functions of this file walk request JSON, a deeper value would overflow the stack
static const int RECURSIVE_LIMIT = 128;

static std::string decision_meta_str(const llama_model * model, const std::string & key) {
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), nullptr, 0);
    if (n <= 0) {
        return "";
    }
    std::vector<char> buf(static_cast<size_t>(n) + 1);
    const int32_t m = llama_model_meta_val_str(model, key.c_str(), buf.data(), buf.size());
    return m < 0 ? "" : std::string(buf.data(), static_cast<size_t>(std::min(m, n)));
}

decision_video_config decision_video_config::from_model(const llama_model * model, const std::string & key) {
    decision_video_config cfg;
    auto meta_positive_int = [&](const char * k) -> int {
        const std::string val = decision_meta_str(model, k);
        if (val.empty()) { return 0; }
        char * end = nullptr;
        const long parsed = std::strtol(val.c_str(), &end, 10);
        if (end == val.c_str() || *end != '\0' || parsed <= 0 || parsed > INT32_MAX) {
            throw std::runtime_error(std::string("invalid ") + k + ": " + val);
        }
        return static_cast<int>(parsed);
    };
    const int patch_size = meta_positive_int("clip.vision.patch_size");
    const int merge_size = meta_positive_int("clip.vision.spatial_merge_size");
    if (patch_size > 0 && merge_size > 0) {
        cfg.vision_stride = patch_size * merge_size;
    } else if (patch_size > 0) {
        const std::string proj_type = decision_meta_str(model, "clip.projector_type");
        const int default_merge = proj_type.find("qwen") != std::string::npos ? 2 : 1;
        cfg.vision_stride = patch_size * default_merge;
    }

    const std::string raw = decision_meta_str(model, key);
    if (raw.empty()) { return cfg; }
    const auto v = json::parse(raw);
    const auto policy = v.value("video_frame_policy", std::string("fixed"));
    cfg.duration_tiers = policy == "duration_tiers";
    if (!cfg.duration_tiers && policy != "fixed") { throw std::runtime_error("unknown SenseNova-Decision-4B video frame policy"); }
    auto positive = [&](const char * name, int64_t fallback) {
        const int64_t value = v.value(name, fallback);
        if (value < 1 || value > INT32_MAX) { throw std::runtime_error(std::string("invalid ") + name); }
        return value;
    };
    cfg.max_frames = positive("video_max_frames", cfg.max_frames);
    cfg.base_frames = positive("video_base_frames", cfg.max_frames);
    cfg.chunk_frames = positive("video_processor_chunk_frames", cfg.chunk_frames);
    cfg.max_pixels = positive("video_frame_max_pixels", cfg.max_pixels);
    cfg.timeout_seconds = positive("video_decode_timeout_seconds", cfg.timeout_seconds);
    cfg.visual_tokens = positive("video_max_tokens", cfg.visual_tokens);
    const int32_t raw_ctx_train = llama_model_n_ctx_train(model);
    const size_t raw_input_tokens = positive("video_max_input_tokens", cfg.input_tokens);
    cfg.input_tokens = raw_ctx_train > 0 ? std::min<size_t>(raw_input_tokens, static_cast<size_t>(raw_ctx_train)) : raw_input_tokens;
    cfg.base_seconds = v.value("video_base_duration_seconds", cfg.base_seconds);
    cfg.max_seconds = v.value("video_max_duration_seconds", cfg.max_seconds);
    cfg.expand_cached = v.value("video_expand_cached_frames", false);
    cfg.cached_fallback = v.value("video_cached_frames_fallback", !cfg.duration_tiers);
    if (cfg.base_seconds <= 0 || cfg.max_seconds <= 0 || cfg.base_frames > cfg.max_frames || cfg.chunk_frames % 2) {
        throw std::runtime_error("invalid SenseNova-Decision-4B video sampling configuration");
    }
    return cfg;
}

size_t decision_video_config::target_frames(double duration) const {
    if (!std::isfinite(duration) || duration <= 0 || duration > max_seconds) {
        throw std::invalid_argument("video duration exceeds the model budget");
    }
    if (!duration_tiers) { return max_frames; }
    size_t frames = base_frames;
    for (double boundary = base_seconds; duration > boundary && frames < max_frames; boundary *= 2) {
        frames = std::min(max_frames, frames * 2);
    }
    return frames;
}

//
// model-specific setup
//

void server_decision_context::init(const llama_model * model, size_t context_limit) {
    *this = server_decision_context(); // the model can be reloaded

    const common_decision_type model_type = common_get_decision_type(model);
    if (model_type == COMMON_DECISION_TYPE_NONE) {
        return;
    }

    const std::string prefix    = decision_meta_str(model, "general.architecture") + ".decision.";
    const std::string type_name = decision_meta_str(model, prefix + "type");

    has_bbox = decision_meta_str(model, prefix + "bbox") == "true";
    has_temporal = decision_meta_str(model, prefix + "temporal") == "true";
    vocab = llama_model_get_vocab(model);

    const char * tmpl_src = llama_model_chat_template(model, "systemone");
    if (tmpl_src == nullptr) {
        throw std::runtime_error("decision model has no \"systemone\" template");
    }
    tmpl = std::make_shared<const common_chat_template>(tmpl_src, "", "");

    const std::string prefix_temp = prefix + "temperature.";
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_temp)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
            continue;
        }
        const float temp = std::strtof(val, nullptr);
        if (temp <= 0.0f) {
            throw std::runtime_error(string_format("invalid decision temperature: %s = %s", key, val));
        }
        temperatures[key + prefix_temp.size()] = temp;
    }

    // "<n_levels>.<level>" -> offset
    const std::string prefix_bias = prefix + "score_bias.";
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_bias)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
            continue;
        }
        const auto parts = string_split<std::string>(key + prefix_bias.size(), '.');
        const size_t n     = parts.size() == 2 ? std::strtoul(parts[0].c_str(), nullptr, 10) : 0;
        const size_t level = parts.size() == 2 ? std::strtoul(parts[1].c_str(), nullptr, 10) : 0;
        if (n < 2 || n > 256 || level >= n) {
            throw std::runtime_error(string_format("invalid decision score bias: %s", key));
        }
        auto & bias = score_bias[n];
        bias.resize(n, 0.0f);
        bias[level] = std::strtof(val, nullptr);
    }

    if (model_type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
        video_policy = decision_video_config::from_model(model, prefix + "video_sampling");
        auto meta_positive_size = [&](const std::string & k, size_t fallback) -> size_t {
            const std::string val = decision_meta_str(model, k);
            if (val.empty()) {
                return fallback;
            }
            char * end = nullptr;
            const unsigned long long parsed = std::strtoull(val.c_str(), &end, 10);
            if (end == val.c_str() || *end != '\0' || parsed == 0 || parsed > SIZE_MAX) {
                throw std::runtime_error("invalid decision metadata " + k + ": " + val);
            }
            return static_cast<size_t>(parsed);
        };
        const int32_t raw_ctx_train = llama_model_n_ctx_train(model);
        const size_t n_ctx_train = raw_ctx_train > 0 ? static_cast<size_t>(raw_ctx_train) : 0;
        max_text_tokens_ = meta_positive_size(prefix + "max_text_tokens", n_ctx_train);
        if (n_ctx_train > 0 && max_text_tokens_ > n_ctx_train) {
            max_text_tokens_ = n_ctx_train;
        }
        context_limit_ = context_limit ? context_limit : n_ctx_train;

        const auto n = llama_model_n_cls_out(model);
        if (n < 2 || n > 256 || llama_model_n_embd_out(model) != (int32_t) n) {
            throw std::runtime_error(string_format(
                "SenseNova-Decision-4B needs 2..256 classifier labels and matching output scores (got %u labels, %d scores)",
                n, llama_model_n_embd_out(model)));
        }
        for (uint32_t i = 0; i < n; ++i) {
            const char * label = llama_model_cls_label(model, i);
            if (label == nullptr || label[0] == '\0') {
                throw std::runtime_error("missing SenseNova-Decision-4B classifier label");
            }
            label_texts.emplace_back(label);
        }
        n_options_max = n;
        noul_criteria_order = true;
    } else {
        throw std::runtime_error("unsupported decision model type: " + type_name);
    }
    type = model_type;

    SRV_INF("decision model type: %s\n", type_name.c_str());
}

//
// request parsing
//

static bool decision_text_value(const json & value) {
    return value.is_string() || value.is_object() || value.is_array();
}

std::vector<server_decision_question> server_decision_context::parse_questions(const json & body, bool support_audio_input, bool structured) const {
    (void) support_audio_input;
    if (!body.contains("state") || body.at("state").is_null() || (structured && !decision_text_value(body.at("state")))) {
        throw std::invalid_argument("\"state\" must be provided");
    }
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
        throw std::invalid_argument("\"questions\" must be a non-empty object");
    }

    std::vector<server_decision_question> questions;
    for (const auto & [id, q] : body.at("questions").items()) {
        auto err = [&id = id](const std::string & msg) {
            return std::invalid_argument("questions." + id + ": " + msg);
        };
        if (!q.is_object()) {
            throw err("must be an object");
        }
        json instructions = q.contains("instructions") ? q.at("instructions") : json(std::string());
        if (structured && instructions.is_null()) {
            instructions = "";
        }
        if (structured && !decision_text_value(instructions)) {
            throw err("instructions must be a string, object, array or null");
        }

        server_decision_question question;
        question.id           = id;
        question.structured          = structured;
        question.instructions = instructions;

        const std::string type_name = json_value(q, "type", std::string(""));
        const json        criteria  = q.contains("criteria") ? q.at("criteria") : json();

        if (structured && type_name == "box") {
            if (!has_bbox || q.contains("criteria")) {
                throw err("box requires a localization head and takes no criteria");
            }
            question.type = SERVER_DECISION_QUESTION_BBOX;
        } else if (!structured && type == COMMON_DECISION_TYPE_SENSENOVA_DECISION && (type_name == "bbox" || type_name == "temporal_grounding")) {
            bool box = type_name == "bbox";
            if (!(box ? has_bbox : has_temporal)) {
                throw err("the loaded GGUF has no " + type_name + " head");
            }
            if (!instructions.is_string() || instructions.get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos ||
                q.value(box ? "image" : "video", 0) != 0) {
                throw err("localization requires nonempty instructions and media index zero");
            }
            question.type = box ? SERVER_DECISION_QUESTION_BBOX : SERVER_DECISION_QUESTION_TEMPORAL;
        } else if (type_name == "choice") {
            question.type = SERVER_DECISION_QUESTION_CHOICE;
            if (!criteria.is_object() || criteria.empty()) {
                throw err("\"criteria\" must be a non-empty object");
            }
            for (const auto & [key, description] : criteria.items()) {
                question.options.push_back({key, description});
            }
            if (!structured && question.options.size() < 2) {
                throw err("\"criteria\" must have at least 2 options");
            }
        } else if (type_name == "score") {
            question.type = SERVER_DECISION_QUESTION_SCORE;
            if (!criteria.is_array() || criteria.size() < (structured ? 1u : 2u) || criteria.size() > 10) {
                throw err(structured ? "\"criteria\" must be an array of 1 to 10 levels" : "\"criteria\" must be an array of 2 to 10 levels");
            }
            for (size_t i = 0; i < criteria.size(); i++) {
                question.options.push_back({std::to_string(i), criteria.at(i)});
            }
        } else if (type_name == "noul") {
            question.type = SERVER_DECISION_QUESTION_NOUL;
            if (!criteria.is_null() && !criteria.is_object()) {
                throw err("\"criteria\" must be an object");
            }
            const bool default_noul = criteria.is_null() || criteria.empty();
            const bool one_sided = structured && criteria.size() == 1 && (criteria.contains("true") || criteria.contains("false"));
            if (!default_noul && !one_sided && (criteria.size() != 2 || !criteria.contains("false") || !criteria.contains("true"))) {
                throw err("noul criteria must contain false and true");
            }
            for (const char * key : {"false", "true"}) {
                json description;
                if (default_noul || !criteria.contains(key)) {
                    description = std::string(key) == "true" ? "Yes" : "No";
                } else {
                    description = criteria.at(key);
                }
                question.options.push_back({key, description});
            }
            if (default_noul || (noul_criteria_order && criteria.begin().key() == "true")) {
                std::swap(question.options[0], question.options[1]);
            }
        } else {
            if (structured) {
                throw err("\"type\" must be one of: choice, score, noul, box");
            }
            std::string message = "\"type\" must be one of: choice, score, noul";
            if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
                if (has_bbox) {
                    message += ", bbox";
                }
                if (has_temporal) {
                    message += ", temporal_grounding";
                }
                if (has_bbox && type_name == "box") {
                    message += ". Use \"bbox\" for image localization on the command line.";
                }
            }
            throw err(message);
        }

        if (structured) {
            for (const auto & opt : question.options) {
                if (!decision_text_value(opt.description) && !(opt.description.is_null() && type_name != "score")) {
                    throw err("invalid criterion description");
                }
            }
        }
        if (question.options.size() > n_options_max) {
            throw err(string_format("too many options (%zu), this model supports at most %zu", question.options.size(), n_options_max));
        }

        questions.push_back(std::move(question));
    }
    return questions;
}

//
// images
//

static const size_t DECISION_MAX_IMAGES = 8;

// any media, mtmd tells an audio clip or a video from an image by its content
static void decision_load_image(const json & url, std::vector<raw_buffer> & files, size_t max_images = DECISION_MAX_IMAGES) {
    if (!url.is_string() || !string_starts_with(url.get<std::string>(), "data:")) {
        throw std::invalid_argument("media must be data URLs (data:image/..., data:audio/... or data:video/...;base64,...)");
    }
    if (max_images && files.size() >= max_images) {
        throw std::invalid_argument(string_format("too many images, the maximum is %zu", max_images));
    }
    handle_media(files, url.get<std::string>(), "");
}

static std::string patch_time(double first, double last) {
    return string_format("<%.1f seconds>", (first + last) * 0.5);
}

decision_video_plan server_decision_video::plan(const llama_vocab * vocab, const std::string & prompt) const {
    const std::string marker = get_media_marker();
    const auto pos = prompt.find(marker);
    if (pos == std::string::npos || prompt.find(marker, pos + marker.size()) != std::string::npos) {
        throw std::invalid_argument("expected one full video in the question");
    }
    const size_t floor = std::min(config.base_frames, timestamps.size());
    const int stride = config.vision_stride > 0 ? config.vision_stride : 32;
    const size_t tokens_per_patch = size_t(width / stride) * (height / stride);
    size_t count = std::min(config.target_frames(duration), timestamps.size());
    for (;;) {
        auto indices = mtmd_helper::sample_timestamps(timestamps, duration, count);
        const size_t patches = (indices.size() + 1) / 2;
        const size_t visual = patches * tokens_per_patch;
        std::string text = prompt.substr(0, pos);
        for (size_t i = 0; i < indices.size(); i += 2) {
            text += patch_time(timestamps[indices[i]], timestamps[indices[std::min(i + 1, indices.size() - 1)]]);
            text += "<|vision_start|><|video_pad|><|vision_end|>";
        }
        text += prompt.substr(pos + marker.size());
        // Each additional video pad is one special token, independent of its neighbours.
        const size_t total = common_tokenize(vocab, text, true, true).size() + visual - patches;
        if (total <= config.input_tokens && visual <= config.visual_tokens) {
            return {std::move(indices), total};
        }
        if (!config.duration_tiers || count <= floor) {
            throw std::invalid_argument("video and complete question exceed the model token budget");
        }
        const double ratio = std::min(double(config.input_tokens) / total, double(config.visual_tokens) / visual);
        const size_t reduced = size_t(count * ratio * .99) / 2 * 2;
        count = std::max(floor, std::min(count > 2 ? count - 2 : size_t(0), reduced));
    }
}

static mtmd::bitmap read_video_frame(mtmd_context * ctx, const server_decision_video & video, size_t index) {
    const auto & source = video.frames.at(index);
    raw_buffer data;
    if (video.local.read && source.is_string() && !string_starts_with(source.get<std::string>(), "data:")) {
        data = video.local.read(source.get<std::string>());
    } else {
        std::vector<raw_buffer> files;
        decision_load_image(source, files);
        data = std::move(files.front());
    }
    auto buf = mtmd_helper_bitmap_init_from_buf(ctx, data.data(), data.size(), false, video.init_opt);
    mtmd::bitmap bm(buf.bitmap);
    mtmd_helper::video_ptr clip(buf.video_ctx);
    if (!bm.ptr || clip || mtmd_bitmap_is_audio(bm.ptr.get())) { throw std::invalid_argument("expected an RGB video frame"); }
    return bm;
}

server_tokens server_decision_video::tokenize(mtmd_context * ctx, const llama_vocab * vocab, const std::string & prompt) const {
    const auto selected = plan(vocab, prompt);
    const std::string marker = get_media_marker();
    const size_t pos = prompt.find(marker);
    server_tokens result(llama_tokens{}, true);
    std::vector<mtmd::bitmap> pending;
    size_t offset = 0;
    auto consume = [&](mtmd::bitmap frame) {
        pending.emplace_back(std::move(frame));
        const bool last = offset + pending.size() == selected.indices.size();
        if (pending.size() < config.chunk_frames && !last) { return; }
        std::string part = offset == 0 ? prompt.substr(0, pos) : "";
        std::vector<const mtmd_bitmap *> bitmaps;
        for (size_t i = 0; i < pending.size(); i += 2) {
            const size_t j = std::min(i + 1, pending.size() - 1);
            auto & a = pending[i]; auto & b = pending[j];
            part += patch_time(timestamps[selected.indices[offset + i]], timestamps[selected.indices[offset + j]]) + marker + marker;
            const std::string id = string_format("pair-%ux%u-", a.nx(), a.ny()) +
                hash_sha256_hex(a.data(), a.n_bytes()) + hash_sha256_hex(b.data(), b.n_bytes());
            a.set_id(id.c_str());
            for (auto * bitmap : {a.ptr.get(), b.ptr.get()}) {
                mtmd_bitmap_set_is_video(bitmap, true);
                mtmd_bitmap_set_mergeable(bitmap, true);
                bitmaps.push_back(bitmap);
            }
        }
        if (last) { part += prompt.substr(pos + marker.size()); }
        mtmd_input_text input{part.data(), part.size(), offset == 0, true};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize(ctx, chunks.ptr.get(), &input, bitmaps.data(), bitmaps.size())) {
            throw std::runtime_error("could not tokenize video frames");
        }
        for (size_t i = 0; i < chunks.size(); ++i) { result.push_back(chunks[i]); }
        offset += pending.size();
        pending.clear();
    };
    if (!encoded.empty()) {
        auto indices = selected.indices;
        if (!source_indices.empty()) {
            for (auto & index : indices) { index = source_indices.at(index); }
        }
        mtmd_helper::decode_timeline_frames(encoded, indices, width, height, config.timeout_seconds, consume);
    } else {
        for (auto i : selected.indices) {
            auto bm = read_video_frame(ctx, *this, i);
            const int stride = config.vision_stride > 0 ? config.vision_stride : 32;
            const auto dims = mtmd_helper::frame_dimensions(bm.nx(), bm.ny(), config.max_pixels, stride);
            if (dims != std::make_pair(width, height)) { throw std::invalid_argument("inconsistent video frame dimensions"); }
            if (int(bm.nx()) == width && int(bm.ny()) == height) { consume(std::move(bm)); }
            else { consume(mtmd::bitmap(mtmd_bitmap_resize_bicubic(bm.ptr.get(), width, height))); }
        }
    }
    if (offset != selected.indices.size() || result.size() != selected.input_tokens) {
        throw std::runtime_error(string_format("video tokenization disagrees with plan (%zu versus %zu tokens)", result.size(), selected.input_tokens));
    }
    return result;
}

static void expand_cached_view(server_decision_video & video, const json & receipt, const mtmd_helper::video_timeline & original) {
    const auto view = receipt.value("source_view", json::object());
    const auto selected = receipt.value("selected_source_frame_indices", receipt.value("frame_indices", std::vector<size_t>{}));
    const auto & pts = original.timestamps;
    std::vector<size_t> bounds;
    if (view.contains("frame_indices_0_based_half_open")) {
        bounds = view.at("frame_indices_0_based_half_open").get<std::vector<size_t>>();
    } else if (!selected.empty()) {
        bounds = {selected.front(), selected.back() + 1};
    } else if (view.empty() && std::abs(video.duration - original.duration) <= .1) {
        bounds = {0, pts.size()};
    }
    if (bounds.size() != 2 || bounds[0] >= bounds[1] || bounds[1] > pts.size()) {
        throw std::invalid_argument("invalid source frame bounds for the cached video");
    }
    const size_t first = selected.empty() ? bounds.front() : selected.front();
    if (first < bounds[0] || first >= bounds[1]) { throw std::invalid_argument("cached first frame is outside its source view"); }
    const double origin = pts[first] - video.timestamps.front();
    if (!selected.empty() && (selected.size() != video.timestamps.size() || selected.back() >= pts.size() ||
        std::abs(pts[selected.back()] - origin - video.timestamps.back()) > .02)) {
        throw std::invalid_argument("cached timestamps disagree with original video");
    }
    video.timestamps.clear();
    for (size_t i = bounds[0]; i < bounds[1]; ++i) {
        const double t = pts[i] - origin;
        if (t >= 0 && t < video.duration) {
            video.source_indices.push_back(i);
            video.timestamps.push_back(t);
        }
    }
    if (video.timestamps.empty()) { throw std::invalid_argument("empty source video view"); }
}

void server_decision_context::attach_video(const json & body, mtmd_context * ctx, const mtmd_helper_init_opt & opt,
                                          std::vector<server_decision_question> & questions, const decision_video_files & local) const {
    if (!body.contains("videos") || body["videos"].is_null() || body["videos"].empty()) { return; }
    if (!ctx || type != COMMON_DECISION_TYPE_SENSENOVA_DECISION || !body["videos"].is_array() || body["videos"].size() != 1) {
        throw std::invalid_argument("expected one video and a SenseNova-Decision-4B vision projector");
    }
    const auto & input = body["videos"].at(0);
    json path_source;
    if (input.is_string() && local.read) { path_source["path"] = input; }
    const auto & source = path_source.is_null() ? input : path_source;
    if (!source.is_object() || source.contains("start") || source.contains("end") || source.contains("crop") ||
        source.contains("start_time") || source.contains("end_time")) {
        throw std::invalid_argument("expected a full video or timestamped frames");
    }
    if (int(source.contains("data")) + int(source.contains("frames")) + int(source.contains("path")) != 1) {
        throw std::invalid_argument("supply one video source");
    }
    auto video = std::make_shared<server_decision_video>();
    video->config = video_policy;
    video->init_opt = opt;
    video->local = local;
    json receipt;
    if (source.contains("frames")) {
        video->duration = source.at("duration").get<double>();
        video->frames = source.at("frames");
        const auto & timestamps = source.at("timestamps");
        if (!timestamps.is_array()) { throw std::invalid_argument("video timestamps must be an array"); }
        for (const auto & timestamp : timestamps) { video->timestamps.push_back(timestamp.get<double>()); }
        if (!video->frames.is_array() || video->frames.size() != video->timestamps.size() || video->timestamps.empty()) {
            throw std::invalid_argument("each frame requires one timestamp");
        }
        mtmd_helper::sample_timestamps(video->timestamps, video->duration, 1);
        const auto target = video_policy.target_frames(video->duration);
        if (video_policy.duration_tiers && video->duration > video_policy.base_seconds && target > video->frames.size()) {
            if (video_policy.expand_cached && local.cached_origin) { receipt = local.cached_origin(source); }
            if (!receipt.is_null()) { video->encoded = local.read(receipt.at("source_video").get<std::string>()); }
            else if (!video_policy.cached_fallback) { throw std::invalid_argument("original video required to expand cached frames"); }
        }
    } else if (source.contains("path")) {
        if (!local.read) { throw std::invalid_argument("server file paths are unsupported"); }
        video->encoded = local.read(source.at("path").get<std::string>());
    } else {
        std::vector<raw_buffer> files;
        decision_load_image(source.at("data"), files);
        video->encoded = std::move(files.front());
    }
    std::pair<int,int> dims;
    const int stride = video_policy.vision_stride > 0 ? video_policy.vision_stride : 32;
    if (!video->encoded.empty()) {
        auto info = mtmd_helper::probe_timeline(video->encoded, video_policy.timeout_seconds);
        dims = mtmd_helper::frame_dimensions(info.width, info.height, video_policy.max_pixels, stride);
        if (!receipt.is_null()) { expand_cached_view(*video, receipt, info); }
        else {
            video->duration = info.duration;
            if (source.contains("duration") && std::abs(source.at("duration").get<double>() - info.duration) > .1) {
                throw std::invalid_argument("declared duration disagrees with decoded video");
            }
            video->timestamps = std::move(info.timestamps);
        }
    } else if (video->frames.is_array()) {
        auto first = read_video_frame(ctx, *video, 0);
        dims = mtmd_helper::frame_dimensions(first.nx(), first.ny(), video_policy.max_pixels, stride);
    } else {
        throw std::invalid_argument("empty encoded video");
    }
    video_policy.target_frames(video->duration);
    video->width = dims.first;
    video->height = dims.second;
    for (auto & q : questions) { q.video = video; }
}


// audio is base64 data, as a data URL or not (OpenAI input_audio)
static void decision_load_audio(const json & data, std::vector<raw_buffer> & files) {
    if (!data.is_string() || string_starts_with(data.get<std::string>(), "http") || string_starts_with(data.get<std::string>(), "file://")) {
        throw std::invalid_argument("audio must be base64 data");
    }
    if (files.size() >= DECISION_MAX_IMAGES) {
        throw std::invalid_argument(string_format("too many media files, the maximum is %zu", DECISION_MAX_IMAGES));
    }
    handle_media(files, data.get<std::string>(), "");
}

json server_decision_context::parse_state(const json & body, std::vector<raw_buffer> & files) const {
    if (type != COMMON_DECISION_TYPE_SENSENOVA_DECISION && body.contains("videos") && !body.at("videos").is_null() && !body.at("videos").empty()) {
        throw std::invalid_argument("\"videos\" is not supported");
    }
    const size_t max_media = type == COMMON_DECISION_TYPE_SENSENOVA_DECISION ? context_limit_ : DECISION_MAX_IMAGES;
    // "images" and "audio" are aliases of "files"
    for (const char * key : {"files", "images", "audio"}) {
        if (!body.contains(key) || body.at(key).is_null()) {
            continue;
        }
        if (!body.at(key).is_array()) {
            throw std::invalid_argument(string_format("\"%s\" must be an array", key));
        }
        for (const auto & url : body.at(key)) {
            decision_load_image(url, files, max_media);
        }
    }

    const json & state = body.at("state");
    const bool is_wrapped = state.is_object() && state.contains("messages");
    const json & messages = is_wrapped ? state.at("messages") : state;
    if (!messages.is_array()) {
        return state;
    }

    // chat messages: take the image and audio parts out of the content
    json messages_out = json::array();
    for (const auto & msg : messages) {
        if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) {
            messages_out.push_back(msg);
            continue;
        }
        json content = json::array();
        for (const auto & part : msg.at("content")) {
            if (part.is_object() && json_value(part, "type", std::string()) == "image_url" && part.contains("image_url")) {
                const json & image_url = part.at("image_url");
                decision_load_image(image_url.is_object() && image_url.contains("url") ? image_url.at("url") : image_url, files, max_media);
            } else if (part.is_object() && json_value(part, "type", std::string()) == "input_audio" && part.contains("input_audio")) {
                const json input_audio = json_value(part, "input_audio", json::object());
                decision_load_audio(input_audio.contains("data") ? input_audio.at("data") : json_value(input_audio, "url", json()), files);
            } else {
                content.push_back(part);
            }
        }
        json msg_out = msg;
        msg_out["content"] = content;
        messages_out.push_back(msg_out);
    }

    if (!is_wrapped) {
        return messages_out;
    }
    json state_out = state;
    state_out["messages"] = messages_out;
    return state_out;
}

//
// prompt
//

// replace text in all strings of a JSON value
static json decision_replace_text(const json & val, const std::string & search, const std::string & replace, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    if (val.is_string()) {
        std::string str = val.get<std::string>();
        string_replace_all(str, search, replace);
        return str;
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(decision_replace_text(item, search, replace, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[key] = decision_replace_text(item, search, replace, depth + 1);
        }
        return out;
    }
    return val;
}


json server_decision_context::prepare_state(const json & state) const {
    return state;
}

size_t server_decision_context::n_variants(const server_decision_question & question) const {
    (void) question;
    return 1;
}

size_t server_decision_context::n_outputs(const server_decision_question & question) const {
    return question.options.size();
}

// Escape token spellings as the native prompt renderer does.
static std::string decision_escape_text(const json & value, bool option_key = false, bool image_slots = false) {
    const std::string text = value.is_string() ? value.get<std::string>() : value.dump();
    std::string result;
    for (size_t i = 0; i < text.size();) {
        const size_t start = text.find('<', i);
        result.append(text, i, start == std::string::npos ? start : start - i);
        if (start == std::string::npos) {
            break;
        }
        size_t end = start;
        if (!option_key && (text.compare(start, 7, "<video>") == 0 || (!image_slots && text.compare(start, 7, "<image>") == 0) ||
            text.compare(start, 5, "<|im_") == 0 || text.compare(start, 9, "<|vision_") == 0 ||
            text.compare(start, 11, "<|image_pad") == 0 || text.compare(start, 11, "<|video_pad") == 0)) {
            throw std::invalid_argument("unexpected media or control marker in a text decision");
        }
        if (text.compare(start, 2, "<|") == 0) {
            const size_t close = text.find_first_of("<>", start + 2);
            if (close != std::string::npos && text[close] == '>' && close >= start + 3 && text[close - 1] == '|') {
                end = close;
            }
        } else if (text.compare(start, 7, "<think>") == 0) {
            end = start + 6;
        } else if (text.compare(start, 8, "</think>") == 0) {
            end = start + 7;
        }
        if (end == start) {
            result += '<';
        } else {
            result += "\xef\xbc\x9c"; // fullwidth less-than sign
            result.append(text, start + 1, end - start - 1);
            result += "\xef\xbc\x9e"; // fullwidth greater-than sign
        }
        i = end + 1;
    }
    return result;
}

json server_decision_context::render_options(const server_decision_question & question, size_t variant) const {
    const size_t n_options = question.options.size();

    json options = json::array();
    for (size_t i = 0; i < n_options; i++) {
        const auto & opt = question.options[variant == 0 ? i : n_options - 1 - i];
        json option = json{
            {"key",         opt.key},
            {"description", opt.description},
        };
        if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
            option["key"] = decision_escape_text(opt.key, true);
            option["description"] = decision_escape_text(opt.description.is_null() ? json(opt.key) : opt.description);
        }
        if (!label_texts.empty()) {
            option["label"] = label_texts[i];
        }
        options.push_back(option);
    }
    return options;
}

std::string server_decision_context::render(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        size_t n_images) const {
    (void) questions;
    json inp = json{
        {"id",           question.id},
        {"type",         decision_question_type_name(question.type)},
        {"instructions", question.instructions},
        {"state",        state},
        {"options",      render_options(question, variant)},
    };

    if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
        inp["state"] = n_images && state.is_object() && state.empty() ? "" : decision_escape_text(state, false, n_images > 0);
        inp["instructions"] = decision_escape_text(question.instructions);
        if (question.video && question.type != SERVER_DECISION_QUESTION_TEMPORAL) {
            inp["state"] = string_format("Video:\n%s\nFull video duration: %.6f seconds.\n",
                get_media_marker(), question.video->duration) + inp["state"].get<std::string>();
        }
    }

    // Structured references already occupy their positions in the state, instructions and options.
    json images = json::array();
    if (n_images > 0 && !question.structured) {
        inp = decision_replace_text(inp, get_media_marker(), " ");
        for (size_t i = 0; i < n_images; i++) {
            images.push_back(get_media_marker());
        }
    }
    if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION && n_images > 0 && !question.structured) {
        std::string value = inp.at("state");
        const std::string marker = get_media_marker();
        std::string prefix;
        size_t count = 0;
        for (size_t pos = value.find("<image>"); pos != std::string::npos; pos = value.find("<image>", pos)) {
            value.replace(pos, 7, marker);
            pos += marker.size();
            ++count;
        }
        if (count == 0) {
            for (size_t i = 0; i < n_images; ++i) {
                prefix += marker + "\n";
            }
        } else if (count != n_images) {
            throw std::invalid_argument("the number of image slots must match the supplied images");
        }
        inp["state"] = prefix + value;
    }
    if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
        const std::string tail = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        if (question.type == SERVER_DECISION_QUESTION_BBOX) {
            if (n_images != 1 || question.video) {
                throw std::invalid_argument("bbox requires exactly one still image");
            }
            return "<|im_start|>system\nLocate the requested object. Read four normalized xyxy coordinates; "
                   "do not generate explanatory text.<|im_end|>\n<|im_start|>user\nState:\n" +
                inp["state"].get<std::string>() + "\n\nObject to locate:\n" + inp["instructions"].get<std::string>() +
                tail + "<|bbox_x1|>\n<|bbox_y1|>\n<|bbox_x2|>\n<|bbox_y2|>";
        }
        if (question.type == SERVER_DECISION_QUESTION_TEMPORAL) {
            if (!question.video || n_images) {
                throw std::invalid_argument("temporal grounding requires one video and no still images");
            }
            return "<|im_start|>system\nLocate the requested event in the full video. Read normalized start and end "
                   "positions; do not generate explanatory text.<|im_end|>\n<|im_start|>user\nVideo:\n" +
                std::string(get_media_marker()) + string_format("\nFull video duration: %.6f seconds.\nState:\n", question.video->duration) +
                inp["state"].get<std::string>() + "\nEvent to locate:\n" + inp["instructions"].get<std::string>() +
                tail + "<|time_start|>\n<|time_end|>";
        }
    }
    inp["images"] = images;

    jinja::context ctx(tmpl->source());
    jinja::global_from_json(ctx, inp, false);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl->prog);
    return jinja::runtime::gather_string_parts(results)->as_string().str();
}

void server_decision_context::fill_task(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        const std::vector<raw_buffer> & files,
        mtmd_context * mctx,
        const mtmd_helper_init_opt & init_opt,
        server_task & task) const {
    if (question.video && !files.empty()) { throw std::invalid_argument("use one video without additional media"); }
    const std::string prompt = render(state, questions, question, variant, files.size());

    auto enforce_text_budget = [&](const server_tokens & toks) {
        if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION && !question.video && max_text_tokens_ > 0) {
            size_t n_text_tokens = 0;
            for (size_t i = 0; i < toks.size(); ++i) {
                if (toks[i] != LLAMA_TOKEN_NULL) {
                    ++n_text_tokens;
                }
            }
            if (n_text_tokens > max_text_tokens_) {
                throw std::invalid_argument(string_format(
                    "prompt text exceeds model max_text_tokens (%zu > %zu)", n_text_tokens, max_text_tokens_));
            }
        }
    };

    if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION && (question.video || !files.empty())) {
        try {
            if (files.size() > 1 && context_limit_) {
                mtmd::bitmaps shapes;
                for (const auto & file : files) {
                    mtmd_helper_media_meta meta{};
                    if (mtmd_helper_get_media_meta(file.data(), file.size(), init_opt, &meta) != 0 ||
                            meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE) {
                        break;
                    }
                    shapes.entries.emplace_back(meta.width, meta.height, nullptr);
                }
                if (shapes.entries.size() == files.size()) {
                    const size_t count = tokenize_mtmd_bitmaps(mctx, prompt, shapes.c_ptr()).size();
                    if (count > context_limit_) {
                        throw std::invalid_argument(string_format(
                            "request requires %zu tokens, exceeding max context capacity %zu. "
                            "Shorten the text or use fewer or smaller images.", count, context_limit_));
                    }
                }
            }
            task.tokens = question.video ? question.video->tokenize(mctx, vocab, prompt) : process_mtmd_prompt(mctx, prompt, files, init_opt);
        } catch (const std::runtime_error & error) {
            if (question.structured) {
                throw std::invalid_argument(std::string("invalid structured image input: ") + error.what());
            }
            throw;
        }
        enforce_text_budget(task.tokens);
        const bool box = question.type == SERVER_DECISION_QUESTION_BBOX;
        if (box || question.type == SERVER_DECISION_QUESTION_TEMPORAL) {
            const std::vector<std::string> markers = box
                ? std::vector<std::string>{"<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"}
                : std::vector<std::string>{"<|time_start|>", "<|time_end|>"};
            task.decision.no_batching = true;
            task.decision.span.resize(task.tokens.size());
            size_t start = 0;
            for (const auto & marker : markers) {
                const auto ids = common_tokenize(vocab, marker, false, true);
                if (ids.size() != 1) {
                    throw std::invalid_argument("invalid localization marker: " + marker);
                }
                size_t found = task.tokens.size();
                for (size_t i = 0; i < task.tokens.size(); ++i) {
                    if (task.tokens[i] == ids[0]) {
                        if (found != task.tokens.size()) { throw std::invalid_argument("duplicate localization marker"); }
                        found = i;
                    }
                }
                if (found == task.tokens.size() || found < start) {
                    throw std::invalid_argument("missing or out-of-order localization marker: " + marker);
                }
                start = found + 1;
                task.decision.span_types.push_back(box ? LLAMA_POOL_SPAN_TYPE_BBOX_COORD : LLAMA_POOL_SPAN_TYPE_TIME_COORD);
                task.decision.span[start - 1] = task.decision.span_types.size();
            }
            return;
        }
        task.decision.pooled_classes = n_outputs(question);
        return;
    }

    llama_tokens tokens = common_tokenize(vocab, prompt, false, true);
    if (type == COMMON_DECISION_TYPE_SENSENOVA_DECISION) {
        task.decision.pooled_classes = n_outputs(question);
    }
    task.tokens = server_tokens(tokens, false);
    enforce_text_budget(task.tokens);
}

//
// answer
//

float server_decision_context::get_temperature(const server_decision_question & question) const {
    const size_t n = question.options.size();
    const std::string type_name = decision_question_type_name(question.type);

    // the temperature can depend on the number of options, the buckets are the ones used to fit it
    const std::string bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";

    for (const auto & name : {type_name + "." + bucket, type_name}) {
        const auto it = temperatures.find(name);
        if (it != temperatures.end()) {
            return it->second;
        }
    }
    return 1.0f;
}

// confidence formulas are the ones published by TypeSafe

static double decision_confidence_choice(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const double uniform = 1.0 / probs.size();
    const double p_max   = *std::max_element(probs.begin(), probs.end());
    return std::max(0.0, (p_max - uniform) / (1.0 - uniform));
}

static double decision_confidence_score(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const size_t n    = probs.size();
    const size_t mode = std::max_element(probs.begin(), probs.end()) - probs.begin();

    // mean distance to the mode, relative to the one of a uniform distribution around its center
    double dist         = 0.0;
    double dist_uniform = 0.0;
    for (size_t i = 0; i < n; i++) {
        dist         += probs[i] * std::fabs((double) i - (double) mode);
        dist_uniform += std::fabs((double) i - (n - 1) / 2.0) / n;
    }
    return std::max(0.0, 1.0 - dist / dist_uniform);
}

double server_decision_context::get_decision_confidence(server_decision_question_type question_type, const std::vector<double> & probs) const {
    switch (question_type) {
        case SERVER_DECISION_QUESTION_CHOICE: return decision_confidence_choice(probs);
        case SERVER_DECISION_QUESTION_SCORE:  return decision_confidence_score(probs);
        case SERVER_DECISION_QUESTION_BBOX:
        case SERVER_DECISION_QUESTION_TEMPORAL:
        case SERVER_DECISION_QUESTION_NOUL:   break;
    }
    throw std::runtime_error("no confidence for this question type");
}

json server_decision_context::format_answer(const server_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media) const {
    const bool box = question.type == SERVER_DECISION_QUESTION_BBOX;
    if (box || question.type == SERVER_DECISION_QUESTION_TEMPORAL) {
        if (scores.size() != 1 || scores[0].size() != (box ? 5u : 3u) ||
            !std::all_of(scores[0].begin(), scores[0].end(), [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; })) {
            throw std::runtime_error("invalid localization head output");
        }
        const auto & v = scores[0];
        if (box) {
            if (question.structured) {
                return {{"type", "box"}, {"confidence", v[4]},
                        {"box", {{"left", std::min(v[0], v[2])}, {"top", std::min(v[1], v[3])},
                                 {"right", std::max(v[0], v[2])}, {"bottom", std::max(v[1], v[3])}}}};
            }
            return {{"type", "bbox"}, {"image", 0}, {"coordinate_format", "normalized_xyxy"},
                    {"bbox", {{"x1", std::min(v[0], v[2])}, {"y1", std::min(v[1], v[3])},
                              {"x2", std::max(v[0], v[2])}, {"y2", std::max(v[1], v[3])}}},
                    {"confidence", v[4]}, {"confidence_type", "predicted_iou"}};
        }
        const auto ends = std::minmax(v[0], v[1]);
        const double duration = question.video->duration;
        return {{"type", "temporal_grounding"}, {"video", 0}, {"duration", duration}, {"unit", "seconds"},
                {"normalized_segment", json::array({ends.first, ends.second})}, {"segment", json::array({ends.first * duration, ends.second * duration})},
                {"confidence", v[2]}, {"confidence_type", "predicted_temporal_iou"}};
    }
    const size_t n = n_outputs(question);
    if (scores.size() != n_variants(question)) {
        throw std::runtime_error("decision result does not match the number of variants");
    }

    // softmax over the outputs of each variant, then the average of the variants
    float temperature = get_temperature(question);
    // a model can have its own temperature for requests with media
    const auto it_image = temperatures.find("image");
    if (has_media && it_image != temperatures.end()) {
        temperature = it_image->second;
    }
    std::vector<double> probs(n, 0.0);
    for (size_t v = 0; v < scores.size(); v++) {
        const auto & s = scores[v];
        if (s.size() != n) {
            throw std::runtime_error("decision result does not match the number of options");
        }
        // a joint head returns NaN if it could not use the decision order, +inf would make the softmax NaN
        if (std::any_of(s.begin(), s.end(), [](float v) { return std::isnan(v) || v == INFINITY; })) {
            throw std::runtime_error("the model could not evaluate the decision");
        }
        std::vector<double> logits(s.begin(), s.end());
        if (question.type == SERVER_DECISION_QUESTION_SCORE && score_bias.count(n) > 0) {
            for (size_t i = 0; i < n; i++) {
                logits[i] += score_bias.at(n)[i];
            }
        }
        const double logit_max = *std::max_element(logits.begin(), logits.end());
        std::vector<double> p(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            p[i] = std::exp((logits[i] - logit_max) / temperature);
            sum += p[i];
        }
        for (size_t i = 0; i < n; i++) {
            // the second variant is in the reverse order
            probs[v == 0 ? i : n - 1 - i] += p[i] / sum / scores.size();
        }
    }

    json answer = json{{"type", decision_question_type_name(question.type)}};

    if (question.type == SERVER_DECISION_QUESTION_NOUL) {
        for (size_t i = 0; i < n; i++) {
            if (question.options[i].key == "true") {
                answer["noul"] = probs[i];
            }
        }
        return answer;
    }

    json probabilities = json::object();
    for (size_t i = 0; i < n; i++) {
        probabilities[question.options[i].key] = probs[i];
    }

    if (question.type == SERVER_DECISION_QUESTION_CHOICE) {
        const size_t best = std::max_element(probs.begin(), probs.end()) - probs.begin();
        answer["choice"]        = question.options[best].key;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = get_decision_confidence(question.type, probs);
    } else {
        double expected = 0.0;
        json legend = json::object();
        for (size_t i = 0; i < n; i++) {
            expected += i * probs[i];
            legend[question.options[i].key] = question.options[i].description;
        }
        answer["score"]         = expected;
        answer["legend"]        = legend;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = get_decision_confidence(question.type, probs);
    }
    return answer;
}

//
// shared prompt prefix
//

std::vector<server_task> server_decision_group_tasks(std::vector<server_task> && tasks, size_t n_slots) {
    n_slots = std::max(n_slots, (size_t) 1);

    std::vector<server_task> groups;
    for (size_t i = 0; i < tasks.size(); i += n_slots) {
        const size_t end = std::min(tasks.size(), i + n_slots);
        server_task & parent = tasks[i];

        // every task must have at least one token of its own to evaluate
        size_t n_shared = parent.tokens.size() - 1;
        for (size_t j = i + 1; j < end; j++) {
            n_shared = std::min(n_shared, parent.tokens.get_common_prefix(tasks[j].tokens));
            n_shared = std::min({n_shared, tasks[j].tokens.size() - 1, (size_t) parent.decision.pos_first(), (size_t) tasks[j].decision.pos_first()});
        }

        if (end - i < 2 || n_shared == 0) {
            for (size_t j = i; j < end; j++) {
                groups.push_back(std::move(tasks[j]));
            }
            continue;
        }

        parent.n_tokens_shared = n_shared;
        for (size_t j = i + 1; j < end; j++) {
            tasks[j].id_parent = parent.id;
            parent.child_tasks.push_back(std::move(tasks[j]));
        }
        groups.push_back(std::move(parent));
    }
    return groups;
}
