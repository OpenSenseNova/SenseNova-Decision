#pragma once

#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

// typed decision models (TypeSafe /v1/systemone API)
// the model answers each question in one forward pass, no token is generated

enum server_decision_question_type {
    SERVER_DECISION_QUESTION_CHOICE,
    SERVER_DECISION_QUESTION_SCORE,
    SERVER_DECISION_QUESTION_NOUL,
    SERVER_DECISION_QUESTION_BBOX,
    SERVER_DECISION_QUESTION_TEMPORAL,
};

struct server_decision_option {
    std::string key;
    json description; // null if not provided
};

struct decision_video_config {
    bool duration_tiers = false;
    size_t base_frames = 64, max_frames = 64, chunk_frames = 32;
    size_t visual_tokens = 8192, input_tokens = 10000;
    double base_seconds = 180, max_seconds = 3600;
    int max_pixels = 131072, timeout_seconds = 180;
    int vision_stride = 32;
    bool expand_cached = false, cached_fallback = true;

    static decision_video_config from_model(const llama_model * model, const std::string & key);
    size_t target_frames(double duration) const;
};

struct decision_video_plan {
    std::vector<size_t> indices;
    size_t input_tokens = 0;
};

struct decision_video_files {
    std::function<raw_buffer(const std::string &)> read;
    std::function<json(const json &)> cached_origin;
};

struct server_decision_video {
    decision_video_config config;
    raw_buffer encoded;
    json frames;
    std::vector<double> timestamps;
    std::vector<size_t> source_indices;
    double duration = 0;
    int width = 0, height = 0;
    mtmd_helper_init_opt init_opt = {};
    decision_video_files local;

    decision_video_plan plan(const llama_vocab * vocab, const std::string & prompt) const;
    server_tokens tokenize(mtmd_context * ctx, const llama_vocab * vocab, const std::string & prompt) const;
};

struct server_decision_question {
    std::string id;
    server_decision_question_type type;
    bool structured = false;
    json instructions;
    std::vector<server_decision_option> options; // in the order of the model outputs
    std::shared_ptr<const server_decision_video> video = nullptr;
};

struct server_decision_context {
    common_decision_type type = COMMON_DECISION_TYPE_NONE;

    // read the "<arch>.decision.*" metadata, type stays NONE if the model has none
    void init(const llama_model * model, size_t context_limit = 0);

    // true if the questions of a request start with the same tokens, and the model can continue from them
    bool can_share_prompt() const {
        return false;
    }

    // true if the prompt of the model has a place for images
    bool can_use_images() const {
        return type == COMMON_DECISION_TYPE_SENSENOVA_DECISION;
    }

    // false for a decision-only model, it serves no text generation
    bool can_generate() const {
        const auto out = server_model_output_modalities(type, true, false);
        return std::find(out.begin(), out.end(), "text") != out.end();
    }

    // throw std::invalid_argument on bad input
    std::vector<server_decision_question> parse_questions(const json & body, bool support_audio_input, bool structured = false) const;

    void attach_video(const json & body, mtmd_context * ctx, const mtmd_helper_init_opt & opt,
                      std::vector<server_decision_question> & questions, const decision_video_files & local = {}) const;

    const decision_video_config & video_config() const { return video_policy; }
    void set_vision_stride(int stride) { if (stride > 0) { video_policy.vision_stride = stride; } }
    size_t max_text_tokens() const { return max_text_tokens_; }

    // the state as the model reads it, done once per request
    json prepare_state(const json & state) const;

    // returns the state without its images, they are appended to files in order
    json parse_state(const json & body, std::vector<raw_buffer> & files) const;

    // number of prompts that are evaluated to answer this question
    size_t n_variants(const server_decision_question & question) const;

    // set the prompt of one variant of this question, and where to read its result
    void fill_task(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const server_decision_question & question,
            size_t variant,
            const std::vector<raw_buffer> & files,
            mtmd_context * mctx,
            const mtmd_helper_init_opt & init_opt,
            server_task & task) const;

    // scores: the raw model outputs of each variant
    json format_answer(const server_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media = false) const;

private:
    decision_video_config video_policy;
    size_t max_text_tokens_ = 0;
    size_t context_limit_ = 0;
    bool has_bbox = false;
    bool has_temporal = false;
    const llama_vocab * vocab = nullptr;
    std::shared_ptr<const common_chat_template> tmpl; // the "systemone" template

    std::map<std::string, float> temperatures; // "<type>" or "<type>.<n_options bucket>"
    std::map<size_t, std::vector<float>> score_bias; // added to the scores of a score question, by number of levels
    size_t n_options_max       = 0;
    bool   noul_criteria_order = false; // noul options are in the order of the criteria keys, if given
    std::vector<std::string> label_texts;

    std::string render(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const server_decision_question & question,
            size_t variant,
            size_t n_images) const;
    json render_options(const server_decision_question & question, size_t variant) const;
    size_t n_outputs(const server_decision_question & question) const;

    float get_temperature(const server_decision_question & question) const;
    double get_decision_confidence(server_decision_question_type type, const std::vector<double> & probs) const;
};

// group the tasks so that the common prefix of their prompts is evaluated only once
// each group is one parent and its children, it takes at most n_slots slots
// note: the order of the tasks is preserved
std::vector<server_task> server_decision_group_tasks(std::vector<server_task> && tasks, size_t n_slots);
