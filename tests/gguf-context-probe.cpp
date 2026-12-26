// Test-only GNU ld wrappers. Leave the model, context and forward pass real.
#include "llama.h"

#include <cstdio>
#include <cstdlib>

extern "C" {
llama_context * __real_llama_init_from_model(llama_model *, llama_context_params);
void __real_llama_free(llama_context *);
void __real_llama_memory_clear(llama_memory_t, bool);
int32_t __real_llama_process(llama_context *, llama_process_type, llama_batch_ext *);

llama_context * __wrap_llama_init_from_model(llama_model * model, llama_context_params params) {
    if (std::getenv("FAIL_GROWTH") && params.n_ctx > 256) {
        std::fprintf(stderr, "ctx:allocation_failed\n");
        return nullptr;
    }
    auto * ctx = __real_llama_init_from_model(model, params);
    if (ctx) {
        std::fprintf(stderr, "ctx:new %u\n", llama_n_ctx(ctx));
    }
    return ctx;
}

void __wrap_llama_free(llama_context * ctx) {
    __real_llama_free(ctx);
    std::fprintf(stderr, "ctx:free\n");
}

void __wrap_llama_memory_clear(llama_memory_t memory, bool data) {
    __real_llama_memory_clear(memory, data);
    if (data) {
        std::fprintf(stderr, "ctx:clear\n");
    }
}

int32_t __wrap_llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    const int32_t result = __real_llama_process(ctx, type, batch);
    if (std::getenv("FAIL_FORWARD") && llama_n_ctx(ctx) > 256 && result == 0) {
        std::fprintf(stderr, "ctx:forward_failed\n");
        return -2;
    }
    return result;
}
}
