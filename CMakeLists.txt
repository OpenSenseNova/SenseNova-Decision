cmake_minimum_required(VERSION 3.18)
project(SenseNovaDecision VERSION 1.0.2 LANGUAGES C CXX)

# The release includes a custom model loader, decision heads and media support.
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_BUILD_TOOLS ON)
set(LLAMA_BUILD_SERVER ON)
set(LLAMA_OPENSSL OFF)
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin")

if(APPLE)
    set(GGML_METAL ON)
    set(GGML_METAL_EMBED_LIBRARY ON)
elseif(WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(GGML_CUDA ON)
    set(GGML_CUDA_NCCL OFF)
    set(GGML_CUDA_FA_QUANTS "f16-f16;bf16-bf16" CACHE STRING "Decision attention types")
else()
    message(FATAL_ERROR "Use NVIDIA CUDA on Linux/Windows or Metal on Apple Silicon.")
endif()

add_subdirectory(src/llama.cpp)

# Linux only. Trace ownership and inject recoverable failures without changing the worker.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gguf-context-probe.cpp")
    add_executable(gguf-context-probe EXCLUDE_FROM_ALL
        src/llama.cpp/tools/server/sensenova-decision-infer.cpp tests/gguf-context-probe.cpp)
    target_include_directories(gguf-context-probe PRIVATE src/llama.cpp/src src/llama.cpp/tools/mtmd)
    target_compile_features(gguf-context-probe PRIVATE cxx_std_17)
    target_link_libraries(gguf-context-probe PRIVATE server-context)
    target_link_options(gguf-context-probe PRIVATE
        LINKER:--wrap=llama_init_from_model,--wrap=llama_free,--wrap=llama_memory_clear,--wrap=llama_process)
endif()
