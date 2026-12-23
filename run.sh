#!/bin/sh
set -eu

fail() { echo "$*" >&2; exit 1; }
usage() {
    echo "Usage: $0 [request.json | -]"
    echo "       $0 --api [--safetensors PATH] [--host ADDRESS] [--port PORT]"
    echo "       $0 --gradio [--open] [--lang zh|en] [--api URL] [--host ADDRESS] [--port PORT]"
    echo "Use - for JSON on stdin. Set SENSENOVA_DECISION_MODEL to use a different GGUF path."
}

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
script=""
case ${1-} in
    --api) script=serve_sensenova_decision.py ;;
    --gradio) script=gradio_app.py ;;
esac
if [ -n "$script" ]; then
    shift
    py="$root/.venv/bin/python"
    [ -x "$py" ] || py=python3
    exec "$py" "$root/$script" "$@"
fi
[ "$#" -le 1 ] || { usage >&2; exit 2; }
case ${1-} in -h|--help) usage; exit 0 ;; esac
pkg="$root/model_gguf"
model=${SENSENOVA_DECISION_MODEL:-"$pkg/model.gguf"}
request=${1:-"$root/request.json"}
target=sensenova-decision-infer
[ -f "$model" ] && [ -r "$model" ] || fail "Cannot read: $model (set SENSENOVA_DECISION_MODEL or see README.md)"
if [ "$request" != - ] && [ "$request" != --worker ]; then
    [ -f "$request" ] && [ -r "$request" ] || fail "Cannot read: $request"
fi

# Rebuild older executables on the first service launch.
built() {
    [ -x "$build/bin/$target" ] || return 1
    if [ -f "$root/src/llama.cpp/tools/server/$target.cpp" ]; then
        for source in "$target.cpp" server-decision.cpp server-decision.h; do
            [ ! "$root/src/llama.cpp/tools/server/$source" -nt "$build/bin/$target" ] || return 1
        done
        "$build/bin/$target" --help 2>&1 | grep -q 'Multiple images share the context budget' || return 1
    fi
    [ "$request" != --worker ] || "$build/bin/$target" --help 2>&1 | grep -q -- '--worker'
}

infer() {
    if [ "$request" = --worker ]; then exec "$1" "$model" --worker; fi
    if [ "$request" = - ]; then exec "$1" "$model"; fi
    exec "$1" "$model" < "$request"
}

locate_cuda() {
    # Respect explicit compiler settings and an already configured shell.
    if [ -n "${CUDACXX:-}" ] || command -v nvcc >/dev/null 2>&1; then return; fi
    for toolkit in "${CUDAToolkit_ROOT:-}" "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda; do
        [ -n "$toolkit" ] && [ -x "$toolkit/bin/nvcc" ] || continue
        export PATH="$toolkit/bin:$PATH"
        return
    done
}

build_gpu() {
    [ -f "$root/src/llama.cpp/tools/server/$target.cpp" ] || fail "Missing inference sources in $root/src/llama.cpp"
    if [ -x "$root/.venv/bin/cmake" ]; then export PATH="$root/.venv/bin:$PATH"; fi
    command -v cmake >/dev/null || fail "Build tools unavailable. Set up the uv environment in docs/build.md and run 'uv pip install -r requirements.txt'."
    mkdir -p "$build"
    echo "Building $target ..." >&2
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@" > "$build/configure.log" 2>&1 || {
        cat "$build/configure.log" >&2
        if [ "$build" = "$root/build/cuda" ] && [ -z "${CUDACXX:-}" ] && ! command -v nvcc >/dev/null 2>&1; then
            fail "Cannot find nvcc. Set CUDA_HOME to your CUDA Toolkit directory or add its bin directory to PATH. See docs/build.md."
        fi
        exit 1
    }
    cmake --build "$build" --config Release --target "$target" \
        --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" >&2
}

run_bundled_cuda() {
    # Object storage may strip permissions and links. Leave the release untouched.
    bin="$pkg/bin"
    bundled="$bin/$target"
    cache="$root/build/sm90"
    if [ ! -x "$bundled" ]; then
        mkdir -p "$cache"
        if [ ! -x "$cache/$target" ] || ! cmp -s "$bundled" "$cache/$target"; then
            cp "$bundled" "$cache/$target.$$"
            chmod +x "$cache/$target.$$"
            mv -f "$cache/$target.$$" "$cache/$target"
        fi
        bundled="$cache/$target"
    fi
    for lib in "$bin"/lib*.so.1.*.*; do
        [ -f "$lib" ] || continue
        name=${lib##*/}
        soname=${name%%.so.*}.so.1
        if [ ! -e "$bin/$soname" ]; then
            mkdir -p "$cache"
            ln -sf "$lib" "$cache/$soname"
        fi
    done
    libs="$bin:$cache${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if LD_LIBRARY_PATH="$libs" "$bundled" --help 2>&1 | grep -q 'Multiple images share the context budget'; then
        export LD_LIBRARY_PATH="$libs"
        infer "$bundled"
    fi
    echo "Bundled CUDA runtime unavailable or out of date. Trying a local build." >&2
}

case $(uname -s) in
    Linux)
        case ${CUDA_VISIBLE_DEVICES-all} in ''|-1) fail "CUDA is disabled." ;; esac
        command -v nvidia-smi >/dev/null || fail "Cannot find nvidia-smi. Check the NVIDIA driver and PATH. See docs/build.md."
        caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits) || fail "Cannot query NVIDIA GPUs."
        caps=$(printf '%s\n' "$caps" | sort -u)
        [ -n "$caps" ] || fail "No NVIDIA GPU detected."
        if [ "$request" != --worker ] && [ "$(uname -m)" = x86_64 ] && [ "$caps" = 9.0 ] && [ -f "$pkg/bin/$target" ]; then
            run_bundled_cuda
        fi
        build="$root/build/cuda"
        if ! built; then
            archs=$(printf '%s\n' "$caps" | tr -d '.' | paste -sd ';' -)
            locate_cuda
            build_gpu -DCMAKE_CUDA_ARCHITECTURES="$archs"
        fi
        ;;
    Darwin)
        [ "$(uname -m)" = arm64 ] || fail "Run in an Apple Silicon terminal."
        build="$root/build/metal"
        built || build_gpu
        ;;
    *) fail "Use Linux with NVIDIA CUDA or macOS with Apple Silicon." ;;
esac
infer "$build/bin/$target"
