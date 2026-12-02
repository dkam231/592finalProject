#!/usr/bin/env bash
# Purpose: compile the existing pinned llama.cpp source with CUDA if no server
# executable exists, then verify CUDA device visibility and print tool versions.
# Requires a CUDA toolkit and a Slurm GPU allocation; fetches no source.
# LLAMA_CUDA_ARCHITECTURES selects GPU targets and LLAMA_BUILD_DIR isolates builds.
# LLAMA_CXX_STANDARD_LIBRARIES supports older GCC filesystem linking.
set -euo pipefail

: "${SLURM_JOB_ID:?Run compilation inside a Slurm GPU allocation}"
if [[ -n "${CUDA_MODULE:-}" ]]; then module load "$CUDA_MODULE"; fi
command -v nvcc >/dev/null || { echo 'Load a CUDA toolkit with nvcc first.' >&2; exit 1; }
nvidia-smi

source_dir="${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}"
build_dir="${LLAMA_BUILD_DIR:-$source_dir/build}"
server="${LLAMA_SERVER:-$build_dir/bin/llama-server}"
cuda_architectures="${LLAMA_CUDA_ARCHITECTURES:-70;75;80;86;89;90}"
link_options=()
# GCC 8 keeps C++17 filesystem symbols in a separate library. Pass this as
# a toolchain/system-library setting so it appears after the object files
# and target libraries; putting it in early linker flags can leave the same
# undefined references unresolved. This option changes linking, not CUDA code.
if [[ -n "${LLAMA_CXX_STANDARD_LIBRARIES:-}" ]]; then
    link_options+=("-DCMAKE_CXX_STANDARD_LIBRARIES:STRING=$LLAMA_CXX_STANDARD_LIBRARIES")
fi

if [[ ! -x "$server" ]]; then
    if [[ ! -d "$source_dir/.git" ]]; then
        echo "Source is missing: $source_dir" >&2
        echo 'Fetch the documented pinned source on a network-enabled node first.' >&2
        exit 1
    fi
    cmake -S "$source_dir" -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
      "-DCMAKE_CUDA_ARCHITECTURES=$cuda_architectures" \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      "${link_options[@]}"
    cmake --build "$build_dir" --target llama-server \
      --parallel "${SLURM_CPUS_PER_TASK:-4}"
fi

devices="$("$server" --list-devices 2>&1)"
printf '%s\n' "$devices"
if [[ "$devices" != *CUDA* ]]; then
    echo 'CUDA device not detected; refusing CPU inference.' >&2
    exit 1
fi
"$server" --version
nvcc --version
printf 'Set LLAMA_SERVER=%s when submitting inference jobs.\n' "$server"
