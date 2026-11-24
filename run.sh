#!/usr/bin/env bash

set -euo pipefail

# Builds the optimized (Release) renderer and runs it. Use the presets in
# CMakePresets.json for other builds: debug (tests) and profile (profilers).
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${project_dir}"

cmake --preset release > /dev/null
cmake --build --preset release --parallel
"${project_dir}/build/release/pathtracer" "$@"
