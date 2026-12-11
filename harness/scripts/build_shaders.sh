#!/usr/bin/env bash
# Rebuild src/ui/widgets/shaders/*.qsb from their GLSL sources.
#
# Why a script: the app ships the baked .qsb (no shader compiler at runtime - PySide6's wheel has no `qsb` at all), and
# the bake must be reproducible for review. qsb defaults to SPIR-V ONLY, which neither a desktop OpenGL context nor
# Direct3D 11 can load ("No GLSL shader code found ..." / "No HLSL (shader model 5.0) code found"). GLSL covers the
# OpenGL path (including llvmpipe on a headless host); HLSL 50 covers the Windows d3d11 RHI. QSB 64 (Qt 6.4) stays
# readable by the app's Qt 6.8 runtime even when this script is run with a newer Qt.
#
#   qsb --qsbversion 64 --glsl "100 es,120,150,330,440" --hlsl 50 -o frame.vert.qsb frame.vert
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SHADERS="$ROOT/src/ui/widgets/shaders"
QSB="${QSB:-/usr/lib/qt6/bin/qsb}"
GLSL_VERSIONS="${GLSL_VERSIONS:-100 es,120,150,330,440}"
HLSL_VERSIONS="${HLSL_VERSIONS:-50}"
QSB_VERSION="${QSB_VERSION:-64}"

[ -x "$QSB" ] || { echo "build_shaders: qsb not found at $QSB (set QSB=...)" >&2; exit 1; }

built=0
for source in "$SHADERS"/*.vert "$SHADERS"/*.frag; do
    [ -e "$source" ] || continue
    "$QSB" --qsbversion "$QSB_VERSION" --glsl "$GLSL_VERSIONS" --hlsl "$HLSL_VERSIONS" -o "$source.qsb" "$source"
    built=$((built + 1))
done
echo "build_shaders: $built shader(s) baked with GLSL $GLSL_VERSIONS, HLSL $HLSL_VERSIONS, qsb $QSB_VERSION"
