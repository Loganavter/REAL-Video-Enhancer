#!/usr/bin/env bash
# One lossless render pair with the pack ring OFF and ON, then byte-compare the two files.
#
# Why this exists: the ring removes a 12.44 MB pageable copy per frame and measured 3.46 ms -> 0.39 ms on the
# pack line (null sink, `logs/pack-split/ab/`). But a payload ring that moves the picture is worse than the copy
# it removes - the earlier attempt at this path rendered 12.6 dB against the reference because slots were rewritten
# before ffmpeg had the bytes (`RenderVideo.py:745-752`). So the timing number is only half the acceptance: the two
# files below must be byte-identical, and that is what this script proves or refuses.
#
# Usage:  harness/model/esrgan-compact/scripts/pack_ring_identity.sh            (writes /tmp/opencode/idpair, prints the verdict)
# Exit:   0 identical, 1 different (prints the first differing offset), 2 a render failed.
set -u
APP=/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2
PY="$APP/python/python/bin/python3"
CLIP=${CLIP:-/tmp/opencode/bd_violet20s.mkv}
OUT=${OUT:-/tmp/opencode/idpair}
PIXFMT=${PIXFMT:-yuv444p}          # yuv420p10le covers the 10-bit payload path, which the ring must also survive
TR=${TR:-no}                       # "on" drops --no_temporal_reuse: the gate must then refuse the ring by itself
EXTRA=${EXTRA:-}                   # e.g. "--tile_reuse on"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"

render() {                                  # $1 = ring value, $2 = destination
    local tr_args=(--no_temporal_reuse)
    [ "$TR" = "on" ] && tr_args=()          # let the app decide, so the gate is what refuses (or allows) the ring
    ( cd "$REPO/backend" && flock -n /var/tmp/opencode/gpu.lock timeout 1800 \
        env RVE_PACK_RING="$1" "$PY" rve-backend.py \
            --ffmpeg_path "$APP/bin/ffmpeg" --backend tensorrt \
            --upscale_model "$APP/custom_models/2x-Futsuu-Anime(1).pth" \
            --overwrite "${tr_args[@]}" --input "$CLIP" --int8_fit int8 \
            --output "$2" --video_encoder_preset ffv1 --video_pixel_format "$PIXFMT" $EXTRA ) \
        > "$OUT/ring$1.log" 2>&1
}

echo "== ring OFF -> $OUT/off.mkv"; render 0 "$OUT/off.mkv" || { echo "render FAILED (ring off), see $OUT/ring0.log"; exit 2; }
echo "== ring ON  -> $OUT/on.mkv";  render 1 "$OUT/on.mkv"  || { echo "render FAILED (ring on), see $OUT/ring1.log"; exit 2; }

# Compare DECODED FRAMES, not container bytes: an mkv carries a segment UID and a write date, so two runs with
# identical pictures still differ as files. A lossless codec plus identical frame hashes is the real test.
HASHES="$OUT/frames.md5"
for f in off on; do
    "$APP/bin/ffmpeg" -v error -i "$OUT/$f.mkv" -f framemd5 - 2>/dev/null \
        | grep -v '^#' | awk -F, '{print $NF}' > "$OUT/$f.frames.md5"
done
if diff -q "$OUT/off.frames.md5" "$OUT/on.frames.md5" >/dev/null; then
    echo "IDENTITY: every decoded frame is bit-identical ($(wc -l < "$OUT/off.frames.md5") frames)"
    echo "frames-md5 $(sha256sum "$OUT/off.frames.md5" | cut -d' ' -f1)  container-bytes $(stat -c%s "$OUT/off.mkv")"
    grep -h "pack ring:" "$OUT"/ring*.log 2>/dev/null | sed 's/^BACKEND: /  gate: /'
    exit 0
fi
echo "DIFFERENT: the ring changed the picture - do not ship it"
diff "$OUT/off.frames.md5" "$OUT/on.frames.md5" | head -5
exit 1
