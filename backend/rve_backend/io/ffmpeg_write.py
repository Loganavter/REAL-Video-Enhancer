"""The writer half of the old ``FFmpegBuffers`` module (PEP 8 package layout).

The output-side helpers (container flags, pixel-format choice, colour tags) live here with
``FFmpegWrite`` because every one of them describes the file this writer produces;
``render_video`` imports ``resolve_output_pixel_format`` from this module.
"""

import os
import queue
import re
import subprocess
import time

from .write_buffer import WriteBuffer
from ..utils.util import (
    log,
    subprocess_popen_without_terminal,
)
from ..utils.encoders import EncoderSettings
from ..utils.Segment import audio_trim_filter, segment_args

#: Planar (and the P010 semi-planar) YUV pipe formats: all are limited-range payloads for
#: the writer's tags, and none of them may receive an RGB->YUV `scale` filter.
_YUV_PIPE_FORMATS = frozenset({
    "yuv420p", "yuv422p", "yuv444p",
    "yuv420p10le", "yuv422p10le", "yuv444p10le", "p010le",
})


def _is_yuv_pipe(pipe: str | None) -> bool:
    return str(pipe or "").strip().lower() in _YUV_PIPE_FORMATS


def _descriptor_matches_planar_raw(intake, target_pixel_format: str, target_matrix: str) -> bool:
    """Exact gate for reusing a reader's raw planar bytes as the writer's pipe payload.

    Layout/depth/subsampling, limited range, the target pixel format and the luma matrix
    must all match: a mismatch would feed e.g. 4:2:2 bytes to a 4:2:0 pipe or wrong-matrix
    samples to the encoder, which cannot fail loudly (same byte count on some layouts).
    """
    if intake is None:
        return False
    from ..utils.YuvMatrices import normalize_matrix
    from ..utils.yuv_intake import pixel_format_layout

    try:
        depth, hsub, vsub = pixel_format_layout(target_pixel_format)
    except ValueError:
        return False
    if getattr(intake, "pixel_format", None) != target_pixel_format:
        return False
    if (
        getattr(intake, "depth", None),
        getattr(intake, "hsub", None),
        getattr(intake, "vsub", None),
    ) != (depth, hsub, vsub):
        return False
    if str(getattr(intake, "range", "tv") or "").strip().lower() != "tv":
        return False
    target_key = normalize_matrix(target_matrix)
    intake_key = normalize_matrix(getattr(intake, "matrix", None))
    return target_key is not None and intake_key == target_key



#: Containers whose index (`moov`) is written last: with `+faststart` ffmpeg relocates it at close.
_MP4_FAMILY = ("mp4", "mov", "m4v")


def resolve_movflags(output_file: str | None, extension: str | None, preview: bool) -> list[str]:
    """The `-movflags` value for this output, or `[]` when the container takes none.

    An export keeps `+faststart`: a finished file with its index at the front, seekable immediately.
    A *preview* render instead writes fragmented mp4 (`+frag_keyframe+empty_moov` - one fragment per
    keyframe, an empty index up front), because `+faststart` moves the index to the end **at close**:
    until ffmpeg exits the growing file has no index, so a reader following it cannot demux it at all.
    That reader is the preview surface's tail reader (plan-rve-video-preview-widget-2026-11-23).
    Matroska/TS (and everything else) are readable as they grow and stay untouched.
    """
    if not output_file:
        return []
    if str(extension or "").lower() not in _MP4_FAMILY:
        return []
    return ["+frag_keyframe+empty_moov"] if preview else ["+faststart"]


def declares_gop(custom_encoder: str | None) -> bool:
    """Whether a verbatim `-c:v` line already names ffmpeg's `-g` (gop_size).

    The app's `encoder_command` is passed through token for token; an explicit `-g 60` there is the user's
    choice and must not be doubled by the writer's one-second flag. Only the exact option counts - a token
    that merely starts with `-g` (an unrelated flag) does not.
    """
    if not custom_encoder:
        return False
    return any(token == "-g" or token.startswith(("-g=", "-g:"))
               for token in str(custom_encoder).split())


#: Environment variable the render controller sets (`backend_environment()`) with the CPU video encoder's
#: thread budget. `0` (or unset/invalid) means no cap and leaves the command unchanged.
ENCODER_THREADS_ENV = "RVE_ENCODER_THREADS"

#: Hardware encoders manage their own queues (and some reject or ignore `-threads`): the budget only narrows
#: software video encoders.
_HARDWARE_ENCODER_MARKERS = (
    "nvenc", "vaapi", "qsv", "amf", "vulkan", "videotoolbox", "v4l2m2m",
    "cuvid", "omx", "mediacodec", "d3d12va", "d3d11va", "dxva2", "vdpau",
)

#: `threads=` inside a codec-params option (`-x264-params ...`, `-x265-params ...`, `-svtav1-params ...`).
_THREADS_PARAM_RE = re.compile(r"(?:^|[:,\s])threads\s*=", re.IGNORECASE)


def encoder_thread_budget(env=None) -> int | None:
    """The positive `RVE_ENCODER_THREADS` value, or None when unset/empty/0/invalid (no cap)."""
    environment = os.environ if env is None else env
    raw = str(environment.get(ENCODER_THREADS_ENV, "") or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def is_hardware_encoder(encoder_name: str | None) -> bool:
    """Whether *encoder_name* names a hardware video encoder (never receives `-threads`)."""
    text = str(encoder_name or "").strip().lower()
    if not text:
        return False
    if text.endswith("_mf"):  # Media Foundation (h264_mf / hevc_mf / av1_mf)
        return True
    return any(marker in text for marker in _HARDWARE_ENCODER_MARKERS)


def _output_section(tokens: list[str]) -> list[str]:
    """The output-side options: everything after the last `-i <value>` pair (or all tokens when none)."""
    last_input = None
    for index, token in enumerate(tokens):
        if token == "-i":
            last_input = index
    if last_input is None:
        return list(tokens)
    return list(tokens[last_input + 2:])


def video_encoder_in_command(tokens: list[str]) -> str | None:
    """The output video encoder named by `-c:v`/`-vcodec` (or their `=` spellings), if any.

    The last occurrence wins, as it does for ffmpeg. Input options are skipped: the raw pipe's input
    `-vcodec rawvideo` is not the output encoder.
    """
    output = _output_section(tokens)
    encoder = None
    for index, token in enumerate(output):
        if token in ("-c:v", "-vcodec") and index + 1 < len(output):
            encoder = output[index + 1]
        elif token.startswith("-c:v="):
            encoder = token.split("=", 1)[1]
        elif token.startswith("-vcodec="):
            encoder = token.split("=", 1)[1]
    return encoder


def declares_encoder_threads(tokens: list[str]) -> bool:
    """Whether the command/encoder line already names a threads setting (`-threads` or `threads=` params)."""
    for token in tokens:
        low = str(token).lower()
        if low == "-threads" or low.startswith(("-threads=", "-threads:")):
            return True
        if _THREADS_PARAM_RE.search(low):
            return True
    return False


def resolve_pipe_pixel_format(high_bitdepth: bool, *, backend: str, torch_stage: bool,
                              override_upscale_scale: bool = False,
                              declared_color_space: str | None = None,
                              encoder_tag: str | None = None,
                              yuv8_matrix: str | None = "bt709",
                              payload_exists: bool = True, env=None) -> str:
    """Pick the raw pipe format the renderer packs and the writer is told.

    The 8-bit `yuv420p` pipe is selected whenever a frame payload can be packed with a
    supported matrix (bt709/bt601/bt2020 canonical): torch/TensorRT stages pack on the GPU,
    while no-model, ncnn/onnx and `override_upscale_scale` paths pack with the generic
    NumPy packer (the override resize runs plane-wise through `resize_yuv420_bytes`).
    `RVE_YUV8=0` keeps rgb24 as the diagnostic opt-out. An empty declaration means the
    fallback `yuv8_matrix` (bt709 default), a supported declaration selects its canonical
    matrix, and an unsupported/unknown matrix keeps rgb24 so ffmpeg applies the source's own
    matrix instead of a guessed one. A caller with no payload to pack passes
    `payload_exists=False` and stays on rgb24.
    """
    from ..utils.YuvMatrices import normalize_matrix

    env = os.environ if env is None else env
    if high_bitdepth:
        return (
            "p010le"
            if (env.get("RVE_P010") and encoder_tag in ("x265_nvenc", "av1_nvenc"))
            else "yuv420p10le"
        )
    if env.get("RVE_YUV8", "1") == "0":
        log("8-bit pipe: NOT packing yuv420p - RVE_YUV8=0 (keeping rgb24)")
        return "rgb24"
    if not payload_exists:
        log("8-bit pipe: NOT packing yuv420p - no frame payload exists to pack (keeping rgb24)")
        return "rgb24"
    declared = str(declared_color_space or "").strip()
    declared_key = None
    if declared:
        declared_key = normalize_matrix(declared)
        if declared_key is None:
            log(f"8-bit pipe: NOT packing yuv420p - the source declares unsupported matrix "
                f"{declared!r} (keeping rgb24 so ffmpeg uses the declared tags)")
            return "rgb24"
    fallback_key = normalize_matrix(yuv8_matrix)
    if fallback_key is None:
        log(f"8-bit pipe: NOT packing yuv420p - unsupported yuv8_matrix {yuv8_matrix!r} "
            f"(keeping rgb24)")
        return "rgb24"
    chosen = declared_key or fallback_key
    override_note = (
        " (override_upscale_scale resizes packed planes via resize_yuv420_bytes)"
        if override_upscale_scale else "")
    if backend in ("pytorch", "tensorrt") and torch_stage:
        log(f"8-bit pipe: packing yuv420p on the GPU (matrix {chosen}{override_note}) - "
            f"1.5 bytes/px instead of rgb24's 3, and no ffmpeg scale filter "
            f"(RVE_YUV8=0 reverts)")
    else:
        log(f"8-bit pipe: packing yuv420p via the generic NumPy packer (matrix {chosen}; "
            f"backend={backend}, torch_stage={bool(torch_stage)}{override_note}) - "
            f"1.5 bytes/px instead of rgb24's 3 (RVE_YUV8=0 reverts)")
    return "yuv420p"


def ensure_pipe_output_frame(frame, high_bitdepth: bool, pipe_pixel_format: str | None,
                             yuv10_matrix: str = "bt709", yuv8_matrix: str = "bt709"):
    """Give a frame the output-format flags the writer's pipe expects.

    `UpscalePytorch` (upscale and extra restoration) sets these flags on the frame it returns.
    The reader's passthrough frame and the interpolators' synthetic frames do not, so a
    render with only interpolation, restoration or no model would hand the writer RGB bytes
    on a declared YUV pipe (or the wrong YUV depth). This closes that seam once.
    """
    if frame is None or isinstance(frame, (bytes, bytearray, memoryview)):
        return frame
    pipe = str(pipe_pixel_format or "").lower()
    if high_bitdepth:
        target_format = pipe if pipe in ("yuv420p10le", "p010le") else "yuv420p10le"
        matrix = str(yuv10_matrix or "bt709").lower()
        if (getattr(frame, "yuv10_output", False)
                and str(getattr(frame, "yuv10_format", "yuv420p10le") or "yuv420p10le").lower() == target_format
                and str(getattr(frame, "yuv10_matrix", "bt709") or "bt709").lower() == matrix):
            return frame
        # A planar reader payload can pass straight through only when its exact contract
        # equals the pipe target: yuv420p10le layout, 10-bit depth, limited range and the
        # same luma matrix. Anything else (4:2:2/4:4:4, full range, other matrix, p010le)
        # must decode to RGB and re-pack, or the writer would receive torn samples.
        descriptor = getattr(frame, "yuv_input", None)
        has_bytes = getattr(frame, "_bytes", None) is not None
        if target_format == "yuv420p10le" and has_bytes:
            if descriptor is not None:
                if _descriptor_matches_planar_raw(descriptor, "yuv420p10le", matrix):
                    frame.yuv10_output = True
                    frame.yuv10_matrix = matrix
                    frame.yuv10_format = target_format
                    return frame
            elif getattr(frame, "yuv10_input", False):
                # Legacy boolean contract: packed planar yuv420p10le, limited range and
                # implicit BT.709. Only that exact contract may skip the conversion.
                from ..utils.YuvMatrices import normalize_matrix
                if normalize_matrix(matrix) == "bt709":
                    frame.yuv10_output = True
                    frame.yuv10_matrix = matrix
                    frame.yuv10_format = target_format
                    return frame
        try:
            tensor = frame.get_frame_tensor()
        except Exception:
            # Torch-free backends (onnx/ncnn/directml) never initialise `_torch_utils`;
            # decode the frame's bytes/descriptor with NumPy and pack the pipe layout
            # with the matrix-aware 10-bit limited-range packer instead of crashing.
            packer = getattr(frame, "pack_yuv420p10_bytes_np", None)
            if not callable(packer) or (
                getattr(frame, "_bytes", None) is None
                and getattr(frame, "_np", None) is None
            ):
                raise
            packed = packer(matrix=matrix, pixel_format=target_format)
            frame.set_frame_bytes(packed)
            frame.yuv10_input = False
            if target_format == "yuv420p10le":
                from ..utils.yuv_intake import PlanarIntake, matrix_for_colour_space

                frame.yuv_input = PlanarIntake(
                    "yuv420p10le", 10, 2, 2,
                    matrix_for_colour_space(matrix), "tv",
                )
                frame.yuv_chroma_kernel = "swscale"
            else:
                # p010le is not a planar-descriptor layout; the packed bytes are the
                # writer payload directly. Do not leave an old descriptor claiming
                # the replaced bytes are the source layout.
                frame.yuv_input = None
        else:
            frame.set_frame_tensor(tensor)
        frame.yuv10_output = True
        frame.yuv10_matrix = matrix
        frame.yuv10_format = target_format
        return frame
    forced = str(os.environ.get("RVE_PIPE", "") or "").strip().lower()
    if forced:
        pipe = forced
    if pipe == "yuv420p":
        from ..utils.YuvMatrices import normalize_matrix
        matrix8 = normalize_matrix(yuv8_matrix) or "bt709"
        descriptor = getattr(frame, "yuv_input", None)
        if descriptor is not None and getattr(frame, "_bytes", None) is not None:
            if _descriptor_matches_planar_raw(descriptor, "yuv420p", matrix8):
                # Exact limited-range 8-bit 4:2:0 payload with the same matrix: no needless
                # YUV -> RGB -> YUV round trip.
                frame.yuv8_output = True
                frame.yuv8_matrix = matrix8
                if hasattr(frame, "_bytes_need_yuv8"):
                    frame._bytes_need_yuv8 = False
                return frame
            # Layout/depth/range/matrix mismatch: decode the planar payload and let the
            # packer emit the writer's yuv420p pipe (raw 4:2:2/4:4:4 bytes would tear it).
            # Prefer the tensor path; on a torch-less backend (no _torch_utils) fall back to
            # Frame's pure-NumPy planar decode and the torch-free host packer.
            try:
                tensor = frame.get_frame_tensor()
            except Exception:
                get_np = getattr(frame, "get_frame_np", None)
                if not callable(get_np):
                    raise
                rgb = get_np()
                payload = rgb if isinstance(rgb, (bytes, bytearray)) else rgb.tobytes()
                frame.set_frame_bytes(bytes(payload))
                frame.yuv_input = None
                frame.yuv10_input = False
            else:
                frame.set_frame_tensor(tensor)
        # Mark only: bytes/numpy-only frames are packed by the torch-free host packer at
        # get_frame_bytes(), and tensor frames already have their GPU packer. Forcing
        # get_frame_tensor() here used to box every payload into a tensor (and required torch).
        frame.yuv8_output = True
        frame.yuv8_matrix = matrix8
    return frame


def resolve_output_pixel_format(requested: str | None, high_bitdepth: bool,
                                interpolating: bool = False) -> str:
    """Output pixel format when the caller did not choose one.

    A 10-bit source keeps its depth. That used to be a speed trade ("10-bit costs 2x NVENC"),
    and it was not: the encoder costs 1.47x (9.4 against 6.4 ms/frame at 2160p), and the 2x
    was swscale, inserted because the colour tags were declared on the *output* side - see
    `FFmpegWrite._color_tags`. With the tags on the input side the same 94-frame 2160p render
    takes 4.67 s at 10-bit against 4.64 s at 8-bit, so the ~6 dB are free.
    An explicit request always wins. Interpolation no longer forces 8-bit: the torch/TensorRT
    interpolators work on float tensors and their synthetic frames go through the same
    10-bit packer as the upscaler, while the byte-based ncnn interpolator is kept out of the
    deep path by `Render` itself. `interpolating` stays in the signature for callers.
    """
    if requested:
        return requested
    return "yuv420p10le" if high_bitdepth else "yuv420p"


#: The four ffmpeg output options that describe the encoded stream, and the attribute each is read from.
OUTPUT_COLOUR_OPTIONS = (
    ("-colorspace", "color_space"),
    ("-color_primaries", "color_primaries"),
    ("-color_trc", "color_transfer"),
    ("-color_range", "color_range"),
)

#: Transfers that mean HDR, mirroring `src/media/video_probe.py` (the backend cannot import the GUI module).
from ..utils.color_signal import HDR_TRANSFERS as _HDR_TRANSFERS

#: The rule itself lives in `backend/rve_backend/utils/color_signal.py`; this module only used to restate it.


#: The output description a renderer falls back to when the source declares nothing. HDR appears here only when the
#: caller asked for the HDR pipeline, which is a signal decision made from the probe (`hdr_mode_wanted`).
SDR_OUTPUT_COLOUR = {"-colorspace": "bt709", "-color_primaries": "bt709",
                     "-color_trc": "bt709", "-color_range": "tv"}
HDR_OUTPUT_COLOUR = {"-colorspace": "bt2020nc", "-color_primaries": "bt2020",
                     "-color_trc": "smpte2084", "-color_range": "tv"}


from ..utils.color_signal import is_hdr_signal  # noqa: E402  (re-exported for the callers here)


def option_value(encoder_line: str | None, option: str) -> str | None:
    """The value `encoder_line` gives `option`, in either `-opt value` or `-opt=value` spelling."""
    tokens = (encoder_line or "").split()
    for index, token in enumerate(tokens):
        if token == option and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(option + "="):
            return token.split("=", 1)[1]
    return None


def named_colour_options(encoder_line: str | None) -> dict[str, str]:
    """The colour options the encoder line already names, keyed by the ffmpeg option."""
    named = {}
    for option, _attribute in OUTPUT_COLOUR_OPTIONS:
        value = option_value(encoder_line, option)
        if value is not None:
            named[option] = value
    return named


def source_colour_description(color_space, color_primaries, color_transfer, color_range,
                              hdr_mode: bool) -> dict[str, str]:
    """The colour description the OUTPUT must carry: the source's own tags, else the pipeline defaults.

    This is the write-side half of the rule `src/video_probe.hdr_mode_wanted` states for the pipeline: the tags
    describe the PIXELS, so they come from the source; a flag or a hard-coded encoder string cannot describe them.
    An untouched source (`None` from the probe) is not "bt709": it is undeclared, and only then do the defaults
    apply - bt709 for SDR, bt2020/PQ for a render the caller has already classified as HDR.
    """
    declared = {}
    for option, value in (("-colorspace", color_space), ("-color_primaries", color_primaries),
                          ("-color_trc", color_transfer), ("-color_range", color_range)):
        text = str(value or "").strip()
        if text:
            declared[option] = text
    transfer = declared.get("-color_trc", "").lower()
    primaries = declared.get("-color_primaries", "").lower()
    # PQ/HLG with bt2020 primaries is the signal. A missing primaries field beside PQ is still an HDR delivery
    # (every real PQ stream is bt2020), but a declared bt709 beside PQ is a contradiction we do not "fix" here.
    signal = transfer in _HDR_TRANSFERS and (not primaries or primaries.startswith("bt2020"))
    # The range says nothing about HDR (`tv` is the default of most SDR files), so only the three description
    # fields decide whether the source "declared" itself. An SDR description wins even over a stale HDR flag.
    described = any(declared.get(option) for option in ("-colorspace", "-color_primaries", "-color_trc"))
    hdr_description = signal or (bool(hdr_mode) and not described)
    defaults = HDR_OUTPUT_COLOUR if hdr_description else SDR_OUTPUT_COLOUR
    return {option: declared.get(option) or default for option, default in defaults.items()}


def resolve_output_colour_args(source: dict[str, str], named: dict[str, str],
                               source_is_hdr: bool) -> tuple[list[str], str | None]:
    """The output colour options this command still needs, and the ONE log line a disagreement earns.

    A tag the encoder line already names is left alone when it agrees (no duplicate flag). When it disagrees the
    SOURCE wins for a real HDR signal - a bt709 label on PQ/bt2020 pixels is the mislabelled-HDR class of bug - and
    the line wins for SDR, because the line is a deliberate user decision; either way the cost is named once:
    after the input, ffmpeg treats the output tag as a conversion request and pays it on the CPU every frame.
    """
    args: list[str] = []
    disagreements: list[tuple[str, str, str]] = []
    for option, value in source.items():
        line_value = named.get(option)
        if line_value is None:
            args += [option, value]
            continue
        if line_value.strip().lower() == value.lower():
            continue
        disagreements.append((option, line_value, value))
        if source_is_hdr:
            args += [option, value]
    if not disagreements:
        return args, None
    line_text = ", ".join(f"{option} {value}" for option, value, _source in disagreements)
    source_text = ", ".join(f"{option} {source}" for option, _line, source in disagreements)
    if source_is_hdr:
        notice = (f"colour tags: the source is HDR ({source_text}) but the encoder line says {line_text}; "
                  f"the source wins - a bt709/SDR label on PQ/HLG pixels misdescribes the file")
    else:
        notice = (f"colour tags: the encoder line overrides the source ({line_text} against {source_text}); "
                  f"ffmpeg inserts a CPU colour conversion for every frame")
    return args, notice


class FFmpegWrite(WriteBuffer):
    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        width: int,
        height: int,
        start_time: float,
        end_time: float,
        fps: float,
        crf: str,
        audio_bitrate: str,
        pixelFormat: str,
        overwrite: bool,
        custom_encoder: str,
        benchmark: bool,
        slowmo_mode: bool,
        upscaleTimes: int,
        interpolateFactor:int,
        ceilInterpolateFactor: int,
        video_encoder: EncoderSettings,
        audio_encoder: EncoderSettings,
        subtitle_encoder: EncoderSettings,
        hdr_mode: bool,
        mpv_output: bool,
        merge_subtitles: bool,
        high_bitdepth: bool | None = None,
        pipe_input_pixel_format: str | None = None,
        color_space: str = None,
        color_primaries: str = None,
        color_transfer: str = None,
        color_range: str = None,
        ffmpeg_path: str = "./bin/ffmpeg",
        ffmpeg_log_file: str = "ffmpeg_log.txt",
        preview: bool = False,
    ):
        self.inputFile = inputFile
        self.outputFile = outputFile
        if self.outputFile:
            self.outputFileExtension = os.path.split(self.outputFile)[-1].split(".")[-1]
        self.width = width
        self.height = height
        self.start_time = start_time
        self.end_time = end_time
        self.outputWidth = width * upscaleTimes
        self.outputHeight = height * upscaleTimes
        self.fps = fps
        self.crf = crf
        self.audio_bitrate = audio_bitrate
        self.pixelFormat = pixelFormat
        self.overwrite = overwrite
        self.custom_encoder = custom_encoder
        self.benchmark = benchmark
        self.slowmo_mode = slowmo_mode
        self.upscaleTimes = upscaleTimes
        self.interpolateFactor = interpolateFactor
        self.ceilInterpolateFactor = ceilInterpolateFactor
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.subtitle_encoder = subtitle_encoder
        self.mpv_output = mpv_output
        self.hdr_mode = hdr_mode
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        self.pipe_input_pixel_format = pipe_input_pixel_format
        self.merge_subtitles = merge_subtitles
        self.writeQueue = queue.Queue(maxsize=25)
        # Where the frame time actually goes on the writer side. `write_ms` is the part where
        # the pipe blocks us (ffmpeg draining); `wait_ms` is the writer idling because the
        # render loop has not produced anything. Comparing their sums against the render
        # loop's own total answers "is the encoder serialized behind the model?" without
        # guessing from a wall-clock difference that also contains startup and flush.
        self.write_stats = {"frames": 0, "bytes": 0, "write_ms": 0.0, "wait_ms": 0.0,
                            "max_write_ms": 0.0, "queue_max": 0}
        self.framesRendered: int = 1
        self.writeProcess = None
        self.color_space = color_space
        self.color_primaries = color_primaries
        self.color_transfer = color_transfer
        self.color_range = color_range
        self.ffmpeg_path = ffmpeg_path
        self.ffmpeg_log_file = ffmpeg_log_file
        # A preview render must be readable while it is still being written (fragmented mp4); an export must
        # not be (it keeps `+faststart`). Explicit, never inferred from the output path or its name.
        self.preview = preview
        self.outputFPS = (
            (self.fps * self.interpolateFactor)
            if not self.slowmo_mode
            else self.fps
        )
        self.ffmpeg_log = open(self.ffmpeg_log_file, "w", encoding='utf-8')
        try:
            command = self.command()
            log("\nFFMPEG WRITE COMMAND: " + str(command) + "\n")
            self.writeProcess = subprocess_popen_without_terminal(
                command,
                stdin=subprocess.PIPE,
                stderr=self.ffmpeg_log,
                stdout=subprocess.PIPE if self.mpv_output else self.ffmpeg_log,
                text=True,
                universal_newlines=True,
            )
        except Exception as e:
            self.onErroredExit()



    def _pipe_input_pixel_format(self) -> str:
        """What the raw pipe carries from the renderer to ffmpeg.

        This MUST be what the renderer packed, not what the encoder would prefer. It used to
        be derived from the encoder tag ("NVENC wants P010"), while the packer emits planar
        `yuv420p10le` unless `RVE_P010` is set - so every 10-bit source rendered with NVENC fed
        ffmpeg planar samples labelled P010 and came out at 12.7 dB against the reference.
        A format disagreement here cannot fail loudly: both are 16-bit words at 3 bytes/pixel.
        """
        forced = os.environ.get("RVE_PIPE")
        if forced:
            # Diagnostic only: the A/B of the pipe formats has to run on one build, or the comparison measures the code
            # as much as the pipe (`RVE_PIPE=rgb48le` is the old 6-bytes-per-pixel path).
            return forced
        if self.high_bitdepth:
            # HDR included: the packer converts with the source's matrix, so the pipe no longer carries rgb48le
            # (6 bytes/px) for ffmpeg to convert on the CPU.
            return self.pipe_input_pixel_format or "yuv420p10le"
        if not self.high_bitdepth and str(self.pipe_input_pixel_format or "").strip().lower() in {
            "yuv420p", "yuv422p", "yuv444p",
        }:
            # 8-bit planar pipe (RVE_YUV8): what the renderer packed, 1.5-3 bytes/pixel by layout.
            return str(self.pipe_input_pixel_format).strip().lower()
        return "rgb24"

    def _color_tags(self) -> list[str]:
        """The colour description of the raw pipe, for the INPUT side of ffmpeg.

        These are input options, not output options, and that is not cosmetic: `-colorspace`
        placed after the input tells ffmpeg the *output* must be that space, so it inserts a
        swscale matrix conversion of every frame - measured 79.0 ms/frame against 16.6 ms/frame
        for the same stream at 2880x2160 10-bit (a 4.8x tax for a metadata declaration, and the
        real explanation of what looked like "10-bit output costs 2x NVENC": NVENC itself is
        9.4 against 6.4 ms/frame). On the input side the same tags produce the same container
        tags and no conversion at all.

        One matrix for every pipe: the SOURCE's, or bt709 when the source declares nothing. The old code returned
        nothing at all under `hdr_mode`, which left an RGB pipe to swscale's default matrix - measured bt601 against a
        bt709 source: -6.4 levels of green on saturated content, and only there (2026-11-23, 1440x1080, 24 frames).
        """
        pipe = self._pipe_input_pixel_format()
        args: list[str] = []
        if self.color_space:
            args += ["-colorspace", self.color_space]
        if self.color_range:
            # The packed YUV packers always emit limited-range samples. A full-range source
            # tag must not relabel them as pc (or ffmpeg would see a range mismatch).
            from ..utils.yuv_intake import range_name

            tag_range = self.color_range
            if _is_yuv_pipe(pipe) and range_name(self.color_range) == "pc":
                tag_range = "tv"
                log("colour tags: packed YUV pipe carries limited-range samples; "
                    f"using -color_range tv despite source tag {self.color_range!r}")
            args += ["-color_range", tag_range]
        if self.color_primaries:
            args += ["-color_primaries", self.color_primaries]
        if self.color_transfer:
            args += ["-color_trc", self.color_transfer]
        if _is_yuv_pipe(pipe) or pipe in ("rgb48le", "rgb24"):
            if not self.color_space:
                args += ["-colorspace", "bt2020nc" if self.hdr_mode else "bt709"]
            if not self.color_range:
                args += ["-color_range", "tv"]
        return args

    def _color_convert_args(self) -> list[str]:
        """RGB pipe -> YUV with an explicit matrix.

        When ffmpeg converts RGB rawvideo to YUV it picks its own default matrix (bt601),
        which shifts chroma on a bt709/bt2020 source - measured |dU| ~6.6 levels on a
        bt709 clip. Passing the source's own matrix/range removes that shift entirely.

        Only the RGB pipe needs a filter here; a YUV pipe is described by `_color_tags()` on the
        input side and must not be touched again. P010 used to fall through to this branch and got
        `scale=in_range=pc:...`: a full-range reinterpretation of a limited-range stream, which is
        what cost that pipe 31 dB against the planar reference (ledger C4).
        """
        if self.hdr_mode or self.custom_encoder is not None:
            return []
        if _is_yuv_pipe(self._pipe_input_pixel_format()):
            return []
        cs = self.color_space or "bt709"
        rng = self.color_range or "tv"
        args = ["-vf", f"scale=in_range=pc:out_color_matrix={cs}:out_range={rng}"]
        return args

    # -- the OUTPUT description ---------------------------------------------------------------------

    def _source_colour_tags(self) -> dict[str, str]:
        """What the encoded stream is, taken from the SOURCE probe (see `source_colour_description`).

        A packed YUV pipe is limited-range regardless of a full-range source declaration, so
        the output description follows the pixels actually fed to the encoder.
        """
        from ..utils.yuv_intake import range_name

        source_range = self.color_range
        if _is_yuv_pipe(self._pipe_input_pixel_format()) and range_name(source_range) == "pc":
            source_range = "tv"
        return source_colour_description(
            self.color_space, self.color_primaries, self.color_transfer, source_range,
            bool(self.hdr_mode),
        )

    def _source_is_hdr(self) -> bool:
        return is_hdr_signal(self.color_transfer, self.color_primaries)

    def _output_colour_args(self, skip: tuple[str, ...] = ()) -> list[str]:
        """Colour tags for the OUTPUT side, and one log line when the encoder line disagrees with the source.

        These are output options on purpose: the container's tags come from the encoder's stream, and a raw pipe
        cannot carry them itself. When the value equals the pipe's input tag ffmpeg sees no conversion to insert -
        the filter appears only when the two disagree (measured 2026-12-08: a `-colorspace` after `-i` that
        conflicts with the input added `auto_scale_0`, 79.0 against 16.6 ms/frame at 2880x2160 10-bit).

        `skip` names options this branch has already emitted itself (the prores full-range declaration).
        """
        source = {option: value for option, value in self._source_colour_tags().items() if option not in skip}
        args, notice = resolve_output_colour_args(
            source, named_colour_options(self.custom_encoder), self._source_is_hdr())
        if notice:
            log(notice)
        return args

    def _output_pixel_format(self) -> str:
        """The encoder's `-pix_fmt`, derived from the source DEPTH when the encoder line names none.

        A 10-bit source with no explicit pixel format used to reach the encoder's own default (8-bit). The
        delivery follows the source depth, the same fact `RenderVideo` uses to keep the pipe at 16 bit; an
        explicit `-pix_fmt` in the encoder line is a user request and is never overridden.
        """
        fmt = str(self.pixelFormat or "").strip()
        if not self.high_bitdepth:
            return fmt or "yuv420p"
        if fmt in ("", "yuv420p", "yuv422p", "yuv444p"):
            return {"yuv422p": "yuv422p10le", "yuv444p": "yuv444p10le"}.get(fmt, "yuv420p10le")
        return fmt

    def _output_pixel_format_args(self) -> list[str]:
        """`-pix_fmt` for the encoder, omitted when the encoder line already names one."""
        if option_value(self.custom_encoder, "-pix_fmt") is not None:
            return []
        return ["-pix_fmt", self._output_pixel_format()]



    def command(self):
        if self.mpv_output:
            command = [
                f"{self.ffmpeg_path}",
                "-loglevel",
                "error",
                "-framerate",
                f"{self.outputFPS}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.outputWidth}x{self.outputHeight}",
                "-i",
                "-",
                "-r",
                f"{self.outputFPS}",
                "-f",
                "matroska",
                "-b:v",
                "15000k",
                "-crf",
                "0",
                *self._color_convert_args(),
                "-af",
                audio_trim_filter(self.start_time, self.end_time),

            ]
            
            
            if self.hdr_mode:

                # override pixel format
                pxfmtdict = {
                    "yuv420p": "yuv420p10le",
                    "yuv422": "yuv422p10le",
                    "yuv444": "yuv444p10le",
                }

                if self.pixelFormat in pxfmtdict:
                    self.pixelFormat = pxfmtdict[self.pixelFormat]
                
                command += [
                    "-pix_fmt",
                    self.pixelFormat,
                ]
                
            command += [
                "-",
            ]
            return command


        if not self.benchmark:
            # maybe i can split this so i can just use ffmpeg normally like with vspipe
            command = [
                f"{self.ffmpeg_path}",
                "-loglevel",
                "error",
            ]

            if self.custom_encoder is None:
                pre_in_set = self.video_encoder.getPreInputSettings()
                if pre_in_set is not None:
                    command += pre_in_set.split()

            command += [
                "-framerate",
                f"{self.outputFPS}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.outputWidth}x{self.outputHeight}",
                "-i",
                "-",
                "-r",
                f"{self.outputFPS}",
            ]

            if not self.slowmo_mode:
                command += [
                    # Input 1: original file for audio/subtitles.
                    # Put timestamp hygiene flags *before* the input they apply to.
                    "-fflags",
                    "+genpts",
                ]
                # The same segment bound on the audio input. `-af atrim` cannot do this job on the shipped path:
                # the audio is usually COPIED (`-c:a copy`), and a filter does not apply to a copied stream - a
                # 3-second segment render came out 6:25 long, with the source's remaining audio after the last
                # video frame. Bounding the input works for copy and for re-encode alike.
                command += segment_args(self.start_time, self.end_time)
                command += [
                    "-i",
                    f"{self.inputFile}",
                    "-map",
                    "0:v",  # Map video stream from input 0
                    "-map",
                    "1:a?",
                    "-map",
                    "1:s?",
                ]

                # Output timestamp/interleave hygiene.
                command += [
                    "-avoid_negative_ts",
                    "make_zero",
                    "-max_interleave_delta",
                    "0",
                    "-muxpreload",
                    "0",
                    "-muxdelay",
                    "0",
                ]

                

            if self.custom_encoder is not None:

                for i in self.custom_encoder.split():
                    command.append(i)
                # The line names the encoder, not the stream: whatever it does not say is read from the source.
                command += self._output_colour_args()
                command += self._output_pixel_format_args() + self._output_metadata_bsf_args(self.custom_encoder)
            else:
                if not self.audio_encoder.getPresetTag() == "copy_audio":
                    command += [
                        "-b:a",
                        self.audio_bitrate,
                    ]
                command += self.video_encoder.getPostInputSettings().split()
                # NVENC defaults to p4; p1 is ~36% faster at a slightly worse quality/bit
                # (measured 3.46x -> 4.71x realtime at 2880x2160 10-bit). The encoder is on the
                # critical path again once the model and the gate are in place, so this is
                # worth ~8% of the frame. Override with RVE_NVENC_PRESET=p4/p7.
                try:
                    _tag = self.video_encoder.getPresetTag()
                except Exception:
                    _tag = ""
                if _tag in ("x265_nvenc", "x264_nvenc", "av1_nvenc"):
                    command += ["-preset", os.environ.get("RVE_NVENC_PRESET", "p1")]
                command += [self.video_encoder.getQualityControlMode(), str(self.crf)]
                command += self.audio_encoder.getPostInputSettings().split()
                command += self.subtitle_encoder.getPostInputSettings().split()

                already_declared: set[str] = set()
                if self.hdr_mode:
                    
                    # override pixel format
                    pxfmtdict = {
                        "yuv420p": "yuv420p10le",
                        "yuv422": "yuv422p10le",
                        "yuv444": "yuv444p10le",
                    }

                    if self.pixelFormat in pxfmtdict:
                        self.pixelFormat = pxfmtdict[self.pixelFormat]

                    if self.video_encoder.getPresetTag() == "libx265" or self.video_encoder.getPresetTag() == "x265_nvenc":
                        # The encoder's own SEI, built from the SOURCE's description: a hard-coded bt2020/PQ
                        # string mislabels an HLG stream and contradicts an SDR source carried by a stale flag.
                        tags = self._source_colour_tags()
                        command += [
                            "-x265-params",
                            (f"hdr-opt=1:colorprim={tags['-color_primaries']}"
                             f":transfer={tags['-color_trc']}:colormatrix={tags['-colorspace']}"),
                        ]
                    elif self.video_encoder.getPresetTag() == "prores":
                        command += [
                            "-profile:v",
                            "4",
                            "-vendor",
                            "ap10",
                            "-color_range",
                            "full",
                        ]
                        already_declared.add("-color_range")

                command += self._color_convert_args()
                command += self._output_colour_args(skip=tuple(already_declared)) + self._output_metadata_bsf_args(self.video_encoder.getPostInputSettings())
                command += [
                    "-pix_fmt",
                    self._output_pixel_format(),

                ]

            # Streamability, for both encoder branches - a preview is a file that is READ while it is written, and
            # this used to sit inside the `else` above: a custom `-c:v` line, which is this app's default
            # (`encoder_command` in settings), skipped all of it. The preview then wrote a plain matroska with the
            # encoder's default GOP and 5 s clusters, and the tail reader had nothing to show until the file closed
            # (measured 2026-11-23: the pane stayed on the thumbnail for a whole 12 s preview while the code that
            # should have prevented it never ran).
            #
            # An EXPORT's command line stays exactly as it was: the flag is added there only by the branch that always
            # added it, so a user's own `-c:v` line is never joined by a faststart rewrite it did not ask for.
            if self.preview or self.custom_encoder is None:
                # MP4/MOV: an export moves the moov atom to the front; a preview fragments instead so the written part
                # is a readable stream while the file is still growing (see resolve_movflags).
                movflags = resolve_movflags(
                    self.outputFile, getattr(self, "outputFileExtension", None), self.preview)
                if movflags:
                    command += ["-movflags", *movflags]
            # Matroska holds a cluster until it has ~5 s of content by default, so a file being written grows in 5 s
            # steps: the pane that follows it moves like a slideshow, and its first picture waits for the first
            # cluster. 250 ms of content costs a few hundred bytes per cluster and keeps the file fully seekable.
            # This is not a preview-only flag any more: a plain render is followed too, and an export that a user can
            # watch benefits from the same granularity (2026-11-24, the video disappeared).
            if str(getattr(self, "outputFileExtension", "") or "").lower() in ("mkv", "mka", "mks", "webm"):
                # 100 ms, measured: at 720p/24 fps fed at 1x the last PTS ffprobe can read on the growing file trails
                # the frames fed by 0.167 s with a 100 ms cluster against 0.292 s at 250 ms (and 0.167 s is the floor -
                # 50 and 20 ms measure the same, and the encoder's own delay is below it: `-zerolatency` changes
                # nothing). A cluster header is a few dozen bytes, so this costs well under a megabyte over a long
                # render and buys the pane a file whose edge is twice as close.
                command += ["-cluster_time_limit", "100"]
                # THE PANE READS THIS FILE WHILE IT IS WRITTEN, and ffmpeg's own output buffer delays that read.
                # Measured 2026-12-08 with the writer's flags, NVENC and the 250 ms cluster: the last PTS ffprobe can
                # read on the growing file trails the frames fed by 0.54-1.04 s; with `-flush_packets 1` it is
                # 0.17-0.42 s. That delay is what the preview tail meets as "no new frames" every second - six late
                # frames in a row then stop the pane (MAX_LATE_STREAK). ffmpeg's OTHER buffering is already off above
                # (`-max_interleave_delta 0`, `-muxpreload 0`, `-muxdelay 0`); this is the I/O buffer's flush.
                command += ["-flush_packets", "1"]
            # A SHORT GOP (~one second of output frames) on EVERY render, export included. The pane and any player
            # seek this file from its keyframes: with the encoder's default 250-frame GOP a seek cost 480 ms mean /
            # 932 ms p95 on a 4K clip, and `+frag_keyframe` handed the tail reader a fragment only once per ~8 s.
            # Measured cost (2026-12-13, 4K, CRF 20, x265): +2.9 % bytes for a 1 s GOP against the 250-frame default -
            # cheap for a file people scrub. `-g` is AVCodecContext's gop_size, generic for every encoder here.
            # A user's own `-c:v` line that already names `-g` wins: never add a second one behind its back.
            if not declares_gop(getattr(self, "custom_encoder", None)):
                command += ["-g", str(max(1, int(round(float(self.outputFPS or 30)))))]

            # CPU-encoder thread budget: `RVE_ENCODER_THREADS` (propagated by the render controller's
            # `backend_environment()`) caps software video encoders. Hardware encoders manage their own queues
            # and get nothing; an unset/0/invalid value leaves the command byte-identical, and a user's own
            # `-threads`/`threads=` setting is respected (never duplicated).
            encoder = video_encoder_in_command(command)
            if encoder is None and self.custom_encoder is None:
                try:
                    encoder = self.video_encoder.getPresetTag()
                except Exception:
                    encoder = None
            budget = encoder_thread_budget()
            if (budget is not None and encoder and str(encoder).lower() != "copy"
                    and not is_hardware_encoder(encoder)
                    and not declares_encoder_threads(command)):
                command += ["-threads", str(budget)]

            if str(self.outputFile) == "null":
                # Fixed-cost measurement path: rawvideo encoding is a memcpy and the null muxer
                # discards the packets, so the wall measures read + gate + inference only. Without
                # it the encoder's cost depends on the content's entropy, which is what made a
                # quantised output look 1.55x faster when the engine was not.
                command += ["-c:v", "rawvideo", "-f", "null", "-"]
            else:
                command +=[
                    f"{self.outputFile}",
                ]

            if self.overwrite:
                command.append("-y")

            if self.slowmo_mode:
                log("Slowmo mode enabled, will not merge audio or subtitles.")

        else: # Benchmark mode

            command = [
                f"{self.ffmpeg_path}",
                "-hide_banner",
                "-loglevel",
                "error",
                "-stats",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-video_size",
                f"{self.width * self.upscaleTimes}x{self.upscaleTimes * self.height}",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-r",
                str(self.outputFPS),
                "-i",
                "-",
                "-benchmark",
                "-f",
                "null",
                "-",
            ]

        
        return command

    def get_num_frames_rendered(self):
        return self.framesRendered

    def put_frame_in_write_queue(self, frame):
        
        self.writeQueue.put(frame)

    def write_out_frames(self):
        self.startTime = time.time()
        started_at = time.time()

        exit_code: int = 0
        try:
            while True:
                _t_wait = time.perf_counter()
                frame = self.writeQueue.get()
                _wait_ms = (time.perf_counter() - _t_wait) * 1000.0
                if frame is None:
                    break
                
                # A pooled-output item is the Frame itself (its payload is a live view on a
                # pinned host slot); plain bytes still go through unchanged.
                payload = frame.get_frame_bytes() if hasattr(frame, "get_frame_bytes") else frame
                # a payload copied on the side stream is only readable once its event has fired
                _ev = getattr(frame, "_payload_event", None)
                if _ev is not None:
                    _ev.synchronize()
                _t_write = time.perf_counter()
                self.writeProcess.stdin.buffer.write(payload)
                _write_ms = (time.perf_counter() - _t_write) * 1000.0
                if hasattr(frame, "release_payload"):
                    # the bytes are in the pipe's own buffer now: the slot may be rewritten
                    frame.release_payload()

                st = self.write_stats
                st["frames"] += 1
                st["bytes"] += (getattr(payload, "nbytes", None)
                                or (len(payload) if payload is not None else 0))
                st["write_ms"] += _write_ms
                st["wait_ms"] += _wait_ms
                st["max_write_ms"] = max(st["max_write_ms"], _write_ms)
                try:
                    st["queue_max"] = max(st["queue_max"], self.writeQueue.qsize())
                except Exception:
                    pass

            self.writeProcess.stdin.close()
            self.writeProcess.wait()
            exit_code = self.writeProcess.returncode

            renderTime = time.time() - self.startTime
            log(f"\nTime to complete render: {round(renderTime, 2)}")
            st = self.write_stats
            n = st["frames"] or 1
            log(f"writer: {st['frames']} frames, write {st['write_ms']/n:.2f} ms/frame "
                f"(max {st['max_write_ms']:.1f}), wait for frames "
                f"{st['wait_ms']/n:.2f} ms/frame, {st['bytes']/1e6:.0f} MB total, "
                f"busy {st['write_ms']/1000.0:.2f} s of {time.time()-started_at:.2f} s, "
                f"queue max {st['queue_max']}")
            
        except Exception as e:
            log(str(e))
            self.onErroredExit()

        if exit_code != 0:
            self.onErroredExit()
            return
        
        

    def onErroredExit(self):
        log("FFmpeg failed to render the video.")
        try:
            with open(self.ffmpeg_log_file, "r") as f:
                log("FULL FFMPEG LOG:")
                for line in f.readlines():
                    log(line)

            with open(self.ffmpeg_log_file, "r") as f:
                for line in f.readlines():
                    if f"[{self.outputFileExtension}" in line:
                        log(line)

            if self.video_encoder.getPresetTag() == "x264_vulkan":
                log("Vulkan encode failed, try restarting the render.")
                log(
                    "Make sure you have the latest drivers installed and your GPU supports vulkan encoding."
                )
        except Exception as e:
            print("Failed to read FFmpeg log file.")
            print(str(e))

        time.sleep(1)
        os._exit(1)

    def __del__(self):
        self.ffmpeg_log.close()

    def _output_metadata_bsf_args(self, encoder_line: str | None) -> list[str]:
        """`-bsf:v` stamping the SOURCE colour description into the encoded stream's VUI.

        The raw pipe cannot carry the container tags and the NVENC encoders write only the matrix
        from the `-color_*` options (measured 2026-12-09). This writes all three codes - the same
        description `_output_colour_args` resolves from the source - into the bitstream itself. A
        `-bsf:v` already in the encoder line belongs to the user: it is respected, not doubled.
        """
        if names_bitstream_filter(encoder_line):
            return []
        bsf = metadata_bsf_name(encoder_line)
        if bsf is None:
            return []
        tags = self._source_colour_tags()
        parts = []
        for option, key in (("-color_primaries", "colour_primaries"),
                            ("-color_trc", "transfer_characteristics"),
                            ("-colorspace", "matrix_coefficients")):
            code = colour_tag_code(option, tags[option])
            if code is not None:
                parts.append(f"{key}={code}")
        return ["-bsf:v", f"{bsf}={':'.join(parts)}"] if parts else []


#: Stream-VUI integer codes for the colour names the output options use. The metadata bsfs
#: (`hevc_metadata`, `h264_metadata`) take codes, not ffmpeg's option values.
_COLOUR_TAG_CODES = {
    "-colorspace": {"bt709": 1, "bt2020nc": 9},
    "-color_primaries": {"bt709": 1, "bt2020": 9},
    "-color_trc": {"bt709": 1, "smpte2084": 16, "arib-std-b67": 18},
}


def colour_tag_code(option: str, value: str | None) -> int | None:
    """One translation from an ffmpeg colour tag value to its VUI integer code.

    A raw pipe carries no container tags, and hevc_nvenc/h264_nvenc write only the matrix into the
    stream VUI (measured 2026-12-09: `yuv420p10le(tv, bt709/unknown/unknown)` despite the write
    command naming `-color_primaries bt709 -color_trc bt709`). The bsfs need codes while
    `_output_colour_args` needs the names; this single lookup keeps the two from drifting apart.
    """
    return _COLOUR_TAG_CODES.get(option, {}).get(str(value or "").strip().lower())


def names_bitstream_filter(encoder_line: str | None) -> bool:
    """True when a custom encoder line already names `-bsf:v`, in either spelling."""
    tokens = (encoder_line or "").split()
    return any(token == "-bsf:v" or token.startswith("-bsf:v=") for token in tokens)


def metadata_bsf_name(encoder_line: str | None) -> str | None:
    """The encoder's metadata bsf, or None when the codec has none on this write path."""
    text = str(encoder_line or "").lower()
    if "hevc" in text or "265" in text:
        return "hevc_metadata"
    if "h264" in text or "264" in text:
        return "h264_metadata"
    return None
