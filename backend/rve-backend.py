import os
import argparse
import sys
import threading
import time
from rve_backend.version import __version__


def parse_size(text: str | None) -> tuple[int, int] | None:
    """`WxH` -> `(width, height)`; None stays None (no box was asked for).

    The pane sends its box as one token because argparse has no tuple type; a bad token is refused at
    parse time with the value in the message instead of reaching the renderer as a string it would have
    to guess about.
    """
    if text in (None, ""):
        return None
    try:
        width, height = (int(part) for part in str(text).lower().split("x"))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"expected WxH (e.g. 640x360), got {text!r}")
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive WxH, got {text!r}")
    return width, height


class HandleApplication:
    def __init__(self):
        self.args = self.handleArguments()
        if self.args.version:
            print(f"{__version__}")
            sys.exit(0)

        # Manifest runtime roots must be on sys.path before ANY backend runtime
        # import (torch/torchvision/torch_tensorrt/tensorrt), for both the
        # --list_backends probe and render/preview paths.
        self._activate_runtime_roots()

        if not self.args.list_backends:
            from rve_backend.utils.util import log
            """from pyinstrument import Profiler
            profiler = Profiler()
            profiler.start()"""
            self._bootstrap_trt_flavor()
            if self.args.ffmpeg_path == None:
                from rve_backend.utils.get_ffmpeg import download_ffmpeg
                self.ffmpeg_path = download_ffmpeg()
            else:
                self.ffmpeg_path = self.args.ffmpeg_path

            from rve_backend.utils.video_info import OpenCVInfo, print_video_info
            
            if self.args.print_video_info:
                video_info = OpenCVInfo(self.args.print_video_info, ffmpeg_path=self.ffmpeg_path)
                print_video_info(video_info)
                #profiler.stop()
                #print(profiler.output_text(unicode=True, color=True))
                sys.exit(0)

            if self.args.print_video_info_batch:
                # ONE interpreter for a whole folder, and a small POOL inside it. The GUI used to launch this process
                # per file (a cv2 + ffmpeg probe each), which is where picking a folder of 50 videos spent a minute on
                # the GUI thread. Two more costs were paid per file and are gone (measured 2026-12-09): the exact frame
                # count DEMUXES THE WHOLE FILE (`count_video_packets`) although a listing only needs a progress
                # denominator, and the files themselves were probed one after another while each waits on a process.
                from concurrent.futures import ThreadPoolExecutor
                import json as _json
                import os as _os

                def _one(path: str) -> dict:
                    record = {"path": path, "valid": False}
                    try:
                        info = OpenCVInfo(path, ffmpeg_path=self.ffmpeg_path)
                        width, height = info.get_width_x_height()
                        # ONE read for the count and ONE for the length, each naming the reading that answered (the
                        # order lives in `MediaCount.source_frame_count`). A folder row's `videoFrameCount` is the
                        # render's progress denominator, and it used to be re-derived here after the probe had
                        # already answered - a second answer to one question, and the reason a row could disagree
                        # with the pane (measured 2026-12-09).
                        count = info.frame_count()
                        frames = int(count)
                        # ONE rate, in both forms: `OpenCVInfo.get_fps()` reads the probe's stream line (it no
                        # longer asks OpenCV for a second opinion), and the ratio travels beside it so a consumer
                        # that does arithmetic does not multiply by the float.
                        fps_rational = info.get_fps_rational()
                        fps = float(info.get_fps() or 0.0)
                        length = info.source_duration()
                        record.update({
                            "valid": bool(frames > 1 and width > 0 and height > 0),
                            "width": int(width),
                            "height": int(height),
                            "fps": fps,
                            "fps_rational": list(fps_rational) if fps_rational else None,
                            "total_frames": frames,
                            "frame_count_measured": count.measured,
                            "duration": float(length),
                            "duration_measured": length.measured,
                            "codec": info.get_codec(),
                            "bitrate": info.get_bitrate(),
                            "color_space": info.get_color_space(),
                            "pixel_format": info.get_pixel_format(),
                            "is_hdr": bool(info.is_hdr()),
                            "bit_depth": info.get_bit_depth(),
                        })
                    except Exception as error:      # a broken file must not take the folder down with it
                        record["error"] = str(error)
                    return record

                # Four at a time: the work is a wait on ffmpeg/cv2, not arithmetic, and the records print as they land
                # so the folder's progress is real.
                from concurrent.futures import as_completed

                with ThreadPoolExecutor(max_workers=min(4, max(1, _os.cpu_count() or 1))) as pool:
                    futures = [pool.submit(_one, path) for path in self.args.print_video_info_batch]
                    # `as_completed`, not `map`: a record prints the moment ITS file is read, so the folder's progress
                    # tracks completion instead of the slowest file at the head of the list.
                    for future in as_completed(futures):
                        print(_json.dumps(future.result()), flush=True)
                sys.exit(0)
            else:
                video_info = OpenCVInfo(self.args.input, ffmpeg_path=self.ffmpeg_path)
                print_video_info(video_info)
                
            

            self.checkArguments()

            

            if not self.batchProcessing():
                buffer_str = "=" * len(str(sys.argv[0]))
                log(buffer_str, False)
                log("RVE Backend Version: " + __version__, False)
                log(buffer_str, False)
                log("CLI Arguments: ", False)
                log(str(sys.argv), False)
                log(buffer_str, False)
                self.renderVideo()

        else:
            self.listBackends()

    def _activate_runtime_roots(self):
        """Resolve and prepend the selected manifest runtime roots before imports.

        The channel root comes first on sys.path, then a TensorRT stack overlay
        when the startup pin/preflight resolves one.  With ``--runtime-channel``
        omitted the call preserves the legacy layout (no channel root) and only
        scrubs stale RVE roots.  A missing/invalid channel fails here with a
        structured stderr line and nonzero exit instead of silently falling back
        to shared site-packages.
        """
        from rve_backend.utils import runtime_roots

        channel = getattr(self.args, "runtime_channel", None)
        app_root = getattr(self.args, "cwd", None) or None
        try:
            stack_flavor = None
            if channel:
                stack_flavor = self._startup_stack_flavor(app_root)
            self.runtime_roots = runtime_roots.activate_roots(
                channel, stack_flavor=stack_flavor, app_root=app_root
            )
            return self.runtime_roots
        except (runtime_roots.RuntimeRootError, ValueError) as error:
            if channel:
                print(
                    f"ERROR: RVE runtime channel {channel!r} could not be activated: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)
            raise

    def _startup_stack_flavor(self, app_root):
        """Best-effort startup TensorRT stack pick (pure stdlib, no torch import).

        Deferred ``--preflight auto`` (both stacks installed) returns None so the
        model loader chooses the stack later via ``ensure_runtime_flavor`` while
        keeping the channel root first.  Legacy marker-less vendor roots also
        return None here and are handled by trt_flavor's compatibility path.
        """
        try:
            from rve_backend.pytorch.trt_flavor import (
                FLAVORS,
                FLAVOR_AUTO,
                TrtFlavorDecision,  # noqa: F401 - keep import surface explicit
                available_flavors,
                flavor_deferred,
                normalize_flavor,
                resolve_flavor,
            )
            from rve_backend.utils import runtime_roots

            pin = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
            installed = available_flavors(app_root)
            if pin in FLAVORS:
                candidate = pin if pin in installed else None
            else:
                backend = getattr(self.args, "backend", "pytorch")
                is_list = bool(getattr(self.args, "list_backends", False))
                if backend != "tensorrt" and not is_list:
                    return None
                preflight = getattr(self.args, "preflight", "auto")
                if flavor_deferred(preflight, app_root=app_root, env=os.environ):
                    return None
                decision = resolve_flavor(preflight=preflight, app_root=app_root, env=os.environ)
                candidate = decision.resolved if decision.resolved in installed else None
            if candidate is None:
                return None
            # Only pre-activate a manifest-marked stack; marker-less legacy vendor
            # roots are overlaid later by trt_flavor's compatibility path.
            runtime_roots.stack_root(candidate, app_root, require_marker=True)
            return candidate
        except Exception:
            return None

    def _bootstrap_trt_flavor(self):
        """Select one TensorRT vendor root before any torch_tensorrt/tensorrt import.

        The env pin (RVE_TRT_FLAVOR) wins; otherwise --preflight maps fast->rtx,
        best->standard, auto->conservative (standard when installed, else RTX). A pinned
        stack that is missing fails here with an actionable error instead of silently
        switching.
        """
        from rve_backend.pytorch.trt_flavor import (
            FLAVORS,
            FLAVOR_AUTO,
            FlavorUnavailableError,
            bootstrap_flavor,
            flavor_deferred,
            legacy_runtime_decision,
            normalize_flavor,
            set_active_decision,
        )
        import os as _os

        pin = normalize_flavor(_os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
        if self.args.backend != "tensorrt" and pin == FLAVOR_AUTO:
            return None
        preflight = getattr(self.args, "preflight", "auto")
        if flavor_deferred(preflight):
            # Both stacks are installed and --preflight auto needs the model arch, padded
            # shape, frame count and engine cache before it can choose a vendor root. The
            # model loader resolves and activates the chosen root before importing
            # torch_tensorrt/tensorrt; see UpscalePytorch._load / InterpolateRifeTorch._load.
            from rve_backend.utils.util import log as _log
            _log("TensorRT flavor: deferred for --preflight auto until model/frame estimate")
            return None
        try:
            return bootstrap_flavor(preflight=preflight)
        except FlavorUnavailableError as error:
            if pin in FLAVORS:
                raise
            # Legacy layout: tensorrt/torch_tensorrt installed directly in site-packages
            # (no <app>/vendor roots). BackendDetect already reports such a runtime, so
            # the backend must accept it too under auto/unpinned.
            legacy = legacy_runtime_decision()
            if legacy is not None:
                set_active_decision(legacy)
                from rve_backend.utils.util import log as _log
                _log(f"TensorRT flavor: {legacy.resolved} ({legacy.reason})")
                return legacy
            if self.args.backend == "tensorrt":
                raise
            return None

    def batchProcessing(self) -> bool:
        """
        Checks if the input is a text file. If so, it will start batch processing.
        """
        if os.path.splitext(self.args.input)[-1] == ".txt":
            with open(self.args.input, "r") as f:
                for line in f.readlines():  # iterate through each render
                    sys.argv[1:] = (
                        line.split()
                    )  # replace the line after the input file name
                    self.args = (
                        self.handleArguments()
                    )  # overwrite arguments based on the new sys.argv
                    self.renderVideo()
            return (
                True  # batch processing is being done, so no need to call renderVideo
            )
        else:
            return False

    def listBackends(self):
        from rve_backend.utils.backend_detect import (
            BackendDetect
        )
        half_prec_supp = False
        availableBackends = []
        printMSG = "RVE Backend Version: " + __version__ + "\n"
        backendDetect = BackendDetect()

        tensorrt_ver = backendDetect.get_tensorrt()
        tensorrt_flavor = (
            backendDetect.get_tensorrt_flavor()
            if hasattr(backendDetect, "get_tensorrt_flavor") else None
        )
        torch_tensorrt_ver = (
            backendDetect.get_torch_tensorrt()
            if hasattr(backendDetect, "get_torch_tensorrt") else None
        )
        trt_flavors = ()
        if hasattr(backendDetect, "get_available_tensorrt_flavors"):
            try:
                trt_flavors = tuple(backendDetect.get_available_tensorrt_flavors())
            except Exception:
                trt_flavors = ()
        pytorch_device, pytorch_version = backendDetect.pytorch_device, backendDetect.pytorch_version
        ncnn_ver = backendDetect.get_ncnn()

        if tensorrt_ver:
            """
            checks for tensorrt availability, and the current gpu works with it (if half precision is supported)
            Trt 10 only supports RTX 20 series and up.
            Half precision is only availaible on RTX 20 series and up
            """

            half_prec_supp = backendDetect.get_half_precision()
            if half_prec_supp:
                availableBackends.append("tensorrt")
                from rve_backend.utils.backend_detect import format_tensorrt_report_lines
                for _line in format_tensorrt_report_lines(
                    tensorrt_ver,
                    flavor=tensorrt_flavor,
                    torch_tensorrt_version=torch_tensorrt_ver,
                    flavors_available=trt_flavors,
                ):
                    printMSG += _line + "\n"
            else:
                printMSG += "ERROR: Cannot use tensorrt backend, as it is not supported on your current GPU"

        if pytorch_device:

            availableBackends.append(f"pytorch ({pytorch_device})")
            printMSG += f"PyTorch Version: {pytorch_version}\n"
            half_prec_supp = backendDetect.get_half_precision()
            pyTorchGpus = backendDetect.get_gpus_torch()
            for i, gpu in enumerate(pyTorchGpus):
                printMSG += f"PyTorch GPU {i}: {gpu}\n"

        if ncnn_ver:
            availableBackends.append("ncnn")
            ncnnGpus = backendDetect.get_gpus_ncnn()
            printMSG += f"NCNN Version: 20220729\n"
            from rife_ncnn_vulkan_python import Rife

            for i, gpu in enumerate(ncnnGpus):
                printMSG += f"NCNN GPU {i}: {gpu}\n"
       
        printMSG += f"Half precision support: {half_prec_supp}\n"
        printMSG += ("Available Backends: " + str(availableBackends))
        self.printMSG = printMSG
        print(printMSG)

    def renderVideo(self):
        
        from rve_backend.render_video import Render

        # W3: `--int8_calib_cache` carries the frontend's resolved app_paths.int8_calib_dir()
        # (or "0"/"off" when disabled); int8_body reads RVE_INT8_CALIB_CACHE in this process.
        if getattr(self.args, "int8_calib_cache", None) is not None:
            os.environ["RVE_INT8_CALIB_CACHE"] = self.args.int8_calib_cache

        Render(
            # model settings
            inputFile=self.args.input,
            outputFile=self.args.output,
            interpolateModel=self.args.interpolate_model,
            interpolateFactor=self.args.interpolate_factor,
            upscaleModel=self.args.upscale_model,
            extraRestorationModels=self.args.extra_restoration_models,
            sceneDetectModel=self.args.scene_detect_model,
            tile_size=self.args.tilesize,
            # backend settings
            device=self.args.device,
            backend=self.args.backend,
            precision=self.args.precision if self.args.device != "cpu" else "float32",
            pytorch_gpu_id=self.args.pytorch_gpu_id,
            ncnn_gpu_id=self.args.ncnn_gpu_id,
            cwd=self.args.cwd,
            # W3 service paths, resolved by src/app_paths.py on the frontend side
            gpu_profile_path=self.args.gpu_profile_path,
            ffmpeg_log_file=self.args.ffmpeg_log_file,
            mpv_log_file=self.args.mpv_log_file,
            # ffmpeg settings
            ffmpeg_path = self.ffmpeg_path,
            start_time=self.args.start_time,
            end_time=self.args.end_time,
            overwrite=self.args.overwrite,
            crf=self.args.crf,
            video_encoder_preset=self.args.video_encoder_preset,
            audio_encoder_preset=self.args.audio_encoder_preset,
            subtitle_encoder_preset=self.args.subtitle_encoder_preset,
            audio_bitrate=self.args.audio_bitrate,
            benchmark=self.args.benchmark,
            custom_encoder=self.args.custom_encoder,
            border_detect=self.args.border_detect,
            hdr_mode=self.args.hdr_mode,
            pixelFormat=self.args.video_pixel_format,
            merge_subtitles=self.args.merge_subtitles,
            # misc settings
            pause_shared_memory_id=self.args.pause_shared_memory_id,
            display_state_id=self.args.display_state_id,
            display_size=self.args.display_size,
            display_box_id=self.args.display_box_id,
            seek_state_id=self.args.seek_state_id,
            status_state_id=self.args.status_state_id,
            sceneDetectMethod=self.args.scene_detect_method,
            sceneDetectSensitivity=self.args.scene_detect_threshold,
            trt_optimization_level=self.args.tensorrt_opt_profile,
            trt_dynamic_shapes=self.args.tensorrt_dynamic_shapes,
            override_upscale_scale=self.args.override_upscale_scale,
            UHD_mode=self.args.UHD_mode,
            slomo_mode=self.args.slomo_mode,
            dynamic_scaled_optical_flow=self.args.dynamic_scaled_optical_flow,
            ensemble=self.args.ensemble,
            output_to_mpv=self.args.output_to_mpv,
            preview_render=self.args.preview_render,
            trt_timing_iters=self.args.trt_timing_iters,
            trt_streams=self.args.trt_streams,
            trt_tiling_level=self.args.trt_tiling_level,
            tile_reuse=("on" if self.args.tile_reuse else self.args.tile_reuse_mode),
            tile_reuse_size=self.args.tile_reuse_size,
            tile_reuse_threshold=self.args.tile_reuse_threshold,
            temporal_reuse=bool(self.args.temporal_reuse and not self.args.no_temporal_reuse),
            temporal_reuse_correction=not getattr(self.args, "no_temporal_reuse_correction", False),
            report_path=getattr(self.args, "report", None),
            srcpts_path=getattr(self.args, "srcpts", None),
            temporal_reuse_threshold=self.args.temporal_reuse_threshold,
            temporal_reuse_statistic=self.args.temporal_reuse_statistic,
            temporal_reuse_max_block_mean=self.args.temporal_reuse_max_block_mean,
            int8_fit=self.args.int8_fit,
            temporal_reuse_max_chain=self.args.temporal_reuse_max_chain,
            temporal_reuse_warp=not getattr(self.args, "no_temporal_reuse_warp", False),
            temporal_reuse_pixel_veto=self.args.temporal_reuse_pixel_veto,
            temporal_reuse_auto=not self.args.no_temporal_reuse_auto,
            temporal_reuse_prescan=not getattr(self.args, "no_temporal_reuse_prescan", False),
            quality_preset=self.args.quality_preset,
            preflight=self.args.preflight,
            preflight_extra_frames=self.args.preflight_extra_frames,
        )
        

    def handleArguments(self) -> argparse.ArgumentParser:
        """_summary_

        Args:
            args (_type_): _description_

        """
        parser = argparse.ArgumentParser(
            description="Backend to RVE, used to upscale and interpolate videos"
        )

        parser.add_argument(
            "-i",
            "--input",
            default=None,
            help="input video path",
            type=str,
        )
        parser.add_argument(
            "-o",
            "--output",
            default=None,
            help="output video path or PIPE",
            type=str,
        )
        parser.add_argument(
            "--start_time",
            default=None,
            help="Start of video to be rendered in seconds",
            type=float,
        )
        parser.add_argument(
            "--end_time",
            default=None,
            help="End of video to be rendered in seconds",
            type=float,
        )

        parser.add_argument(
            "--ffmpeg_path",
            default="./bin/ffmpeg",
            help="Path to the ffmpeg executable",
            type=str,
        )

        parser.add_argument(
            "-l",
            "--overlap",
            help="overlap size on tiled rendering (default=10)",
            default=0,
            type=int,
        )
        parser.add_argument(
            "-b",
            "--backend",
            help="backend used to upscale image. (pytorch/ncnn/tensorrt/directml, default=pytorch)",
            default="pytorch",
            type=str,
        )
        parser.add_argument(
            "--upscale_model",
            help="Direct path to upscaling model, will automatically upscale if model is valid. (arbitrary scale)",
            type=str,
        )
        parser.add_argument(
            "--extra_restoration_models",
            help="Direct path to a compression fixer model, will automatically inference if model are valid. (1x only) Can be parsed multiple times.",
            action='append',
        )
        parser.add_argument(
            "--interpolate_model",
            help="Direct path to interpolation model, will automatically interpolate if model is valid.\n(Downloadable Options: [rife46, rife47, rife415, rife418, rife420, rife422, rife422lite]))",
            type=str,
        )
        parser.add_argument(
            "--interpolate_factor",
            help="Multiplier for interpolation, will round up to nearest integer for interpolation but the fps will be correct",
            type=float,
            default=1.0,
        )
        parser.add_argument(
            "--precision",
            help="sets precision for model, (auto/float16/float32, default=auto)",
            default="auto",
        )
        parser.add_argument(
            "--tensorrt_opt_profile",
            help="sets tensorrt optimization profile for model, (auto/0/1/2/3/4/5, default=auto: "
                 "per-architecture choice from the measured level map)",
            choices=["auto", "0", "1", "2", "3", "4", "5"],
            default="auto",
        )
        parser.add_argument(
            "--tensorrt_dynamic_shapes",
            help="Saves time by generating a dynamic engine so the tensorrt engine can be used with multiple resolutions.",
            action="store_true",
        )
        parser.add_argument(
            "--preflight",
            help="Engine preflight policy: auto (rough build-wait vs per-frame estimate), fast (TensorRT-RTX "
                 "quick build, usually slightly slower per frame) or best (full TensorRT build, fastest per "
                 "frame). Default: auto.",
            choices=("auto", "fast", "best"),
            default="auto",
        )
        parser.add_argument(
            "--preflight_extra_frames",
            help="Additional queued input frames that will reuse this engine (same model, resolution and "
                 "tiling); added to the current clip's frame count by the auto preflight estimate. Default 0.",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--runtime-channel",
            dest="runtime_channel",
            help="Installed manifest runtime channel id under <app>/runtimes/<id>/ to place "
                 "first on sys.path before any backend runtime import. Omit for the legacy "
                 "embedded site-packages/vendor layout.",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--scene_detect_method",
            help="Scene change detection to avoid interpolating transitions. (options=mean, mean_segmented, none)\nMean segmented splits up an image, and if an arbitrary number of segments changes are detected within the segments, it will trigger a scene change. (lower sensativity thresholds are not recommended)",
            type=str,
            default="pyscenedetect",
        )
        parser.add_argument(
            "--scene_detect_model",
            help="Path to scene change model to use with model-based scene detection.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--scene_detect_threshold",
            help="Scene change detection sensitivity, lower number means it has a higher chance of detecting scene changes, with risk of detecting too many.",
            type=float,
            default=4.0,
        )
        parser.add_argument(
            "--overwrite",
            help="Overwrite output video if it already exists.",
            action="store_true",
        )
        parser.add_argument(
            "--border_detect",
            help="Detects current borders and removes them, useful for removing black bars.",
            action="store_true",
        )
        parser.add_argument(
            "--crf",
            help="Constant rate factor for videos, lower setting means higher quality.",
            default="18",
        )
        parser.add_argument(
            "--video_encoder_preset",
            help="encoder preset that sets default encoder settings useful for hardware encoders. (Overwritten by custom encoder)",
            default="libx264",
            choices=[
                "libx264",
                "libx265",
                "vp9",
                "av1",
                "prores",
                "ffv1",
                "x264_vulkan",
                "x264_nvenc",
                "x265_nvenc",
                "av1_nvenc",
                "x264_vaapi",
                "x265_vaapi",
                "av1_vaapi",
            ],
            type=str,
        )
        parser.add_argument(
            "--video_pixel_format",
            help="pixel format for output video. Default: the source's own depth - "
                 "yuv420p10le for a 10-bit source, yuv420p otherwise, which is what keeps the "
                 "10-bit pipe from being quantised away at the encoder. "
                 "(Overwritten by custom encoder)",
            default=None,
            choices=[
                "yuv420p",
                "yuv422p",
                "yuv444p",
                "yuv420p10le",
                "yuv422p10le",
                "yuv444p10le",
            ],
            type=str,
        )

        parser.add_argument(
            "--audio_encoder_preset",
            help="encoder preset that sets default encoder settings. (Overwritten by custom encoder)",
            default="copy_audio",
            choices=[
                "aac",
                "libmp3lame",
                "opus",
                "copy_audio",
            ],
            type=str,
        )
        parser.add_argument(
            "--subtitle_encoder_preset",
            help="encoder preset that sets default encoder settings",
            default="copy_subtitle",
            choices=[
                "srt",
                "ass",
                "webvtt",
                "copy_subtitle",
            ],
            type=str,
        )
        parser.add_argument(
            "--audio_bitrate",
            help="bitrate for audio if preset is used",
            default="192k",
            type=str,
        )

        parser.add_argument(
            "--custom_encoder",
            help="custom encoder",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--tilesize",
            help="upscale images in smaller chunks, default is the size of the input video",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--device",
            help="Device used for inference. CUDA is used for any CUDA/ROCm device, MPS is for MacOS, and CPU is for well, cpu (cuda, mps, xpu, cpu - float32 only)",
            default="auto",
            choices=[
                "auto",
                "cuda",
                "mps",
                "xpu",
                "cpu",
            ]
        )
        parser.add_argument(
            "--pytorch_gpu_id",
            help="GPU ID for pytorch backend, default is 0",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--ncnn_gpu_id",
            help="GPU ID for ncnn backend, default is 0",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--benchmark",
            help="Benchmark without saving video",
            action="store_true",
        )
        parser.add_argument(
            "--UHD_mode",
            help="Lowers the resoltion flow is calculated at, speeding up model and saving vram. Helpful for higher resultions.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--trt_timing_iters",
            help="TensorRT num_avg_timing_iters (default 8; the old behaviour was 4).",
            default=8,
            type=int,
        )
        parser.add_argument(
            "--trt_streams",
            help="Number of independent TensorRT engine contexts to keep in flight (default 1). "
                 "2 pipelines frames with one frame of latency; only for the tensorrt backend.",
            default=1,
            type=int,
        )
        parser.add_argument(
            "--trt_tiling_level",
            help="TensorRT tiling_optimization_level: none|moderate|full (default moderate).",
            default="full",
            type=str,
        )
        parser.add_argument(
            "--tile_reuse",
            help="Force tile-level reuse on (recompute only the LR tiles that changed). "
                 "Equivalent to --tile_reuse_mode on. The mode defaults to OFF (--tile_reuse_mode), "
                 "and the app does NOT expose tile reuse at all - no settings row, no control and no "
                 "flag in the command it builds - so this is a command-line measurement lever, not a "
                 "shipped behaviour. auto (the sampled mode, when asked for) enables tiles only where "
                 "they are cheaper than a full-frame call. Needs a fully convolutional model and "
                 "builds a separate tile engine.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--tile_reuse_mode",
            help="off (default): tile-level reuse costs 0.29%% of pixels above 8 levels (RGB, "
                 "worst frame, peaks of 100) for 2.3 s per 21 s of anime, and its per-tile mean "
                 "cannot be tightened without losing the whole benefit (3%% of tiles at "
                 "threshold 0.10, slower than no tiles at all). auto: decode a few frames and "
                 "enable it only where the predicted cost beats the halo tax - fast, not safe. "
                 "on: always.",
            choices=("auto", "on", "off"),
            default="off",
        )
        parser.add_argument(
            "--tile_reuse_size",
            help="LR tile size for tile-level reuse (default 512). Larger tiles pay less halo "
                 "overhead but qualify less often.",
            default=512,
            type=int,
        )
        parser.add_argument(
            "--tile_reuse_threshold",
            help="Worst-tile low-passed luma delta (0-255) under which a tile is reused. "
                 "Default 0.35, the mean over the tile's blocks.",
            default=0.35,
            type=float,
        )
        parser.add_argument(
            "--temporal_reuse",
            help="Reuse the cached upscale when the frame is structurally unchanged, corrected by "
                 "the frequency-split residual so the picture still follows the source. ON by "
                 "default since 2026-11-20 (user decision): 0/130 frames over the 0.1%% bar on the "
                 "calibration cut, 1.87x on the render loop, and the auto gate refuses material it "
                 "cannot certify (it refused dense moving line art outright). --no_temporal_reuse "
                 "opts out; --no_temporal_reuse_correction keeps the gate but emits the reference "
                 "verbatim, which is the pre-2026-11-20 behaviour and is not recommended.",
            action="store_true",
            default=True,
        )
        parser.add_argument(
            "--no_temporal_reuse",
            help="Turn the reuse gate off: every frame runs the model.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--no_temporal_reuse_correction",
            help="Keep the gate but emit the cached frame verbatim (no correction). Measurement "
                 "only: verbatim reuse is what loses the changed part of the frame (37/130 over "
                 "the bar on the calibration cut).",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--temporal_reuse_threshold",
            help="Max 32px-block mean |delta| (0-255) under which a frame counts as a duplicate "
                 "of the last KEPT frame. Default 5.0 (TheAnimeScripter: sens 35 / 7).",
            default=5.0,
            type=float,
        )
        parser.add_argument(
            "--report",
            help="Write a machine-readable run report (settings, per-stage ms/frame, reuse statistics, and the "
                 "commit/card/versions it ran on) to this path. `python3 -m harness.ingest <report>` turns it into "
                 "records, so a slowdown can be compared across commits instead of remembered.",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--srcpts",
            help="Where to write the source-PTS sidecar (one source time per output frame; the preview's "
                 "tail/compare pair frames by it). Default: beside the output file.",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--quality_preset",
            help="best (default): the body runs in fp16 - the picture is the model's own output. "
                 "fast: the body runs in int8. Faster, but the picture may get worse or better and "
                 "which one is not predictable in advance: it depends on the model and the material. "
                 "--int8_fit overrides this switch.",
            choices=("best", "fast"),
            default="best",
        )
        parser.add_argument(
            "--no_temporal_reuse_auto",
            help="Disable automatic threshold/veto tuning (it is chosen from the first ~12 "
                 "rendered frames, where both the LR delta and the real HR delta are known).",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--int8_fit",
            help="unset (default): follow --quality_preset - best runs the fp16 engine, fast runs the "
                 "int8 body. auto: ask the probe. int8/fp16: force it. The forced values are what the "
                 "measurement runs in harness/docs/wsp use.",
            choices=("auto", "int8", "fp16"),
            default=None,
        )
        parser.add_argument(
            "--no_temporal_reuse_prescan",
            help="Internal measurement lever (no UI): disable the bounded LR-guided calibration "
                 "pre-scan and use the W3 streaming eligibility filter only. The pre-scan is "
                 "already skipped automatically on short/non-seekable inputs or when no "
                 "measured model frame time and probe extractor are available.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--temporal_reuse_statistic",
            help="What the gate measures. mean_abs (default): the worst 32px block mean of |luma "
                 "delta|, threshold in 8-bit levels. channel_max_share: the percentage of pixels "
                 "whose worst CHANNEL moved by more than 8 levels - the quantity the acceptance bar "
                 "counts - threshold in percent (this mode ignores the auto tuner, which works in "
                 "levels). coarse: the same block statistic taken on a 3 px low-pass with the "
                 "estimated translation compensated, then the minimum of the warped and un-warped "
                 "comparison - the same threshold unit as mean_abs, and the mode that measures the "
                 "drawing instead of the scan's registration (see harness/docs/wsp/verified/"
                 "reuse-structural-gate.txt). It also moves the reused frame by the estimate. "
                 "auto: run both mean_abs and coarse on the same forced-render calibration frames "
                 "with no extra model calls and select one statistic once before the first reuse; "
                 "when --no_temporal_reuse_auto is set, auto falls back to mean_abs.",
            choices=("mean_abs", "channel_max_share", "coarse", "auto"),
            default="mean_abs",
        )
        parser.add_argument(
            "--no_temporal_reuse_warp",
            help="Keep the reused frame's geometry as it is: do not move the cached picture by the gate's "
                 "translation estimate before the residual correction. The A/B for that step alone - without "
                 "it a reuse leaves the drawing where the previous frame put it, which is the scan's wobble "
                 "(0.1-0.5 px here).",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--temporal_reuse_max_block_mean",
            help="second condition for channel_max_share: a would-be duplicate whose worst 32 px block "
                 "mean (channel-max, 8-bit levels) exceeds this is a miss, whatever its area. None = off.",
            default=None,
            type=float,
        )
        parser.add_argument(
            "--temporal_reuse_max_chain",
            help="Maximum number of consecutive frames taken from the cache. Default 4.",
            default=4,
            type=int,
        )
        parser.add_argument(
            "--temporal_reuse_pixel_veto",
            help="Full-res max |delta| (0-255) above which a would-be duplicate is kept anyway. "
                 "0 = off (default). Use 40 for clean anime (catches mouth flaps/blinks); on "
                 "grainy film it rejects nearly every duplicate (measured 1.1%% reuse vs 46.8%%).",
            default=0.0,
            type=float,
        )
        parser.add_argument(
            "--slomo_mode",
            help="Instead of increasing framerate, it will remain the same while just increasing the length of the video.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--hdr_mode",
            help="Appends ffmpeg command to re encode with hdr colorspace",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--dynamic_scaled_optical_flow",
            help="Scale the optical flow based on the difference between frames, currently only works with the pytorch backend.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--print_video_info",
            help="Print video information of the given video to this argument and exits.",
            default=None,
            type=str,
        )
        parser.add_argument(
            "--print_video_info_batch",
            help="Print one JSON line per video for every path given, then exit (one interpreter for a whole folder).",
            default=None,
            nargs="+",
            type=str,
        )
        parser.add_argument(
            "--ensemble",
            help="Use ensemble when interpolating if the model supports it.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--output_to_mpv",
            help="Outputs to mpv instead of an output file (requires mpv to be installed)",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--preview_render",
            help="This job is the preview render: an mp4-family output is written fragmented "
                 "(+frag_keyframe+empty_moov) so the file can be read while it is still being written. "
                 "Real exports keep +faststart; the GUI passes this only for the preview job.",
            action="store_true",
            default=False,
        )
        parser.add_argument(
            "--list_backends",
            help="list out available backends and exits",
            action="store_true",
        )
        parser.add_argument(
            "--version",
            help="prints backend version and exits",
            action="store_true",
        )
        parser.add_argument(
            "--pause_shared_memory_id",
            help="File to store paused state (True means paused, False means unpaused)",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--display_state_id",
            help="Shared-memory block the pane reads composited frames from (layout: "
                 "backend/rve_backend/utils/DisplayChannel.py). The pane sizes it; the renderer only attaches.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--display_size",
            help="The pane's box as WxH (e.g. 640x360); frames are fitted into it, aspect preserved",
            type=parse_size,
            default=None,
        )
        parser.add_argument(
            "--display_box_id",
            help="Shared-memory record where the pane ANNOUNCES the box it wants frames fitted into, and the renderer "
                 "answers with what the block really holds (layout: backend/rve_backend/utils/DisplayChannel.py). A resize "
                 "inside the allocated maximum needs no reallocation.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--seek_state_id",
            help="Shared-memory block holding the newest seek request (a double time and a uint32 "
                 "generation); the renderer displays that frame without writing it to the output",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--status_state_id",
            help="Shared-memory block holding the render status (frames, ETA, FPS, phase; layout in "
                 "backend/rve_backend/utils/DisplayChannel.py). The pane sizes it; the renderer only attaches.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--merge_subtitles",
            help="Merges subtitles into output video",
            action="store_true",
            default=True,
        )
        parser.add_argument(
            "--override_upscale_scale",
            help="Resolution of output video, this is helpful for 4x models when you only want 2x upscaling. Ex: (1920x1080)",
            type=int,
            default=None,
        )
        parser.add_argument(
            "--cwd",
            help="current working directory for the app",
            type=str,
            default=None,
        )
        # W3 service paths: resolved by src/app_paths.py in the frontend and passed explicitly so the
        # backend never builds a service/cache root or writes service files beside settings.txt.
        parser.add_argument(
            "--gpu_profile_path",
            help="Resolved GPU profile path from rve_backend.app_paths.gpu_profile_file(); an existing profile "
                 "file in --cwd is still read as a fallback.",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--ffmpeg_log_file",
            help="Resolved FFmpeg stderr/stdout log path from rve_backend.app_paths.ffmpeg_log_file().",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--mpv_log_file",
            help="Resolved mpv output log path from rve_backend.app_paths.mpv_log_file().",
            type=str,
            default=None,
        )
        parser.add_argument(
            "--int8_calib_cache",
            help="Resolved int8 calibration cache dir from rve_backend.app_paths.int8_calib_dir(), or '0'/'off' "
                 "to disable caching; sets RVE_INT8_CALIB_CACHE for this backend process.",
            type=str,
            default=None,
        )
        # append extra args
        return parser.parse_args()

    def fullModelPathandName(self):
        return os.path.join(self.args.modelPath, self.args.modelName)

    def checkArguments(self):
        if (
            self.args.output is not None
            and os.path.isfile(self.args.output)
            and not self.args.overwrite
            and not self.args.benchmark
        ):
            raise os.error("Output file already exists!")
        if "http" not in self.args.input:
            if not os.path.isfile(self.args.input):
                raise os.error("Input file does not exist!")
        if self.args.tilesize < 0:
            raise ValueError("Tilesize must be greater than 0")
        if self.args.interpolate_factor < 0:
            raise ValueError("Interpolation factor must be greater than 0")
        # A FRACTION cannot be honoured (it multiplies the frame rate and divides the interpolator's timestep): refuse it
        # at the door instead of exporting a slow-motion clip or a clip blended toward its first frame (backend audit
        # 2026-11-27, 5.13).
        from rve_backend.utils.InterpFactor import whole_factor

        self.args.interpolate_factor = whole_factor(self.args.interpolate_factor)
        if self.args.interpolate_factor == 1 and self.args.interpolate_model:
            raise ValueError(
                "Interpolation factor must be greater than 1 if interpolation model is used.\nPlease use --interpolateFactor 2 for 2x interpolation!"
            )
        if self.args.interpolate_factor != 1 and not self.args.interpolate_model:
            raise ValueError(
                "Interpolation factor must be 1 if no interpolation model is used.\nPlease use --interpolateFactor 1 for no interpolation!"
            )
        if self.args.backend == 'ncnn' and self.args.hdr_mode:
            print("WARNING: HDR mode is not supported with ncnn backend, falling back to SDR",file=sys.stderr)
            self.args.hdr_mode = False            

def _release_named_segments(names) -> None:
    """Unlink the GUI's shared segments when it died without cleaning up after itself."""
    from multiprocessing import shared_memory

    for name in names:
        if not name:
            continue
        try:
            try:
                from rve_backend.utils.shm import attach as _attach

                stale = _attach(name)
            except Exception:
                continue
        except Exception:
            continue
        try:
            stale.close()
            stale.unlink()
        except Exception:
            pass


def watch_parent(names=(), interval: float = 1.0) -> None:
    """Exit when the GUI that started us is gone.

    The front end terminates the backend on a clean quit, but a crash, a SIGKILL or a closed terminal leaves it running -
    and a live backend keeps holding the GPU and writing frames nobody sees, so the next render looks like it "does
    nothing" (measured 2026-11-22). A dead parent is visible without ptrace or prctl: we are reparented to init or to the
    session's subreaper. The ffmpeg children then die on their own - their stdin pipe closes with us.

    Everything here is guarded and `os._exit` is unconditional: the FIRST version logged before exiting, and with the
    GUI gone, stderr is a broken pipe - the write raised, the thread died, and the backend rendered on for minutes while
    looking like it was watching the window (measured: still alive 12 s after SIGKILL, with the GUI's segments left in
    /dev/shm).
    """
    try:
        parent = os.getppid()
    except Exception:
        return
    if parent <= 1:
        return
    while True:
        try:
            time.sleep(interval)
            if os.getppid() == parent:
                continue
        except Exception:
            pass
        # The parent changed (or the check itself failed): this process has no owner left.
        try:
            from rve_backend.utils.util import log

            log(f"parent process {parent} is gone; exiting so the GPU is released")
        except Exception:
            pass
        # The GUI could not run its own cleanup (it was killed), so its segments would sit in /dev/shm forever: the
        # names carry its pid and nothing will ever look for them again.
        try:
            _release_named_segments(names)
        except Exception:
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(3)


if __name__ == "__main__":
    _segments = []
    for _flag in ("--pause_shared_memory_id", "--display_state_id"):
        if _flag in sys.argv:
            _index = sys.argv.index(_flag)
            if _index + 1 < len(sys.argv):
                _segments.append(sys.argv[_index + 1])
    threading.Thread(target=watch_parent, args=(tuple(_segments),), name="parent-watchdog", daemon=True).start()

    def _wait_worker_threads() -> None:
        """Wait for EVERY non-daemon worker thread until it finishes - no timeout.

        The join exists because `os._exit` skips interpreter finalization, which is the only thing that would
        otherwise wait for the render/reader/writer threads. A bounded join used to cut long renders off at exactly
        the bound: the old `grace=900.0` exited 0 after 15 minutes mid-render, leaving an output file with the frames
        written so far (measured 2026-12-14: two denoise+upscale renders stopped at 6377/9752 and 6574/9752 frames,
        15:06 wall each, no error in the backend stream, exit code 0). The render loop's own guard handles failures;
        a legitimate render can run for hours, so this waits until the threads are gone.
        """
        current = threading.current_thread()
        while True:
            pending = [thread for thread in threading.enumerate()
                       if thread is not current and not thread.daemon and thread.is_alive()]
            if not pending:
                return
            for thread in pending:
                try:
                    thread.join()
                except Exception:
                    pass

    def _exit_after_flush(code: int) -> "NoReturn":
        """Leave without running CPython's finalization.

        Measured 2026-12-08 (core of PID 194313): after a preview that had written all 53 MB, the interpreter died with
        SIGSEGV inside `gc_collect_main` from `Py_FinalizeEx` - the last GC pass walks objects whose C++ runtime
        (torch / TensorRT / pyav) is already gone. The app reads exit code -11 as "the backend crashed before the
        preview finished" and paints a failure over a complete output, so the exit must be deterministic. Everything
        the job produced is flushed by the time this runs; the interpreter has nothing left to clean.
        """
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(code)

    try:
        HandleApplication()
    except SystemExit as exc:                       # the backend's own exit codes stay the backend's
        _wait_worker_threads()
        _exit_after_flush(exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1))
    except BaseException:
        # SAY WHY. This handler leaves with code 1 and printed NOTHING, so the app could only report the code: a refused
        # output file (raised before the first frame) read as "the backend exited with code 1" with no reason anywhere -
        # not in the dialog, not in the Logs tab, not in `logs-terminal.txt` (measured 2026-12-11). The traceback goes to
        # the stream the app mirrors, and `_exit_after_flush` flushes it before the interpreter is skipped.
        try:
            import traceback as _traceback

            _traceback.print_exc()
        except Exception:  # pragma: no cover - a broken stream must not replace the exit code
            pass
        _exit_after_flush(1)
    _wait_worker_threads()
    _exit_after_flush(0)
    
