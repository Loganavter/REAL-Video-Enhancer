from threading import Thread
import os
import math
from time import sleep, time
from typing import Optional
import sys
from multiprocessing import shared_memory
import cv2

from .FFmpegBuffers import FFmpegRead, FFmpegWrite, MPVOutput
from .FFmpeg import InformationWriteOut
from .utils.Encoders import EncoderSettings
from .utils.SceneDetect import SceneDetect
from .utils.Util import log, resize_image_bytes
from .utils.BorderDetect import BorderDetect
from .utils.VideoInfo import OpenCVInfo
import numpy as np


def remove_shared_memory_block(name):
    try:
        existing_shm = shared_memory.SharedMemory(name=name)
        existing_shm.close()
        existing_shm.unlink()
        print(f"Shared memory block '{name}' removed.")
    except FileNotFoundError:
        print(f"Shared memory block '{name}' does not exist.")
    except Exception as e:
        print(f"Error removing shared memory block '{name}': {e}")


class Render:
    """
    Subclass of FFmpegRender
    FFMpegRender options:
    inputFile: str, The path to the input file.
    outputFile: str, The path to the output file.
    interpolateTimes: int, this sets the multiplier for the framerate when interpolating, when only upscaling this will be set to 1.
    encoder: str, The exact name of the encoder ffmpeg will use (default=libx264)
    pixelFormat: str, The pixel format ffmpeg will use, (default=yuv420p)

    interpolateOptions:
    interpolationMethod
    upscaleModel
    backend (pytorch,ncnn,tensorrt)
    device (cpu,cuda)
    precision (float16,float32)

    NOTE:
    Everything in here has to happen in a specific order:
    Get the video properties (res,fps,etc)
    set up upscaling/interpolation, this gets the scale for upscaling if upscaling is the current task
    assign framechunksize to a value, as this is needed to catch bytes and set up shared memory
    set up shared memory
    """

    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        # backend settings
        backend="pytorch",
        device="default",
        precision="float16",
        pytorch_gpu_id: int = 0,
        ncnn_gpu_id: int = 0,
        cwd: str = os.getcwd(),
        # model settings
        upscaleModel=None,
        interpolateModel=None,
        interpolateFactor: int = 1,
        extraRestorationModels=None,
        sceneDetectModel: str = None,
        tile_size=None,
        drba=False,
        # ffmpeg settings
        ffmpeg_path: str = "./bin/ffmpeg",
        start_time=None,
        end_time=None,
        custom_encoder: str = "libx264",
        pixelFormat: str = "yuv420p",
        benchmark: bool = False,
        overwrite: bool = False,
        crf: str = "18",
        video_encoder_preset: str = "libx264",
        audio_encoder_preset: str = "aac",
        subtitle_encoder_preset: str = "srt",
        audio_bitrate: str = "192k",
        border_detect: bool = False,
        hdr_mode: bool = False,
        merge_subtitles: bool = True,
        # misc
        pause_shared_memory_id=None,
        sceneDetectMethod: str = "pyscenedetect",
        sceneDetectSensitivity: float = 3.0,
        sharedMemoryID: Optional[str] = None,
        trt_optimization_level: int = 3,
        trt_dynamic_shapes: bool = False,
        override_upscale_scale: int | None = None,
        UHD_mode: bool = False,
        slomo_mode: bool = False,
        dynamic_scaled_optical_flow: bool = False,
        ensemble: bool = False,
        output_to_mpv: bool = False,
        # Reference-frame reuse: the gate decides whether a frame needs the model at all, the
        # correction makes the re-emitted picture follow what changed. ON by default, mirroring
        # `backend/rve-backend.py`, where `--temporal_reuse` defaults to True and
        # `--no_temporal_reuse` is the explicit opt-out. A direct library caller that omits this
        # argument gets the shipped behaviour.
        temporal_reuse: bool = True,
        temporal_reuse_threshold: float = 5.0,
        temporal_reuse_statistic: str = "mean_abs",
        temporal_reuse_max_block_mean: float | None = None,
        temporal_reuse_max_chain: int = 4,
        # 0/None = off. 40 is TheAnimeScripter's value and is right for clean anime, but on grainy
        # film a single ringing pixel exceeds it: measured 43 vetoes in 94 frames and reuse
        # collapsed to 1.1% (against 46.8% with the veto off).
        temporal_reuse_pixel_veto: float | None = 0.0,
        temporal_reuse_auto: bool = True,
        # The gate's translation estimate, applied to the cached picture before the residual
        # correction. Without it a reuse keeps the previous frame's geometry.
        temporal_reuse_warp: bool = True,
        # The correction a reused frame gets. Without it the gate re-emits the reference's picture
        # verbatim, which loses everything that changed; with it the frequency-split residual
        # takes the calibration cut from 37/130 frames over the bar to 0/130.
        temporal_reuse_correction: bool = True,
        # "best": the auto gate refuses to reuse material it cannot certify; "fast": it falls back
        # to the strictest threshold in range instead of disabling the gate.
        quality_preset: str = "best",
    ):
        self.inputFile = inputFile
        self.backend = backend
        self.upscaleModel = upscaleModel
        self.interpolateModel = interpolateModel
        # The gate is built later (after setupUpscale), so the configuration the render loop and the
        # acceptance statistic read is captured here, not read back off the gate object.
        self.temporalReuseThreshold = temporal_reuse_threshold
        self.temporalReuseStatistic = temporal_reuse_statistic
        self.temporalReuseMaxChain = temporal_reuse_max_chain
        self.temporalReuseWarp = bool(temporal_reuse_warp)
        if quality_preset not in ("best", "fast"):
            raise ValueError(f"quality_preset must be 'best' or 'fast', got {quality_preset!r}")
        self.qualityPreset = quality_preset
        self.tilesize = tile_size
        self.device = device
        self.precision = precision
        self.interpolateFactor = interpolateFactor
        # max timestep is a hack to make sure ncnn cache frames too early, and ncnn breaks if i modify the code at all so ig this is what we are doing
        # also used to help with performace and caching
        self.maxTimestep = (interpolateFactor - 1) / interpolateFactor
        self.ceilInterpolateFactor = math.ceil(self.interpolateFactor)
        
        # self.setupRender = self.returnFrame  # set it to not convert the bytes to array by default, and just pass chunk through
        self.setupFrame0 = None
        self.interpolateOption = None
        self.upscaleOption = None
        self.isPaused = False
        self.drba = drba
        self.sceneDetectModelPath = sceneDetectModel
        self.sceneDetectMethod = sceneDetectMethod
        self.sceneDetectSensitivty = sceneDetectSensitivity
        self.sharedMemoryID = sharedMemoryID
        self.trt_optimization_level = trt_optimization_level
        self.uncacheNextFrame = False
        self.UHD_mode = UHD_mode
        self.dynamic_scaled_optical_flow = dynamic_scaled_optical_flow
        self.ensemble = ensemble
        self.pytorch_gpu_id = pytorch_gpu_id
        self.ncnn_gpu_id = ncnn_gpu_id
        self.outputFrameChunkSize = None
        self.hdr_mode = hdr_mode
        self.override_upscale_scale = override_upscale_scale
        self.trt_dynamic_shapes = trt_dynamic_shapes
        self.extraRestorationModels = []
        
        if cwd:
            log("Working Directory: " + cwd)
        else:
            cwd = os.getcwd()
            log("No Working Directory specified, using current directory: " + cwd)
        videoInfo = OpenCVInfo(input_file=inputFile, start_time=start_time, end_time=end_time, ffmpeg_path=ffmpeg_path)
        
        if not videoInfo.is_valid_video:
            log("Input video is not valid!")
        
        if start_time is None:
            start_time = 0
        if end_time is None:
            end_time = videoInfo.get_duration_seconds()

        self.width, self.height = videoInfo.get_width_x_height()
        self.originalWidth = self.width
        self.originalHeight = self.height
        input_pix_fmt = videoInfo.get_pixel_format()
        self.borderX = 0
        self.borderY = 0  # set borders for cropping automatically to 0, will be overwritten if borders are detected
        self.totalInputFrames = videoInfo.get_total_frames()
        self.totalOutputFrames = int(
            self.totalInputFrames * self.ceilInterpolateFactor
        )
        self.fps = videoInfo.get_fps()
        color_space = videoInfo.get_color_space()
        color_primaries = videoInfo.get_color_primaries()
        color_transfer = videoInfo.get_color_transfer()

        video_encoder = EncoderSettings(video_encoder_preset)
        audio_encoder = EncoderSettings(audio_encoder_preset, type="audio")
        subtitle_encoder = EncoderSettings(subtitle_encoder_preset, type="subtitle")

        if border_detect:  # border detect has to be put before everything, to overwrite the width and height
            print("Detecting borders", file=sys.stderr)
            borderDetect = BorderDetect(inputFile=self.inputFile, ffmpeg_path=ffmpeg_path)
            self.width, self.height, self.borderX, self.borderY = (
                borderDetect.getBorders()
            )
            log(
                f"Detected borders: Width,Height:{self.width}x{self.height}, X,Y: {self.borderX}x{self.borderY}"
            )

        log("Using backend: " + self.backend)
        # upscale has to be called first to get the scale of the upscale model
        if upscaleModel:
            self.setupUpscale()
            self.upscaleOption.hotUnload()  # unload model to free up memory for trt enging building
            log("Using Upscaling Model: " + self.upscaleModel)
        else:
            self.upscaleTimes = 1  # if no upscaling, it will default to 1
            self.modelScale = 1
            

        
        if extraRestorationModels:
            for model in extraRestorationModels:
                extraRestoration = self.setupExtraRestoration(model)
                if extraRestoration:
                    log("Using Extra Restoration Model: " + model)
                    self.extraRestorationModels.append(extraRestoration)
                    extraRestoration.hotUnload()  # unload model to free up memory for trt enging building
        

        if interpolateModel:
            self.setupInterpolate()
            log("Using Interpolation Model: " + self.interpolateModel)

        if upscaleModel: # load model after interpolation model is loaded, this saves on vram if the user builds 2 separate engines
            self.upscaleOption.hotReload()

        for extraRestoration in self.extraRestorationModels:
            extraRestoration.hotReload()
        
        if self.modelScale and self.override_upscale_scale:
            if int(self.modelScale) == int(self.override_upscale_scale):
                log("Override upscale scale is set to the same value as the model scale, this will not change the output resolution.")
                self.override_upscale_scale = False
        
        log(f"Upscale Times: {self.override_upscale_scale if self.override_upscale_scale else self.upscaleTimes}")
        log(f"Interpolate Factor: {self.interpolateFactor}")
        log(f"Total Output Frames: {self.totalOutputFrames}")
        log("Model Scale: " + str(self.modelScale))
        log("HDR Mode: " + str(hdr_mode))

        # --- reference-frame reuse ------------------------------------------------------------------
        # The gate decides whether a frame needs the model at all; the correction makes the picture a
        # reuse emits follow what changed. Mutually exclusive with the interpolating path: there the
        # frame the gate would judge is a synthesised one, which it never sees.
        self.temporalReuse = None
        # created together with the gate, below; None means a reused frame is emitted verbatim
        self.temporalCorrection = None
        self.temporalReuseCorrection = bool(temporal_reuse_correction)
        # always present: the render loop asks about it on every frame, including runs with
        # --no_temporal_reuse where no gate is created. This has to come BEFORE the gate block,
        # which assigns the real tuner.
        self.autoTuner = None
        # The picture the next reuse may emit; None until the first frame ran the model.
        self._lastRenderedFrame = None
        if temporal_reuse and self.upscaleModel and not self.interpolateModel and self.backend in ("pytorch", "tensorrt"):
            from .utils.TemporalReuse import ReferenceFrameGate
            self.temporalReuse = ReferenceFrameGate(
                threshold=temporal_reuse_threshold,
                max_chain=temporal_reuse_max_chain,
                pixel_veto=temporal_reuse_pixel_veto or None,
                statistic=temporal_reuse_statistic,
                max_block_mean=temporal_reuse_max_block_mean,
            )
            if self.temporalReuseCorrection:
                from .utils.TemporalCorrection import ReferenceFrameCorrector
                self.temporalCorrection = ReferenceFrameCorrector()
                log("Reference-frame reuse: the correction is ON (frequency split, recursive base, "
                    "alpha 1.35 on flat static blocks)")
            log(f"Reference-frame reuse enabled (threshold {temporal_reuse_threshold}/255, "
                f"statistic {temporal_reuse_statistic}, "
                f"max chain {temporal_reuse_max_chain}, pixel veto {temporal_reuse_pixel_veto})")
            # The tuner works in LEVELS and writes its choice into `threshold`. With a share statistic
            # that write is a unit mismatch, and it fails OPEN: a chosen 3.0 becomes "3% of pixels",
            # which is never exceeded, so every frame is reused and the defect comes back. Measured
            # 2026-11-18: threshold 0.07 overwritten by 3.0, reuse 89/122. Refuse the combination
            # instead of converting silently. `coarse` is in the same unit as `mean_abs` (8-bit levels
            # on a block grid), so the tuner's write is legal there.
            if temporal_reuse_auto and str(temporal_reuse_statistic) not in ("mean_abs", "coarse"):
                log(f"auto gate: DISABLED - it tunes a threshold in 8-bit levels and the gate is "
                    f"measuring {temporal_reuse_statistic} (a share); writing one into the other "
                    f"fails open. Pass --no_temporal_reuse_auto and a threshold in the statistic's "
                    f"own unit.")
                temporal_reuse_auto = False
            if temporal_reuse_auto:
                from .utils.TemporalReuse import AutoGateTuner
                # "best" asks the tuner to prove the error budget or refuse to reuse at all, and
                # holds it to a tighter budget; "fast" accepts the least aggressive candidate when
                # nothing proves out. Both presets hold the tuner to the same 2-level budget: what
                # separates them is the fallback, i.e. exactly the content that cannot be certified.
                best = getattr(self, "qualityPreset", "fast") == "best"
                self.autoTuner = AutoGateTuner(
                    seed=float(temporal_reuse_threshold),
                    budget=2.0,
                    fallback="off" if best else "strictest",
                    chain_policy="certified" if best else "max",
                    # Certify with the statistic the pictures are judged by. The tuner collects
                    # acceptance samples from the same forced-render calibration frames, and with
                    # the default "proxy" it would decide on the block-mean budget instead. When no
                    # samples arrive (a packed payload) `_uses_acceptance` still falls back to the
                    # proxy.
                    certify_on="acceptance",
                    # The noise-floor guard's premise - a 32 px block mean cannot separate grain
                    # from motion - is what the coarse statistic removes by construction, so the
                    # guard stays for mean_abs, where it was calibrated.
                    noise_floor_refuse=(None if str(temporal_reuse_statistic) == "coarse" else 1.5),
                    # The coarse statistic decides on the drawing, so a frame that did not change at
                    # all says nothing about which threshold is right. 2.0 is the narrowest candidate.
                    min_informative=(2.0 if str(temporal_reuse_statistic) == "coarse" else None),
                )
                if str(temporal_reuse_statistic) == "coarse":
                    log("auto gate: the noise-floor guard is off for the coarse statistic (its premise is "
                        "the grain the low-pass removes); the acceptance certifier still bounds the picture, "
                        "at the same scale as the decision")
                log("auto gate tuning: the threshold will be chosen from the first rendered "
                    "frames (LR delta vs the real HR delta they cause)")

        self.readBuffer = FFmpegRead(  # input width
            inputFile=inputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            borderX=self.borderX,
            borderY=self.borderY,
            hdr_mode=hdr_mode,
            backend=self.backend,
            device=self.device,
            gpu_id=self.pytorch_gpu_id if self.backend in ["pytorch","tensorrt"] else self.ncnn_gpu_id,
            dtype=self.precision,
            color_space=color_space,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            input_pixel_format=input_pix_fmt,
            ffmpeg_path=ffmpeg_path,
        )

        self.writeBuffer = FFmpegWrite(
            inputFile=inputFile,
            outputFile=outputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            fps=self.fps,
            crf=crf,
            audio_bitrate=audio_bitrate,
            pixelFormat=pixelFormat,
            overwrite=overwrite,
            custom_encoder=custom_encoder,
            benchmark=benchmark,
            slowmo_mode=slomo_mode,
            upscaleTimes=self.upscaleTimes if not self.override_upscale_scale else self.override_upscale_scale,
            interpolateFactor=self.interpolateFactor,
            ceilInterpolateFactor=self.ceilInterpolateFactor,
            video_encoder=video_encoder,
            audio_encoder=audio_encoder,
            subtitle_encoder=subtitle_encoder,
            mpv_output=output_to_mpv,
            hdr_mode=hdr_mode,
            merge_subtitles=merge_subtitles,
            color_space=color_space,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            ffmpeg_path=ffmpeg_path,
            ffmpeg_log_file=os.path.join(cwd, "ffmpeg_log.txt"),
        )

        shm_mul = self.override_upscale_scale if self.override_upscale_scale else self.upscaleTimes
        hdr_mul = 6 if hdr_mode else 3

        self.informationHandler = InformationWriteOut(
            sharedMemoryID=sharedMemoryID,
            sharedMemoryChunkSize=self.originalHeight*self.originalWidth*shm_mul*shm_mul*hdr_mul,
            paused_shared_memory_id=pause_shared_memory_id,
            outputWidth=self.originalWidth*shm_mul,
            outputHeight=self.originalHeight*shm_mul,
            croppedOutputWidth=self.width*shm_mul,
            croppedOutputHeight=self.height*shm_mul,
            totalOutputFrames=self.totalOutputFrames,
            border_detect=border_detect,
            hdr_mode=hdr_mode,
            
        )
        

        self.renderThread = Thread(target=self.render)
        self.ffmpegReadThread = Thread(target=self.readBuffer.read_frames_into_queue)
        self.ffmpegWriteThread = Thread(target=self.writeBuffer.write_out_frames)
        self.sharedMemoryThread = Thread(
            target=self.informationHandler.writeOutInformation
        )

        self.sharedMemoryThread.start()
        self.ffmpegReadThread.start()
        self.ffmpegWriteThread.start()
        self.renderThread.start()

        if output_to_mpv:
            MPVOut = MPVOutput(self.writeBuffer, width=self.width*self.upscaleTimes, height=self.height*self.upscaleTimes,fps=self.fps*self.interpolateFactor, outputFrameChunkSize=self.outputFrameChunkSize)
            MPVoutThread = Thread(target=MPVOut.write_out_frames)
            MPVoutThread.start()

    def write_bytes_to_cv2_frame_debug(self, frame):
        # Convert the byte array to a numpy array
        frame_array = np.frombuffer(frame, dtype=np.uint8)
        # Reshape the array to the correct dimensions
        frame_array = frame_array.reshape((self.height, self.width, 3))
        # Convert the BGR image to RGB
        frame_array = cv2.cvtColor(frame_array, cv2.COLOR_BGR2RGB)
        cv2.imwrite("frame.jpg", frame_array)

    def render(self):
        frames_rendered = 0
        """
        from viztracer import VizTracer
        tracer = VizTracer()
        tracer.start()
        from pyinstrument import Profiler
        profiler = Profiler()
        profiler.start()
        """

        while True:
            if not self.informationHandler.get_is_paused():
                frame = self.readBuffer.get()
                #self.write_bytes_to_cv2_frame_debug(frame)
                if frame is None:
                    self.informationHandler.stopWriting()
                    break

                for extraRestoration in self.extraRestorationModels:
                    frame = extraRestoration(frame)

                if self.interpolateModel:
                    sceneDetect = self.sceneDetect.detect(frame)
                    interpolated_frames = self.interpolateOption(
                        img1=frame,
                        transition=sceneDetect,
                    )
                    if not interpolated_frames:
                        return
                    
                    for interpolated_frame in interpolated_frames:

                        if self.upscaleModel:
                            interpolated_frame = self.upscaleOption(
                                interpolated_frame
                            )
                        if self.override_upscale_scale:
                            interpolated_frame = resize_image_bytes(interpolated_frame.get_frame_bytes(),
                                               width=self.width*self.modelScale,
                                               height=self.height*self.modelScale,
                                               target_width=self.width*self.override_upscale_scale,
                                               target_height=self.height*self.override_upscale_scale,)
                        self.informationHandler.setPreviewFrame(interpolated_frame.get_frame_bytes() if type(interpolated_frame) != bytes else interpolated_frame)
                        self.informationHandler.setFramesRendered(frames_rendered)
                        self.writeBuffer.writeQueue.put(interpolated_frame.get_frame_bytes() if type(interpolated_frame) != bytes else interpolated_frame)
                
                

                if self.upscaleModel:
                    # during auto calibration every frame is rendered: otherwise the tuner only
                    # ever sees frames that were already "changed", which biases it towards high
                    # thresholds (measured on film: a noise floor of 74 levels out of a calm scene)
                    calibrating = self.autoTuner is not None and not self.autoTuner.ready
                    # The gate is the first consumer of the frame, so `get_frame_tensor()` here also
                    # pays the input conversion. It is called once and handed to the gate, the
                    # corrector's seed and the calibration - never recomputed.
                    frame_tensor = frame.get_frame_tensor() if self.temporalReuse is not None else None
                    reuse = (
                        self.temporalReuse is not None
                        and not calibrating
                        and self.temporalReuse.is_duplicate(frame_tensor)
                    )
                    if calibrating:
                        # still advance the gate's own state so it has a reference afterwards
                        self.temporalReuse.is_duplicate(frame_tensor)
                    if reuse and self._lastRenderedFrame is not None:
                        # The gate only decides *whether*. What is emitted is the last rendered
                        # frame plus the correction for what changed since - verbatim when the
                        # corrector has no pair to work from (first frame, seek, shape change).
                        # The picture STANDS FOR THIS SOURCE FRAME, so it is named by this frame's
                        # pts, not by the cached picture's (see utils/ReuseTime.py).
                        frame = self._reuse_picture(frame, frame_tensor)
                    else:
                        frame = self.upscaleOption(
                            frame
                        )
                        self._lastRenderedFrame = frame
                        if self.temporalCorrection is not None and frame_tensor is not None:
                            try:
                                # the model output is the pair a later reuse starts from; not copied
                                seed_hr = getattr(frame, "_tensor", None)
                                if seed_hr is None:
                                    seed_hr = frame.get_frame_tensor()
                                if not self.temporalCorrection.seed(seed_hr, frame_tensor):
                                    self.temporalCorrection = None  # packed yuv payload: not a pair, it said why
                            except Exception as _corr_exc:      # never let the correction break a render
                                log(f"reuse correction: seeding failed ({_corr_exc}); reuses emit verbatim")
                                self.temporalCorrection = None
                        if self.autoTuner is not None and not self.autoTuner.ready:
                            try:
                                self._calibrate_gate(frame, frame_tensor)
                            except Exception as _calib_exc:
                                # a calibration failure costs the tuning, never the render: the
                                # writer would wait for frames that never come
                                log(f"auto gate: calibration failed ({_calib_exc}); keeping the configured "
                                    f"threshold for the rest of this render")
                                self.autoTuner = None
                
                
                
                if self.override_upscale_scale:
                    frame = resize_image_bytes(frame.get_frame_bytes(),
                                               width=self.width*self.modelScale,
                                               height=self.height*self.modelScale,
                                               target_width=self.width*self.override_upscale_scale,
                                               target_height=self.height*self.override_upscale_scale,)

                
                self.informationHandler.setFramesRendered(frames_rendered)
                self.informationHandler.setPreviewFrame(frame.get_frame_bytes() if type(frame) != bytes else frame)
                
                self.writeBuffer.writeQueue.put(frame.get_frame_bytes() if type(frame) != bytes else frame)
                frames_rendered += int(self.ceilInterpolateFactor)
            else:
                sleep(1)
        self.writeBuffer.writeQueue.put(None)
        # The gate counts what it served; without this line a reviewer can see that reuse was ENABLED
        # and certified, and cannot see whether a single frame came from the cache (a 0.00000% pair is
        # equally consistent with "reuse worked" and "reuse never fired").
        if getattr(self, "temporalReuse", None) is not None:
            log(self.temporalReuse.stats())
        """
        tracer.stop()
        tracer.save()
        profiler.stop()
        print(profiler.output_text(unicode=True, color=True))
        """
    
    # --- reference-frame reuse: the acceptance statistic, the calibration, the emission ---------------
    # torch is imported INSIDE these methods on purpose: this module stays importable on hosts that
    # carry no torch (the gate's decision helpers and the reuse-time rule are tested there), and the
    # correction is only ever reached after a gate, which only exists on the pytorch/tensorrt path.

    def _accept_lowpass(self, rgb8, sigma):
        """The acceptance statistic's own coarse scale: the same low-pass the gate's decision is taken at.

        ``rgb8`` is stride-2 of the HR output, so ``sigma`` arrives already divided for that grid. The kernel is
        cached per (sigma, device): it is rebuilt at most once per calibration, but a 4K frame at 3 channels is
        12 MB and the padding is the allocation that matters.
        """
        import torch
        import torch.nn.functional as F
        key = (round(float(sigma), 3), str(rgb8.device))
        cached = getattr(self, "_accept_kernels", None)
        if cached is None:
            cached = self._accept_kernels = {}
        if key not in cached:
            radius = max(1, int(3.0 * sigma + 0.5))
            x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=rgb8.device)
            k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
            cached[key] = ((k / k.sum()), radius)
        kernel, radius = cached[key]
        channels = int(rgb8.shape[1])
        horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        out = rgb8.float()
        out = F.conv2d(F.pad(out, (radius, radius, 0, 0), mode="replicate"), horizontal, groups=channels)
        out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), vertical, groups=channels)
        return out.round().clamp_(0, 255)

    def _lr_history(self, lr_tensor, depth):
        """The last ``depth`` low-resolution frames, for pricing a reuse's residual (calibration only).

        Bounded on purpose: a 4K LR frame is 50 MB in fp16 and five of them would sit on the card beside the
        engine, so the budget decides how deep the acceptance certifier can look. With fewer frames than the
        chain allows, the deeper depths simply get no samples and the tuner certifies only what it could price -
        the honest degradation, and it is logged.
        """
        budget = int(getattr(self, "_lr_history_budget", 64 * 1024 * 1024))
        history = getattr(self, "_lr_hist", None)
        if history is None:
            history = self._lr_hist = []
        if lr_tensor is not None and lr_tensor.dim() == 4:
            # a clone: the reader's input buffer is reused for the next frame
            history.insert(0, lr_tensor.detach().clone())
        keep = 1
        used = 0
        for frame in history:
            used += frame.numel() * frame.element_size()
            if used > budget:
                break
            keep += 1
        keep = min(keep, max(1, int(depth) + 1), len(history))
        if len(history) > keep:
            del history[keep:]
            if not getattr(self, "_lr_history_trimmed", False):
                self._lr_history_trimmed = True
                log(f"auto gate: the acceptance certifier keeps {keep - 1} LR frames "
                    f"({budget // (1024 * 1024)} MB budget), so it can price reuses up to "
                    f"{keep - 1} frames deep; deeper chains are not certified on this resolution")
        return history

    def _accept_shift(self, rgb8, dx, dy):
        """Move a sample by ``(dx, dy)`` grid pixels: the geometry a reuse would apply.

        Takes either an 8-bit levels tensor (the HR output) or an LR frame in [0, 1], so it must NOT round: an
        LR frame rounded to integers is a binary picture, and the residual taken against it read as a 99.6%
        difference on every depth the first time this ran.
        """
        import torch
        import torch.nn.functional as F
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            return rgb8
        h, w = int(rgb8.shape[-2]), int(rgb8.shape[-1])
        ys = torch.arange(h, dtype=torch.float32, device=rgb8.device) - dy
        xs = torch.arange(w, dtype=torch.float32, device=rgb8.device) - dx
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack(((gx / max(1, w - 1)) * 2.0 - 1.0,
                            (gy / max(1, h - 1)) * 2.0 - 1.0), dim=-1).unsqueeze(0)
        return F.grid_sample(rgb8.float(), grid, mode="bilinear", padding_mode="border",
                             align_corners=True)

    def _calibrate_gate(self, hr_frame, lr_tensor=None):
        """Feed the auto tuner once per rendered frame: the gate's LR delta is free (it was
        just computed) and the HR delta costs one 1/8 luma pool of the output."""
        import torch
        import torch.nn.functional as F        # no clone: the frame already owns the tensor and this runs before it is handed on
        tensor = getattr(hr_frame, "_tensor", None)
        block = 32 * max(1, int(self.modelScale or 1))
        # stride-2 subsample first: the statistic is a block mean, so halving the grid changes
        # it by well under a level while cutting the read by 4x
        raw_payload = getattr(hr_frame, "_is_raw_payload", None)
        if tensor is not None and callable(raw_payload) and raw_payload():
            # the tail wrote the pipe payload itself: the Y plane IS the luma, no decode needed
            h, w = int(hr_frame.height), int(hr_frame.width)
            luma = tensor[: h * w].view(1, 1, h, w).float() / 255.0
            luma = luma[:, :, ::2, ::2]
        else:
            if tensor is None:
                tensor = hr_frame.get_frame_tensor()
            luma = tensor[:, :, ::2, ::2].mean(dim=1, keepdim=True).float()
        k = max(1, block // 16)
        grid = F.avg_pool2d(F.avg_pool2d(luma, 8), k, ceil_mode=True) * 255.0
        # The tuner has to score a candidate the way the gate will actually use it: a frame
        # may be served from a reference up to `max_chain` frames old, and that is where the
        # visible error comes from. Measured on the film clip at threshold 5.0 with chain 4,
        # the worst frames were 34.7 dB while a single-step model predicted "p90 error under
        # 2 levels". So keep the recent grids and take the worst delta over every chain depth
        # the gate can reach.
        history = getattr(self, "_hr_history", None)
        if history is None:
            history = self._hr_history = []
        # The gate drops its reference at a scene cut, so a frame in the next shot is never served
        # from the previous one. The tuner's history has to reset at the same frames, or its
        # "two frames back" delta measures reusing across the cut - a configuration the gate does
        # not have. Measured on Chainsaw Man ep01: with the history spanning cuts, calm frames read
        # 0.2 at depth 1 and 16-35 at depths 2-4, so the chain was pinned to 1 on every title whose
        # first 16 frames contain a cut, and forcing chain 4 by hand measured 0.005% (the same as
        # chain 1) at 1.7x. With the reset, the depths describe what the chain can actually do.
        if getattr(self.temporalReuse, "last_scene_cut", False):
            history.clear()
        depth = int(getattr(self.temporalReuse, "max_chain", 0) or 0)
        # The acceptance statistic, on the same calibration frames and for free: the tuner has been
        # certifying a block-mean proxy (2 levels at depth 1, 12 deeper) while the pictures are
        # judged by "share of pixels more than 8 levels off in any RGB channel, worst frame of the
        # sample". Two instruments, so a rule that "proved" the error could still fail the bar.
        accept = []
        if not hasattr(self, "_accept_pixel"):
            self._accept_pixel = []
            self._accept_emitted = []
        frames = getattr(self, "_hr_rgb8", None)
        if frames is None:
            frames = self._hr_rgb8 = []
        # The acceptance estimate needs an RGB tensor. A packed yuv420p payload is not one; luma
        # still certifies the threshold, because `AutoGateTuner._uses_acceptance` falls back to the
        # proxy instrument when no acceptance samples arrive.
        rgb_capable = tensor is not None and tensor.dim() == 4 and tensor.shape[1] >= 3
        rgb8 = None
        if rgb_capable:
            rgb8 = (tensor[:, :, ::2, ::2].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            coarse = str(getattr(self, "temporalReuseStatistic", "")) == "coarse"
            # At the coarse statistic the acceptance statistic is taken at the SAME scale as the decision.
            # Otherwise the certifier counts the scan's registration and the dust dots as damage - the very
            # difference the decision was built to ignore - and no threshold can ever pass: measured on the
            # denoised Pink Panther, a reuse the gate accepted at the coarse scale reads 1.5% of pixels at the
            # pixel scale of which 1.1% is dust dots, against a 0.1% bar.
            sigma = (getattr(self.temporalReuse, "coarse_sigma", 3.0) * float(self.modelScale or 1)) / 2.0
            # What a reuse at distance d actually EMITS, not what the stale frame costs: the cached output
            # moved by the translation the gate measured for that distance, plus the LR residual that the
            # corrector adds (upscaled the way it does it). Both halves matter and they are separable:
            # measured on the denoised Pink Panther against the fresh model output at the coarse scale, the
            # stale frame reads 0.343%, the moved one 0.181%, and moved+residual 0.000% (5 consecutive pairs
            # of a real render pair). Without this the certifier prices the verbatim fallback and refuses
            # material the emission handles - 0.28-0.40% against a 0.1% bar at depth 1.
            shifts = getattr(self, "_hr_shift_steps", None)
            if shifts is None:
                shifts = self._hr_shift_steps = []
            shift = tuple(getattr(self.temporalReuse, "last_shift_step", (0.0, 0.0)) or (0.0, 0.0))
            shifts.append((float(shift[0]), float(shift[1])))
            if len(shifts) > max(1, depth) + 1:
                del shifts[:-(max(1, depth) + 1)]
            lr_window = self._lr_history(lr_tensor, depth)
            # LR pixels -> the stride-2 acceptance grid of the HR output
            to_grid = float(self.modelScale or 1) / 2.0
            for distance, past in enumerate(reversed(frames[-max(depth, 1):]), start=1):
                pixel_delta = (rgb8.to(torch.int16) - past.to(torch.int16)).abs().max(dim=1).values
                pixel_share = float((pixel_delta > 8).float().mean()) * 100.0
                self._accept_pixel.append(pixel_share)
                del self._accept_pixel[:-512]
                if coarse:
                    accumulated = (sum(s[0] for s in shifts[-distance:]),
                                   sum(s[1] for s in shifts[-distance:]))
                    moved = self._accept_shift(past, accumulated[0] * to_grid, accumulated[1] * to_grid)
                    base_lr = lr_window[distance] if len(lr_window) > distance else None
                    if base_lr is not None:
                        aligned = self._accept_shift(base_lr, accumulated[0], accumulated[1])
                        residual = (lr_tensor - aligned).float()
                        if abs(to_grid - 1.0) > 1e-6:
                            residual = torch.nn.functional.interpolate(
                                residual, scale_factor=to_grid, mode="nearest")
                        moved = moved + residual * 255.0
                    delta = (self._accept_lowpass(rgb8, sigma).to(torch.int16)
                             - self._accept_lowpass(moved.clamp(0, 255), sigma).to(torch.int16)).abs().max(dim=1).values
                else:
                    delta = pixel_delta
                accept.append(float((delta > 8).float().mean()) * 100.0)
                if coarse and moved is not None:
                    # the number the OLD bar would judge, on the emission rather than on the stale frame:
                    # dust dots plus whatever registration the warp left. Reported, never certified.
                    emitted = float(((moved - rgb8).abs().max(dim=1).values > 8).float().mean()) * 100.0
                    self._accept_emitted.append(emitted)
                    del self._accept_emitted[:-512]
        elif not getattr(self, "_calib_rgb_skipped", False):
            log("auto gate: the output frame is a packed yuv420p payload, so the acceptance estimate (share of "
                "pixels >8 levels in RGB) is not computed on it; the luma grids still certify the threshold")
            self._calib_rgb_skipped = True
        if history:
            # one delta per chain depth, so the tuner can certify "two frames deep" when
            # "four" is too stale rather than throwing the gate away
            deltas = [float(abs(grid - past).max().item())
                      for past in reversed(history[-max(depth, 1):])]
            lr_delta = float(getattr(self.temporalReuse, "last_delta", 0.0) or 0.0)
            self.autoTuner.add(lr_delta, deltas, accept)
        if os.environ.get("RVE_CALIB_DEBUG") == "1":
            log(f"calib: depth {depth}, hr frames {len(frames)}, accept {len(accept)}, "
                f"lr {float(getattr(self.temporalReuse, 'last_delta', 0.0) or 0.0):.2f}")
        if rgb8 is not None:
            frames.append(rgb8)
            if len(frames) > max(1, depth):
                del frames[:-max(1, depth)]
        history.append(grid)
        if len(history) > max(1, depth):
            del history[:-max(1, depth)]
        self._hr_grid_prev = grid
        self._apply_auto_gate_choice()

    def _apply_auto_gate_choice(self) -> None:
        """Apply the tuner's certification to the live gate, once it is ready.

        The tuner never ENABLES the per-pixel veto (`AutoGateTuner.veto` is None by design: on grainy film a
        single pixel above the threshold destroys reuse), so assigning `pixel_veto = tuner.veto`
        unconditionally would also ERASE an explicit `--temporal_reuse_pixel_veto N`. The caller's veto
        survives; the tuner may still impose one when it actually certified one of its own.
        """
        tuner = getattr(self, "autoTuner", None)
        if tuner is None or not tuner.ready:
            return
        if tuner.chosen is None:
            # quality preset "best": the tuner could not certify any threshold on this
            # content, so stop reusing frames entirely rather than pick the least-bad one
            log(tuner.stats())
            self.temporalReuse = None
            self.autoTuner = None
            self.temporalCorrection = None
            return
        self.temporalReuse.threshold = tuner.chosen
        if tuner.veto is not None:
            self.temporalReuse.pixel_veto = tuner.veto
        if tuner.chosen_chain:
            self.temporalReuse.max_chain = int(tuner.chosen_chain)
        log(tuner.stats())
        # The pixel-scale number is reported as what it is - dust dots and the scan's registration -
        # beside the coarse one that decided. It is not a bar.
        if self._accept_pixel and str(getattr(self, "temporalReuseStatistic", "")) == "coarse":
            stale = sorted(self._accept_pixel)
            total = len(stale)
            emitted = sorted(getattr(self, "_accept_emitted", []))
            tail = ""
            if emitted:
                tail = (f"; the EMISSION itself reads {emitted[len(emitted) // 2]:.3f}% median, "
                        f"{emitted[-1]:.3f}% worst")
            log(f"auto gate: at the PIXEL scale the stale frame reads {stale[total // 2]:.3f}% of pixels "
                f"above 8 levels (worst {stale[-1]:.3f}% over {total} samples){tail} - dust dots and the "
                f"scan's registration, which the coarse certification is built to ignore")

    def _reuse_picture(self, source_frame, lr_tensor):
        """The picture a REUSE emits: the cached one, NAMED by the source frame it stands for.

        The cached picture carries the pts of the frame it was rendered from. Emitting that name made the CFR filler
        read every reuse as a hole and insert a held duplicate: measured on a 493-frame CFR source with temporal
        reuse on - 630 output frames, 142 reuses, 137 extra, and a `.srcpts` that stepped BACKWARD 107 times. The
        picture stands FOR this source moment, so this is its name.
        """
        from .utils.ReuseTime import stamp_reuse

        return stamp_reuse(source_frame, self._reuse_frame(lr_tensor))

    def _reuse_frame(self, lr_tensor):
        """The frame a reuse emits: the last rendered frame plus the correction for what changed.

        Falls back to the verbatim reference - exactly the old behaviour - whenever the corrector has no pair to
        work from (first frame, seek, a shape change) or raises. A correction must never be able to break a render.
        """
        cached = self._lastRenderedFrame
        if self.temporalCorrection is None or lr_tensor is None:
            return cached
        # the gate's geometry, applied before the photometric residual: the cached picture is moved onto this
        # frame first, so the residual is not asked to undo a sub-pixel wobble it can only approximate (and
        # so the drawing does not stay where the previous frame put it).
        shift = getattr(self.temporalReuse, "last_shift_step", (0.0, 0.0))
        if self.temporalReuseWarp and shift and (abs(shift[0]) + abs(shift[1]) > 0.0):
            try:
                self.temporalCorrection.align(float(shift[0]), float(shift[1]))
            except Exception as exc:      # geometry must never break a render either
                log(f"reuse alignment failed ({exc}); this reuse keeps the previous geometry")
        try:
            corrected = self.temporalCorrection.correct(lr_tensor)
        except Exception as exc:
            log(f"reuse correction failed ({exc}); reuses emit verbatim for the rest of this render")
            self.temporalCorrection = None
            return cached
        if corrected is None:
            return cached
        from .utils.Frame import Frame
        frame = Frame(cached.backend, cached.width, cached.height, device=cached.device,
                      gpu_id=cached.gpu_id, hdr_mode=cached.hdr_mode, dtype=cached.dtype)
        # This tree's Frame may not carry the wider payload/identity fields ours gained in later
        # slices; copy the ones it has, and keep the identity through the method when present.
        for _attr in ("yuv10_output", "yuv8_output", "high_bitdepth"):
            if hasattr(cached, _attr):
                setattr(frame, _attr, getattr(cached, _attr))
        carry = getattr(frame, "carry_identity_from", None)
        if callable(carry):
            carry(cached)
        elif hasattr(cached, "pts"):
            frame.pts = cached.pts
        # same stream as the correction's ops, so the ordering is preserved without a device barrier
        frame.set_frame_tensor(corrected, sync=False)
        return frame

    def upscalePytorchObject(self, modelPath=None):
        from .pytorch.UpscaleTorch import UpscalePytorch
        return UpscalePytorch(
            modelPath,
            device=self.device,
            precision=self.precision,
            width=self.width,
            height=self.height,
            backend=self.backend,
            tilesize=self.tilesize,
            gpu_id=self.pytorch_gpu_id,
            trt_optimization_level=self.trt_optimization_level,
            hdr_mode=self.hdr_mode,
            trt_static_shape= not self.trt_dynamic_shapes,
        )
    
    def upscaleNCNNObject(self, scale=None, modelPath=None):
        from .ncnn.UpscaleNCNN import UpscaleNCNN
        path, last_folder = os.path.split(modelPath)
        modelPath = os.path.join(path, last_folder, last_folder)
        return UpscaleNCNN(
            modelPath=modelPath,
            num_threads=1,
            scale=self.upscaleTimes if scale is None else scale,
            gpuid=self.ncnn_gpu_id,  # might have this be a setting
            width=self.width,
            height=self.height,
            tilesize=self.tilesize,
        )
    def upscaleONNXObject(self, scale=None, modelPath=None):
        from .onnx.UpscaleONNX import UpscaleONNX
        return UpscaleONNX(
            modelPath=modelPath,
            deviceID=self.pytorch_gpu_id,
            precision=self.precision,
            width=self.width,
            height=self.height,
            scale=self.upscaleTimes if scale is None else scale,
            hdr_mode=self.hdr_mode,
        )


    def setupExtraRestoration(self, modelPath):
        log("Setting up Extra Restoration")
        if self.backend == "pytorch" or self.backend == "tensorrt":
            return self.upscalePytorchObject(modelPath)
        
        if self.backend == "ncnn":
            return self.upscaleNCNNObject(scale=1, modelPath=modelPath)

    def setupUpscale(self):
        log("Setting up Upscale")
        if self.backend == "pytorch" or self.backend == "tensorrt":

            self.upscaleOption = self.upscalePytorchObject(self.upscaleModel)
            self.modelScale = self.upscaleOption.getScale() 
            

        if self.backend == "ncnn":
            from .ncnn.UpscaleNCNN import getNCNNScale

            self.modelScale = getNCNNScale(modelPath=self.upscaleModel)
            
            self.upscaleOption = self.upscaleNCNNObject(scale=self.modelScale, modelPath=self.upscaleModel)

        if self.backend == "directml":  # i dont want to work with this shit
            from .onnx.UpscaleONNX import UpscaleONNX
            self.modelScale = UpscaleONNX.getModelScale(self.upscaleModel)
            
            self.upscaleOption = UpscaleONNX(
                modelPath=self.upscaleModel,
                precision=self.precision,
                width=self.width,
                height=self.height,
                scale=self.modelScale
            )
        self.upscaleTimes = self.modelScale if not self.override_upscale_scale else self.override_upscale_scale
        


    def setupInterpolate(self):
        log("Setting up Interpolation")
        self.sceneDetect = SceneDetect(
            sceneChangeMethod=self.sceneDetectMethod,
            sceneChangeSensitivity=self.sceneDetectSensitivty,
            width=self.width,
            height=self.height,
            model_path=self.sceneDetectModelPath,
            model_backend=self.backend,
            model_dtype=self.precision,
            model_device=self.device,
            model_gpu_id=self.pytorch_gpu_id if self.backend in ["pytorch","tensorrt"] else self.ncnn_gpu_id,
        )
        if self.sceneDetectMethod != "none":
            log("Scene Detection Enabled")

        else:
            log("Scene Detection Disabled")

        if self.backend == "ncnn":
            from .ncnn.InterpolateNCNN import InterpolateRIFENCNN

            self.interpolateOption = InterpolateRIFENCNN(
                interpolateModelPath=self.interpolateModel,
                width=self.width,
                height=self.height,
                gpuid=self.ncnn_gpu_id,
                max_timestep=self.maxTimestep,
                interpolateFactor=self.ceilInterpolateFactor,
                hdr_mode=self.hdr_mode,
            )

        if self.backend == "pytorch" or self.backend == "tensorrt":
            from .pytorch.InterpolateTorch import InterpolateFactory

            self.interpolateOption = InterpolateFactory.build_interpolation_method(
                self.interpolateModel,
                self.backend,
                self.drba,
            )(
                modelPath=self.interpolateModel,
                ceilInterpolateFactor=self.ceilInterpolateFactor,
                width=self.width,
                height=self.height,
                device=self.device,
                dtype=self.precision,
                backend=self.backend,
                gpu_id=self.pytorch_gpu_id,
                UHDMode=self.UHD_mode,
                drba=self.drba,
                trt_optimization_level=self.trt_optimization_level,
                ensemble=self.ensemble,
                dynamicScaledOpticalFlow=self.dynamic_scaled_optical_flow,
                max_timestep=self.maxTimestep,
                hdr_mode=self.hdr_mode,
                trt_static_shape= not self.trt_dynamic_shapes,  # if dynamic shapes are enabled, we have to set the static shape to false (default is true in the model
            )