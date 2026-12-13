
from src.models import VideoEncoderCatalog as catalog


class FFMpegCommand:
    def __init__(self,
                 video_encoder: str,
                 video_encoder_speed: str,
                 video_quality: str,
                 video_pixel_format: str,
                 hdr_mode: bool,
                 color_space: str,
                 color_primaries: str,
                 color_transfer: str,
                 video_tune: str = ""):
        self._video_encoder = video_encoder
        self._video_encoder_speed = video_encoder_speed
        self._video_quality = video_quality
        self._video_pixel_format = video_pixel_format
        self._hdr_mode = hdr_mode
        self._color_space = color_space
        self._color_primaries = color_primaries
        self._color_transfer = color_transfer
        self._video_tune = video_tune
    
    def _get_video_quality(self, 
                           quality: str,
                           lossless_crf: int = 0,
                           ultra_crf: int = 10,
                           very_high_crf: int = 15,
                           high_crf: int = 18,
                           medium_crf: int = 23,
                           low_crf: int = 28,) -> int:
        match quality:
            case "Lossless":
                return lossless_crf
            case "Ultra":
                return ultra_crf
            case "Very_High":
                return very_high_crf
            case "High":
                return high_crf
            case "Medium":
                return medium_crf
            case "Low":
                return low_crf
            case _:
                return medium_crf
    
    def build_command(self):
        command = []
        # These three are the encoder's own SEI, never output options. After `-i` they tell ffmpeg the
        # OUTPUT must be that space, so it inserts a swscale matrix conversion of every frame - measured
        # 2026-12-08, bundled ffmpeg: `auto_scale_0` plus a per-frame RGB round trip on an untagged pipe,
        # and no filter at all without the flag. The pipe's tags are declared on the INPUT side by
        # `FFmpegBuffers._color_tags()`, which is where the container reads them from.
        encoder_params = ":hdr-opt=1:"
        if self._color_primaries is not None:
            encoder_params += f":colorprim={self._color_primaries}:"
        if self._color_transfer is not None:
            encoder_params += f":transfer={self._color_transfer}:"
        if self._color_space is not None:
            encoder_params += f":colormatrix={self._color_space}:"
        
        
        if len(encoder_params) > 3:
            encoder_params = encoder_params[1:-1].replace("::", ":") # remove leading and trailing colons

        # One spelling for the table and the match: a stored value carrying a hardware hint
        # (`av1_nvenc (40 series and up)`) reaches the same arm as its bare name, so the row's own value
        # can be passed straight through (the catalog resolves either spelling).
        codec = catalog.key(self._video_encoder)
        match codec:
            case "libx264":
                command +=["-c:v","libx264"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)
                if self._hdr_mode:
                    command += ["-x264-params", f'"{encoder_params}"']
                if self._video_quality == "Lossless":
                    command += ["-qp", "0"]
                
                
            case "libx265":
                command +=["-c:v","libx265"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)
                if self._hdr_mode:
                    if self._video_quality == "Lossless":
                        encoder_params += ":lossless=1"
                    command += ["-x265-params", f'"{encoder_params}"']
                elif self._video_quality == "Lossless":
                    command += ["-x265-params", "lossless=1"]
                
            case "vp9":
                command +=["-c:v","libvpx-vp9"]
                command +=["-crf", str(self._get_video_quality(self._video_quality, high_crf=20, medium_crf=30, low_crf=40))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)

            case "av1":
                command +=["-c:v","libsvtav1"]
                command +=["-crf", str(self._get_video_quality(self._video_quality, high_crf=20, medium_crf=30, low_crf=40))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                    
            case "ffv1":
                command +=["-c:v","ffv1"]
                
            case "utvideo":
                command +=["-c:v","utvideo"]
                match self._video_quality:
                    case "Lossless":
                        command +=["-compression_level","0"]
                    case "Ultra":
                        command +=["-compression_level","1"]
                    case "Very_High":
                        command +=["-compression_level","2"]
                    case "High":
                        command +=["-compression_level","3"]
                    case "Medium":
                        command +=["-compression_level","4"]
                    case "Low":
                        command +=["-compression_level","5"]

            case "prores":
                command +=["-c:v","prores_ks"]
                match self._video_quality:
                    case "Lossless":
                        command +=["-profile:v","5"]
                    case "Ultra":
                        command +=["-profile:v","4"]
                    case "Very_High":
                        command +=["-profile:v","3"]
                    case "High":
                        command +=["-profile:v","2"]
                    case "Medium":
                        command +=["-profile:v","1"]
                    case "Low":
                        command +=["-profile:v","0"]
                        
            case "x264_vulkan":
                command +=['-init_hw_device', 'vulkan=vkdev:0', '-filter_hw_device', 'vkdev', '-filter:v', f'format={self._video_pixel_format},hwupload']
                command +=["-c:v","h264_vulkan"]
                command +=["-quality","0"]

            case "x264_nvenc":
                command +=["-c:v","h264_nvenc"]
                command +=["-cq:v", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)


            case "x265_nvenc":
                command +=["-c:v","hevc_nvenc"]
                command +=["-cq:v", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)
            case "av1_nvenc":
                command +=["-c:v","av1_nvenc"]
                command +=["-cq:v", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
                command += catalog.tune_args(self._video_encoder, self._video_tune)
                
            case "x264_vaapi":
                command +=['-init_hw_device', 'vaapi=va:/dev/dri/renderD128', '-filter_hw_device', 'vaapi', '-filter:v', f'format={self._video_pixel_format},hwupload']
                command +=["-c:v","h264_vaapi"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "x265_vaapi":
                command +=['-init_hw_device', 'vaapi=va:/dev/dri/renderD128', '-filter_hw_device', 'vaapi', '-filter:v', f'format={self._video_pixel_format},hwupload']
                command +=["-c:v","hevc_vaapi"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "av1_vaapi":
                command +=["-c:v","av1_vaapi"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)

            case "h264_qsv":
                command +=['-init_hw_device', 'qsv=qsdev:0', '-filter_hw_device', 'qsdev', '-filter:v', f'format={self._video_pixel_format},hwupload']
                command +=["-c:v","h264_qsv"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "hevc_qsv":
                command +=['-init_hw_device', 'qsv=qsdev:0', '-filter_hw_device', 'qsdev', '-filter:v', f'format={self._video_pixel_format},hwupload']
                command +=["-c:v","hevc_qsv"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "av1_qsv":
                command +=["-c:v","av1_qsv"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)

            case "h264_amf":
                command +=["-c:v","h264_amf"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "hevc_amf" | "h265_amf":
                command +=["-c:v","hevc_amf"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case "av1_amf":
                command +=["-c:v","av1_amf"]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
                command += catalog.option_args(self._video_encoder, self._video_encoder_speed)
            case _:
                command +=["-c:v", self._video_encoder]
                command +=["-crf", str(self._get_video_quality(self._video_quality))]
        
        command += ["-pix_fmt",self._video_pixel_format]

        # Audio and subtitles are COPIED, always (owner, 2026-11-24: "аудио и сабы то нахуя настраивать? выкинуть
        # контролы - просто copy делать"). The video is what this app re-encodes; a copied track can neither lose
        # quality nor drift. One consequence to know: a codec the target container cannot carry (FLAC/Opus into mp4)
        # makes the muxer refuse at the end of the render - the default container is mkv, which carries everything.
        command += ["-c:a", "copy"]
        command += ["-c:s", "copy"]

        return command

