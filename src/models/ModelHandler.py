import json
import os
import threading
from dataclasses import dataclass

from ..Util import createDirectory, log, errorAndLog
from ..constants import CUSTOM_MODELS_PATH
from ..ui.dialogs.QTcustom import RegularQTPopup
from ..ui.text import i18n

"""
Key value pairs of the model name in the GUI
Data inside the tuple:
[0] = file in models directory
[1] = file to download
[2] = upscale times
[3] = arch
"""
_RAW_ncnnInterpolate = {
    "RIFE 4.6 (Fastest Model)": ("rife-v4.6", "rife-v4.6.tar.gz", 1, "rife46"),
    "RIFE 4.7 (Smoothest Model)": ("rife-v4.7", "rife-v4.7.tar.gz", 1, "rife47"),
    "RIFE 4.15": ("rife-v4.15", "rife-v4.15.tar.gz", 1, "rife413"),
    "RIFE 4.18 (Realistic)": (
        "rife-v4.18",
        "rife-v4.18.tar.gz",
        1,
        "rife413",
    ),
    "RIFE 4.22 (Slow, Animation)": (
        "rife-v4.22",
        "rife-v4.22.tar.gz",
        1,
        "rife421",
    ),
    "RIFE 4.22-lite (Latest LITE model)": (
        "rife-v4.22-lite",
        "rife-v4.22-lite.tar.gz",
        1,
        "rife422-lite",
    ),
    "RIFE 4.25": (
        "rife-v4.25",
        "rife-v4.25.tar.gz",
        1,
        "rife425",
    ),
    "RIFE 4.26 Heavy (Slowest RIFE Model, Animation)": (
        "rife-v4.26-heavy",
        "rife-v4.26-heavy.tar.gz",
        1,
        "rife425-heavy",
    ),
    "RIFE 4.26 (Latest General Model, Recommended)": (
        "rife-v4.26",
        "rife-v4.26.tar.gz",
        1,
        "rife425",
    ),
}
_RAW_pytorchInterpolate = {
    "GMFSS (Slow Model, Animation/Realistic)": ("GMFSS.pkl", "GMFSS.pkl", 1, "gmfss"),
    "GMFSS Pro (Slow Model, Animation/Realistic) (Helps with text warping)": (
        "GMFSS_PRO.pkl",
        "GMFSS_PRO.pkl",
        1,
        "gmfss",
    ),
    "GIMM (Slow Model, Realistic/General)": (
        "GIMMVFI_RAFT.pth",
        "GIMMVFI_RAFT.pth",
        1,
        "gimm",
    ),
    
    "IFRNet (Fast Model, Realistic only)": (
        "IFRNet_Vimeo90K.pth",
        "IFRNet_Vimeo90K.pth",
        1,
        "ifrnet",
    ),
    "RIFE 4.6 (Fastest Model)": ("rife4.6.pkl", "rife4.6.pkl", 1, "rife46"),
    "RIFE 4.7 (Smoothest Model)": ("rife4.7.pkl", "rife4.7.pkl", 1, "rife47"),
    "RIFE 4.15": ("rife4.15.pkl", "rife4.15.pkl", 1, "rife413"),
    "RIFE 4.18 (Realistic)": (
        "rife4.18.pkl",
        "rife4.18.pkl",
        1,
        "rife413",
    ),
    "RIFE 4.22 (Slow, Animation)": (
        "rife4.22.pkl",
        "rife4.22.pkl",
        1,
        "rife421",
    ),
    "RIFE 4.22-lite (Latest LITE model)": (
        "rife4.22-lite.pkl",
        "rife4.22-lite.pkl",
        1,
        "rife422-lite",
    ),
    "RIFE 4.25": (
        "rife4.25.pkl",
        "rife4.25.pkl",
        1,
        "rife425",
    ),
    "RIFE 4.26 Heavy (Slowest RIFE Model, Animation)": (
        "rife4.26.heavy.pkl",
        "rife4.26.heavy.pkl",
        1,
        "rife425-heavy",
    ),
    "RIFE 4.26 (Latest General Model, Recommended)": (
        "rife4.26.pkl",
        "rife4.26.pkl",
        1,
        "rife425",
    ),
}
_RAW_tensorrtInterpolate = {
    "GMFSS (Slow Model, Animation)": ("GMFSS.pkl", "GMFSS.pkl", 1, "gmfss"),
    "GMFSS Pro (Slow Model, Animation) (Helps with text warping)": (
        "GMFSS_PRO.pkl",
        "GMFSS_PRO.pkl",
        1,
        "gmfss",
    ),
    "RIFE 4.6 (Fastest Model)": ("rife4.6.pkl", "rife4.6.pkl", 1, "rife46"),
    "RIFE 4.7 (Smoothest Model)": ("rife4.7.pkl", "rife4.7.pkl", 1, "rife47"),
    "RIFE 4.15": ("rife4.15.pkl", "rife4.15.pkl", 1, "rife413"),
    "RIFE 4.18 (Realistic)": (
        "rife4.18.pkl",
        "rife4.18.pkl",
        1,
        "rife413",
    ),
    "RIFE 4.22 (Slow, Animation)": (
        "rife4.22.pkl",
        "rife4.22.pkl",
        1,
        "rife421",
    ),
    "RIFE 4.22-lite (Latest LITE model)": (
        "rife4.22-lite.pkl",
        "rife4.22-lite.pkl",
        1,
        "rife422-lite",
    ),
    "RIFE 4.25": (
        "rife4.25.pkl",
        "rife4.25.pkl",
        1,
        "rife425",
    ),
    "RIFE 4.26 Heavy (Slowest RIFE Model, Animation)": (
        "rife4.26.heavy.pkl",
        "rife4.26.heavy.pkl",
        1,
        "rife425-heavy",
    ),
    "RIFE 4.26 (Latest General Model, Recommended)": (
        "rife4.26.pkl",
        "rife4.26.pkl",
        1,
        "rife425",
    ),
}
_RAW_ncnnUpscale = {
    
    
    "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_weak",
        "4xNomos8k_span_otf_weak.tar.gz",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Medium Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_medium",
        "4xNomos8k_span_otf_medium.tar.gz",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Low Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_strong",
        "4xNomos8k_span_otf_strong.tar.gz",
        4,
        "SPAN",
    ),
    "OpenProteus (Realistic) (HD Input) (2X) (Fast)": (
        "2x_OpenProteus_Compact_i2_70K",
        "2x_OpenProteus_Compact_i2_70K.tar.gz",
        2,
        "Compact",
    ),
    "RealCUGAN Pro (Animation) (2X) (Slow)": (
        "up2x-conservative",
        "up2x-conservative.tar.gz",
        2,
        "compact",
    ),
    "RealCUGAN Pro (Animation) (3X) (Slow)": (
        "up3x-conservative",
        "up2x-conservative.tar.gz",
        3,
        "compact",
    ),
    "RealisticVideo (4X) (Fast)": (
        "realesr-general-x4v3",
        "realesr-general-x4v3.tar.gz",
        4,
        "Compact",
    ),
    
    "JaNai V2 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_V2_Compact_36k",
        "2x_AnimeJaNai_V2_Compact_36k.tar.gz",
        2,
        "Compact",
    ),
    "JaNai V3 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k",
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.tar.gz",
        2,
        "Compact",
    ),
    "Spanimation (Animation) (2X) (Fast)": (
        "2x_ModernSpanimationV2",
        "2x_ModernSpanimationV2.tar.gz",
        2,
        "SPAN",
    ),
    "ESRGAN AnimeVideo V3 (Animation) (2X) (Fast)": (
        "realesr-animevideov3-x2",
        "realesr-animevideov3-x2.tar.gz",
        2,
        "compact",
    ),
    "AniSD (Old Animation) (High Quality Source) (2X) (Fast)": (
        "2x_AniSD_G6i1_SPAN_215K.ncnn",
        "2x_AniSD_G6i1_SPAN_215K.ncnn.tar.gz",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Medium Quality Source) (2X) (Fast)": (
        "2x_AniSD_AC_G6i2b_SPAN_190K.ncnn",
        "2x_AniSD_AC_G6i2b_SPAN_190K.ncnn.tar.gz",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Low Quality Source) (2X) (Fast)": (
        "2x_AniSD_DC_SPAN_92500.ncnn",
        "2x_AniSD_DC_SPAN_92500.ncnn.tar.gz",
        2,
        "SPAN",
    ),
    "ESRGAN AnimeVideo V3 (Animation) (3X) (Fast)": (
        "realesr-animevideov3-x3",
        "realesr-animevideov3-x3.tar.gz",
        3,
        "compact",
    ),
    "ESRGAN AnimeVideo V3 (Animation) (4X) (Fast)": (
        "realesr-animevideov3-x4",
        "realesr-animevideov3-x4.tar.gz",
        4,
        "compact",
    ),
    "ESRGAN Plus (General Model) (4X) (Slow)": (
        "realesrgan-x4plus",
        "realesrgan-x4plus.tar.gz",
        4,
        "esrgan",
    ),
    "ESRGAN Plus (Animation Model) (4X) (Slow)": (
        "realesrgan-x4plus-anime",
        "realesrgan-x4plus-anime.tar.gz",
        4,
        "esrgan",
    ),
}

_RAW_pytorchUpscale = {
    
    "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_weak_no_update_params.pth",
        "4xNomos8k_span_otf_weak_no_update_params.pth",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Medium Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_medium_no_update_params.pth",
        "4xNomos8k_span_otf_medium_no_update_params.pth",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Low Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_strong_no_update_params.pth",
        "4xNomos8k_span_otf_strong_no_update_params.pth",
        4,
        "SPAN",
    ),
    "OpenProteus (Realistic) (HD Input) (2X) (Fast)": (
        "2x_OpenProteus_Compact_i2_70K.pth",
        "2x_OpenProteus_Compact_i2_70K.pth",
        2,
        "Compact",
    ),
    "RealisticVideo (4X) (Fast)": (
        "realesr-general-x4v3.pth",
        "realesr-general-x4v3.pth",
        4,
        "Compact",
    ),
    
    "JaNai V2 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_V2_Compact_36k.pth",
        "2x_AnimeJaNai_V2_Compact_36k.pth",
        2,
        "Compact",
    ),
    "JaNai V3 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth",
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth",
        2,
        "Compact",
    ),
    "Sudo Shuffle SPAN (Animation) (2X) (Fast)": (
        "2xSudo_Shuffle_Span_no_update_params.pth",
        "2xSudo_Shuffle_Span_no_update_params.pth",
        2,
        "SPAN",
    ),
    "SPAN Spanimation V2 (Animation) (2X) (Fast)": (
        "2x_ModernSpanimationV2.pth",
        "2x_ModernSpanimationV2.pth",
        2,
        "SPAN",
    ),
    "SPANPlus Spanimation V3 (Animation) (2X) (Fast)": (
        "2x_ModernSpanimationV3.pth",
        "2x_ModernSpanimationV3.pth",
        2,
        "SPANPlus",
    ),
    "SPANPlus Dynamic BHI (Realistic) (2X) (Fast)": (
        "2x_BHI_SpanPlusDynamic_Light.pth",
        "2x_BHI_SpanPlusDynamic_Light.pth",
        2,
        "SPANPlus",
    ),
    "AniSD (Old Animation) (High Quality Source) (2X) (Fast)": (
        "2x_AniSD_G6i1_SPAN_215K.pth",
        "2x_AniSD_G6i1_SPAN_215K.pth",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Medium Quality Source) (2X) (Fast)": (
        "2x_AniSD_AC_G6i2b_SPAN_190K.pth",
        "2x_AniSD_AC_G6i2b_SPAN_190K.pth",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Low Quality Source) (2X) (Fast)": (
        "2x_AniSD_DC_SPAN_92500.pth",
        "2x_AniSD_DC_SPAN_92500.pth",
        2,
        "SPAN",
    ),
    "AnimeSR (Animation) (Low-High Quality Source) (4X) (Slow)": (
        "AnimeSR_v2.pth",
        "AnimeSR_v2.pth",
        4,
        "AnimeSR",
    ),
}

_RAW_tensorrtUpscale = {

    

    "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_weak_no_update_params.pth",
        "4xNomos8k_span_otf_weak_no_update_params.pth",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Medium Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_medium_no_update_params.pth",
        "4xNomos8k_span_otf_medium_no_update_params.pth",
        4,
        "SPAN",
    ),
    "Nomos8k (Realistic) (Low Quality Source) (4X) (Fast)": (
        "4xNomos8k_span_otf_strong_no_update_params.pth",
        "4xNomos8k_span_otf_strong_no_update_params.pth",
        4,
        "SPAN",
    ),

    "OpenProteus (Realistic) (HD Input) (2X) (Fast)": (
        "2x_OpenProteus_Compact_i2_70K.pth",
        "2x_OpenProteus_Compact_i2_70K.pth",
        2,
        "Compact",
    ),
    
    "RealisticVideo (4X) (Fast)": (
        "realesr-general-x4v3.pth",
        "realesr-general-x4v3.pth",
        4,
        "Compact",
    ),
    "JaNai V2 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_V2_Compact_36k.pth",
        "2x_AnimeJaNai_V2_Compact_36k.pth",
        2,
        "Compact",
    ),
    "JaNai V3 (Animation) (2X) (Fast)": (
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth",
        "2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k.pth",
        2,
        "Compact",
    ),
    "Spanimation V2 (Animation) (2X) (Fast)": (
        "2x_ModernSpanimationV2.pth",
        "2x_ModernSpanimationV2.pth",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (High Quality Source) (2X) (Fast)": (
        "2x_AniSD_G6i1_SPAN_215K.pth",
        "2x_AniSD_G6i1_SPAN_215K.pth",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Medium Quality Source) (2X) (Fast)": (
        "2x_AniSD_AC_G6i2b_SPAN_190K.pth",
        "2x_AniSD_AC_G6i2b_SPAN_190K.pth",
        2,
        "SPAN",
    ),
    "AniSD (Old Animation) (Low Quality Source) (2X) (Fast)": (
        "2x_AniSD_DC_SPAN_92500.pth",
        "2x_AniSD_DC_SPAN_92500.pth",
        2,
        "SPAN",
    ),

}

_RAW_ncnnDeblur = {
    "NAFNet GoPro (Deblur) (Slow)": (
        "nafnet_gopro1x.ncnn",
        "nafnet_gopro1x.ncnn.tar.gz",
        1,
        "nafnet",
    ),
}

_RAW_pytorchDeblur = {
    "NAFNet GoPro (Deblur) (Fast)": (
        "nafnet_gopro1x.pth",
        "nafnet_gopro1x.pth",
        1,
        "nafnet",
    ),
}

_RAW_tensorrtDeblur = {
    "NAFNet GoPro (Deblur) (Fast)": (
        "nafnet_gopro1x.pth",
        "nafnet_gopro1x.pth",
        1,
        "nafnet",
    ),
}
_RAW_ncnnDenoise = {
    "DNcnn (Fast)": (
        "dncnn_color_blind.pth.ncnn",
        "dncnn_color_blind.pth.ncnn.tar.gz",
        1,
        "scunet",
    )
}

_RAW_pytorchDenoise = {
    "DRUNET (Slow)": (
        "drunet_color.pth",
        "drunet_color.pth",
        "1",
        "drunet"
    ),
    "DNcnn (Fast)": (
        "dncnn_color_blind.pth",
        "dncnn_color_blind.pth",
        1,
        "scunet",
    ), 
    "SCUNet Color (Slow)": (
        "scunet_color_real_psnr.pth",
        "scunet_color_real_psnr.pth",
        1,
        "scunet",
    )
}

_RAW_tensorrtDenoise = {

    "DRUNET (Slow)": (
        "drunet_color.pth",
        "drunet_color.pth",
        "1",
        "drunet"
    ),
    "DNcnn (Fast)": (
        "dncnn_color_blind.pth",
        "dncnn_color_blind.pth",
        1,
        "scunet",
    ),
    "SCUNet Color (Slow)": (
        "scunet_color_real_psnr.pth",
        "scunet_color_real_psnr.pth",
        1,
        "scunet",
    ),
}
""""DeH264 RTMoSR Unshuffle (UltraFast)": (
        "1xDeH264_RTMoSR_Unshuffle.ncnn",
        "1xDeH264_RTMoSR_Unshuffle.ncnn.tar.gz",
        1,
        "RTMoSR",
    ),"""
_RAW_ncnnDecompress = {
    "DeH264 SuperUltraCompact (UltraFast) (High/Medium Quality Source)": (
        "deH264_SuperUltraCompact.safetensors_torch.float16.ncnn",
        "deH264_SuperUltraCompact.safetensors_torch.float16.ncnn.tar.gz",
        1,
        "SuperUltraCompact",
    ),
    "DeH264 SPAN (Fast) (Medium/Low Quality Source)": (
        "1x_DeH264_SPAN.ncnn",
        "1x_DeH264_SPAN.ncnn.tar.gz",
        1,
        "SPAN",
    ),

    "DeH264 RTMoSR (Fast) (High/Medium Quality Source)": (
        "1xDeH264_RTMoSR.ncnn",
        "1xDeH264_RTMoSR.ncnn.tar.gz",
        1,
        "RTMoSR",
    ),

    
}
_RAW_pytorchDecompress = {
    "DeH264 SuperUltraCompact (UltraFast) (High/Medium Quality Source)": (
        "deH264_SuperUltraCompact.safetensors",
        "deH264_SuperUltraCompact.safetensors",
        1,
        "SuperUltraCompact",
    ),
    "DeH264 RTMoSR (Fast) (High/Medium Quality Source)": (
        "1xDeH264_RTMoSR.pth",
        "1xDeH264_RTMoSR.pth",
        1,
        "RTMoSR",
    ),
    "DeH264 SPAN (Fast) (Medium/Low Quality Source)": (
        "1x_DeH264_SPAN.safetensors",
        "1x_DeH264_SPAN.safetensors",
        1,
        "SPAN",
    ),
    "DeH264 PLKSR (Very Slow) (Low Quality Source)": (
        "1xDeH264_realplksr.pth",
        "1xDeH264_realplksr.pth",
        1,
        "PLKSR",
    )
}
_RAW_tensorrtDecompress = {
    "DeH264 SuperUltraCompact (UltraFast) (High/Medium Quality Source)": (
        "deH264_SuperUltraCompact.safetensors",
        "deH264_SuperUltraCompact.safetensors",
        1,
        "SuperUltraCompact",
    ),

        "DeH264 RTMoSR (Fast) (High/Medium Quality Source)": (
        "1xDeH264_RTMoSR.pth",
        "1xDeH264_RTMoSR.pth",
        1,
        "RTMoSR",
    ),
    "DeH264 SPAN (Fast) (Medium/Low Quality Source)": (
        "1x_DeH264_SPAN.safetensors",
        "1x_DeH264_SPAN.safetensors",
        1,
        "SPAN",
    ),
    
}

_RAW_onnxInterpolate = {
    "RIFE 4.22 (Recommended Model)": (
        "rife422_v2_ensembleFalse_op20_clamp.onnx",
        "rife422_v2_ensembleFalse_op20_clamp.onnx",
        1,
        "rife422-lite",
    ),
}
_RAW_onnxUpscale = {
    "SPAN (Animation) (2X)": (
        "2x_ModernSpanimationV2_clamp_op20.onnx",
        "2x_ModernSpanimationV2_clamp_op20.onnx",
        2,
        "SPAN",
    ),
}
_RAW_pytorchSceneChange = {
    "sudo_maxxvit": (
        "sudo_maxxvit_scenedetect.pt",
        "sudo_maxxvit_scenedetect.pt",
        1,
        "sudo_maxxvit",
    ),
    "sudo_scene_detect": ( # efficientnet doesnt work too well, so im gonna use maxxvit until i figure out efficientnet issues
        "sudo_maxxvit_scenedetect.pt",
        "sudo_maxxvit_scenedetect.pt",
        1,
        "sudo_efficientnet",
    )
}
_RAW_ncnnSceneChange = {
    "sudo_scene_detect": (
        "sudo_efficientnet_scenedetect",
        "sudo_efficientnet_scenedetect.tar.gz",
        1,
        "sudo_efficientnet",
    )
}


# The shipped tables keep their established public names as aliases of the raw data tables. The raw
# tables hold the English source labels (source data); `getModels` publishes the translated display view.
ncnnInterpolateModels = _RAW_ncnnInterpolate
pytorchInterpolateModels = _RAW_pytorchInterpolate
tensorrtInterpolateModels = _RAW_tensorrtInterpolate
ncnnUpscaleModels = _RAW_ncnnUpscale
pytorchUpscaleModels = _RAW_pytorchUpscale
tensorrtUpscaleModels = _RAW_tensorrtUpscale
ncnnDeblurModels = _RAW_ncnnDeblur
pytorchDeblurModels = _RAW_pytorchDeblur
tensorrtDeblurModels = _RAW_tensorrtDeblur
ncnnDenoiseModels = _RAW_ncnnDenoise
pytorchDenoiseModels = _RAW_pytorchDenoise
tensorrtDenoiseModels = _RAW_tensorrtDenoise
ncnnDecompressModels = _RAW_ncnnDecompress
pytorchDecompressModels = _RAW_pytorchDecompress
tensorrtDecompressModels = _RAW_tensorrtDecompress
onnxInterpolateModels = _RAW_onnxInterpolate
onnxUpscaleModels = _RAW_onnxUpscale
pytorchSceneChangeModels = _RAW_pytorchSceneChange
ncnnSceneChangeModels = _RAW_ncnnSceneChange


# -- the user's models tree: one reader, published into the live tables in place -------------------------------
# The lists the combos are filled from are the module-level dicts `getModels` hands out by reference. They are built
# ONCE at import (that is why an import used to need a restart), so a re-scan must write into the SAME objects:
# replacing the globals would leave every caller holding the table it was given at startup.
#
# The shipped tables are kept apart from the live ones: a re-scan rebuilds a live table from its shipped set plus
# whatever is in the tree now, which is what makes a deleted file disappear and a re-imported name appear once.
_SHIPPED_PYTORCH_UPSCALE = dict(pytorchUpscaleModels)
_SHIPPED_TENSORRT_UPSCALE = dict(tensorrtUpscaleModels)
_SHIPPED_NCNN_UPSCALE = dict(ncnnUpscaleModels)

#: The live custom entries, the tables `_publishCustomModels` fills (kept as names for the glue that reads them).
customPytorchUpscaleModels: dict = {}
customNCNNUpscaleModels: dict = {}


def scanCustomModels(root: str | None = None) -> tuple[dict, dict]:
    """Read the custom-models tree and return `(pytorch_entries, ncnn_entries)`.

    `root` defaults to the app's own `CUSTOM_MODELS_PATH`; a caller may point the scan at another tree (the import
    tests do), so the reader is not welded to the shipped location. The rules are the ones the import has always
    had: a FILE ending in `.pth`/`.safetensors` is a PyTorch model, a DIRECTORY is an NCNN `.bin`+`.param` pair.
    """
    directory = CUSTOM_MODELS_PATH if root is None else root
    pytorch_entries: dict = {}
    ncnn_entries: dict = {}
    try:
        createDirectory(directory)
        names = os.listdir(directory)
    except OSError as exc:                    # an unreadable tree keeps the catalogue it already has
        log(f"Could not read the custom models directory {directory}: {exc}")
        return pytorch_entries, ncnn_entries
    # Two passes: collect the entries first, then measure every UNCACHED file in ONE probe
    # subprocess. The per-file probe pays a full bundled-interpreter start (torch import,
    # measured 2.3 s) EACH - on a GUI-thread rescan that is the import freeze users feel after
    # every dropped-in model. The cache answers the unchanged tree in-process.
    pending: list[tuple[str, str, bool]] = []  # (name, realpath, is_ncnn)
    for model in names:
        model_path = os.path.join(directory, model)
        if not os.path.exists(model_path):
            continue
        if not os.path.isfile(model_path):
            pending.append((model, os.path.realpath(model_path), True))
        if model.endswith(".pth") or model.endswith(".safetensors"):
            pending.append((model, os.path.realpath(model_path), False))
    meta_by_path: dict[str, tuple[int, str]] = {}
    missing: list[str] = []
    for _name, model_path, _is_ncnn in pending:
        if model_path in meta_by_path or model_path in missing:
            continue
        cached = _cached_model_meta(model_path)
        if cached is None:
            missing.append(model_path)
        else:
            meta_by_path[model_path] = cached
    if missing:
        for model_path, (scale, arch, detail) in _probe_model_scales(missing).items():
            meta_by_path[model_path] = (scale, arch)
            _remember_model_scale(model_path, scale, arch)
            if scale <= 0 and detail:
                log(f"Model scale of {os.path.basename(model_path)}: {detail}")
        _flush_scale_cache()
    for model, model_path, is_ncnn in pending:
        scale = meta_by_path.get(model_path, (0, ""))[0]
        # `arch` stays the "custom" path sentinel (render_command picks the custom_models directory from it);
        # the loader's real architecture lives on `ModelFacts.architecture` via the probe cache.
        entry = (model, model, scale, "custom")
        (ncnn_entries if is_ncnn else pytorch_entries)[model] = entry
    return pytorch_entries, ncnn_entries


#: The probe the measurement runs in: the app's OWN bundled interpreter, which is the only process with torch.
#: A model's scale is a property of its state dict, and reading it is what a loader does - chaiNNer's "Get Model Info"
#: answers spandrel's `ModelDescriptor.scale`, and spandrel is vendored in this app's backend
#: (`backend/rve_backend/pytorch/spandrel`). The GUI has no torch (its interpreter raises `ModuleNotFoundError` the moment the
#: descriptor is built), so the measurement is asked of the process that does, and cached: one probe per file's bytes.
_SCALE_PROBE = r"""
import json, os, sys
root, path = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, "backend"))
try:
    from rve_backend.pytorch.spandrel import ModelLoader
    descriptor = ModelLoader().load_from_file(path)
    scale = int(getattr(descriptor, "scale", 0) or 0)
    arch = getattr(getattr(descriptor, "architecture", None), "name", "")
except Exception as exc:
    print(json.dumps({"scale": 0, "error": "%s: %s" % (type(exc).__name__, exc)}))
else:
    print(json.dumps({"scale": scale, "arch": arch}))
"""


def _custom_model_scale(model: str, path: str | None = None) -> int:
    """The upscale factor the model FILE states: measured once per file's bytes, `0` when nothing could measure it.

    The scan used to write `4` for EVERY custom entry, so `2x-Custom-Anime(1).pth` - a 2x model whose own output is
    2880x2160 - entered `RenderOptions.modelScale` as 4 and every reader of that number believed it (measured
    2026-12-10: the preview's full-resolution box came out 5760x4320). A guess from the file NAME is not a measurement
    either; a name is a label the user may have edited.

    The scale belongs to the LOADER: chaiNNer's model loading is spandrel's `ModelLoader` and its "Get Model Info"
    answers `ModelDescriptor.scale` (`backend/rve_backend/packages/chaiNNer_pytorch/pytorch/utility/get_model_info.py`); this
    app's backend loads models the same way (`backend/rve_backend/pytorch/upscale_model_wrapper.py:load_model` ->
    `ModelLoader().load_from_file(...)` -> `model.scale` -> `_resolve_scale`). The GUI cannot repeat it in-process -
    spandrel needs torch and the GUI's interpreter has none - so it asks the app's BUNDLED interpreter, which does, and
    caches the answer beside the models keyed by `(path, mtime_ns, size)`. A rescan of an unchanged tree probes nothing;
    a file that cannot be read claims `0`.
    """
    if not path:
        return 0
    cached = _cached_model_scale(path)
    if cached is not None:
        return cached
    scale, detail = _probe_model_scale(path)
    if scale <= 0 and detail:
        log(f"Model scale of {model}: {detail}")
    _store_model_scale(path, scale)
    return scale


def _scale_cache_path() -> str:
    return os.path.join(CUSTOM_MODELS_PATH, ".model-scales.json")


def _scale_stamp(path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return int(getattr(info, "st_mtime_ns", 0) or 0), int(getattr(info, "st_size", 0) or 0)


_SCALE_CACHE: dict | None = None
_SCALE_CACHE_LOCK = threading.RLock()
_SCALE_CACHE_DIRTY = False


def _scale_cache() -> dict:
    """The scale cache, read from disk ONCE per process and then kept in memory.

    The per-file helpers used to re-read and re-write the whole JSON on every lookup, so a scan
    of N uncached models paid N full parses (and N interpreter starts for the probes). The file
    format is unchanged; the lock is an RLock because the remember/flush helpers nest inside it.
    """
    global _SCALE_CACHE
    with _SCALE_CACHE_LOCK:
        if _SCALE_CACHE is None:
            try:
                with open(_scale_cache_path(), "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                _SCALE_CACHE = loaded if isinstance(loaded, dict) else {}
            except Exception:
                _SCALE_CACHE = {}
        return _SCALE_CACHE


def _cached_model_meta(path: str) -> tuple[int, str] | None:
    """`(scale, architecture)` measured for this file's current bytes, or None when absent/stale."""
    stamp = _scale_stamp(path)
    if stamp is None:
        return None
    entry = _scale_cache().get(os.path.realpath(path))
    if not isinstance(entry, dict) or list(entry.get("stamp") or []) != list(stamp):
        return None
    if "arch" not in entry or not isinstance(entry.get("arch"), str):
        return None
    try:
        scale = int(entry.get("scale", 0))
    except (TypeError, ValueError):
        return None
    if not (0 <= scale <= 8):
        return None
    return scale, str(entry.get("arch") or "")


def _cached_model_scale(path: str) -> int | None:
    """The scale measured for exactly this file's current bytes, or None when the cache holds no answer for it."""
    cached = _cached_model_meta(path)
    return cached[0] if cached is not None else None


def _remember_model_scale(path: str, scale: int, arch: str = "") -> None:
    """Record one measured scale/architecture in the in-memory cache (flushed by `_flush_scale_cache`)."""
    global _SCALE_CACHE_DIRTY
    stamp = _scale_stamp(path)
    if stamp is None:
        return
    with _SCALE_CACHE_LOCK:
        _scale_cache()[os.path.realpath(path)] = {
            "stamp": list(stamp),
            "scale": int(scale),
            "arch": str(arch or ""),
        }
        _SCALE_CACHE_DIRTY = True


def _flush_scale_cache() -> None:
    """Write the in-memory cache back IF it changed - once per scan, not once per file."""
    global _SCALE_CACHE_DIRTY
    with _SCALE_CACHE_LOCK:
        if not _SCALE_CACHE_DIRTY:
            return
        cache_path = _scale_cache_path()
        try:
            with open(cache_path, "w", encoding="utf-8") as handle:
                json.dump(_scale_cache(), handle, indent=1, sort_keys=True)
            _SCALE_CACHE_DIRTY = False
        except Exception as exc:                              # a read-only tree keeps the answer for this run only
            log(f"Could not write the model scale cache {cache_path}: {exc}")


def _store_model_scale(path: str, scale: int, arch: str = "") -> None:
    _remember_model_scale(path, scale, arch)
    _flush_scale_cache()


def _probe_model_scale(path: str) -> tuple[int, str]:
    """`(scale, detail)` from the bundled interpreter's spandrel load; `(0, why)` when nothing could be measured."""
    import subprocess

    from ..constants import CWD, PYTHON_EXECUTABLE_PATH
    from ..runtime.runner import frozen_child_environment

    if not os.path.isfile(PYTHON_EXECUTABLE_PATH):
        return 0, "the bundled interpreter is not installed (a source checkout cannot load a model)"
    try:
        completed = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", _SCALE_PROBE, CWD, os.path.realpath(path)],
            capture_output=True, text=True, timeout=180,
            env=frozen_child_environment(),
        )
    except Exception as exc:
        return 0, f"the probe did not run ({type(exc).__name__}: {exc})"
    line = ""
    for candidate in reversed((completed.stdout or "").splitlines()):
        if candidate.strip().startswith("{"):
            line = candidate.strip()
            break
    if not line:
        tail = (completed.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return 0, f"the probe answered nothing ({tail[0]})"
    try:
        answer = json.loads(line)
    except ValueError:
        return 0, f"the probe answered {line[:120]!r}"
    try:
        scale = int(answer.get("scale", 0) or 0)
    except (TypeError, ValueError):
        scale = 0
    if scale <= 0:
        return 0, str(answer.get("error") or "the loader named no scale")
    return (scale if scale <= 8 else 0), ""


#: The batched probe: one bundled-interpreter start for every missing file (the per-file probe
#: above pays a torch import, measured 2.3 s warm, PER file - the import freeze users feel).
_SCALE_PROBE_BATCH = r"""
import json, os, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "backend"))
try:
    from rve_backend.pytorch.spandrel import ModelLoader
except Exception as exc:
    for path in sys.argv[2:]:
        print(json.dumps({"path": path, "scale": 0, "error": "probe import: %s: %s" % (type(exc).__name__, exc)}), flush=True)
    sys.exit(0)
for path in sys.argv[2:]:
    try:
        descriptor = ModelLoader().load_from_file(path)
        arch = getattr(getattr(descriptor, "architecture", None), "name", "")
        print(json.dumps({"path": path, "scale": int(getattr(descriptor, "scale", 0) or 0),
                          "arch": str(arch or "")}), flush=True)
    except Exception as exc:
        print(json.dumps({"path": path, "scale": 0, "arch": "",
                          "error": "%s: %s" % (type(exc).__name__, exc)}), flush=True)
"""


def _probe_model_scales(paths: list[str]) -> dict[str, tuple[int, str, str]]:
    """`{path: (scale, arch, detail)}` for every path, from ONE bundled-interpreter subprocess."""
    import subprocess

    from ..constants import CWD, PYTHON_EXECUTABLE_PATH
    from ..runtime.runner import frozen_child_environment

    if not paths:
        return {}
    if not os.path.isfile(PYTHON_EXECUTABLE_PATH):
        return {p: (0, "", "the bundled interpreter is not installed (a source checkout cannot load a model)")
                for p in paths}
    try:
        completed = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", _SCALE_PROBE_BATCH, CWD, *[os.path.realpath(p) for p in paths]],
            capture_output=True, text=True, timeout=180 + 120 * len(paths),
            env=frozen_child_environment(),
        )
    except Exception as exc:
        return {p: (0, "", f"the probe did not run ({type(exc).__name__}: {exc})") for p in paths}
    tail = (completed.stderr or "").strip().splitlines()[-1:] or ["no output"]
    answers: dict[str, tuple[int, str, str]] = {}
    for line in (completed.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            answer = json.loads(line)
        except ValueError:
            continue
        path = answer.get("path")
        if not isinstance(path, str):
            continue
        try:
            scale = int(answer.get("scale", 0) or 0)
        except (TypeError, ValueError):
            scale = 0
        arch = str(answer.get("arch") or "")
        if scale <= 0:
            answers[path] = (0, arch, str(answer.get("error") or "the loader named no scale"))
        else:
            answers[path] = (scale if scale <= 8 else 0, arch, "")
    return {os.path.realpath(p): answers.get(os.path.realpath(p),
                                             (0, "", f"the probe answered nothing ({tail[0]})"))
            for p in paths}


@dataclass(frozen=True)
class ModelFacts:
    """What the app KNOWS about one selected model: its file, its architecture and its own scale.

    One shape for every consumer. The catalogue's tuple is `(file, download file, scale, arch)`; the fields mean the
    same for every kind of model, but each consumer used to read them by index and each consumer decided for itself what
    to do when the number was missing - `4` was written for every custom entry, and the preview believed it enough to ask
    the backend for a 5760x4320 picture over a 2880x2160 output (measured 2026-12-10). `scale == 0` is the honest "not
    known" and every reader must handle it, not paper over it.
    """

    name: str
    file: str
    download: str | None
    arch: str
    scale: int
    #: `"catalog"` (the tables state it), `"probe"` (the loader measured it) or `"unknown"` (nothing could).
    source: str = "catalog"
    #: The loader's real architecture name for a custom model (e.g. "SPAN" / "RealESRGAN Compact"),
    #: while `arch` keeps the "custom" path sentinel the render command reads.
    architecture: str = ""


#: Which table a kind of model comes from, per `getModels`'s order: (index, label).
_MODEL_KINDS = {
    "interpolate": 0,
    "upscale": 1,
    "deblur": 2,
    "denoise": 3,
    "decompress": 4,
    "scene": 5,
}


#: Cache of raw-label lookup per display language and of translated model-table views.
_RAW_LABEL_INDEX: dict[str, dict[str, str]] = {}
_DISPLAY_MODEL_VIEWS: dict[tuple[int, str], tuple[dict, dict]] = {}
#: One shared empty table for model kinds a backend does not offer (e.g. directml's missing slots), so repeated
#: lookups return a stable mapping and never allocate fresh dicts that would turn into cache keys.
_EMPTY_MODEL_TABLE: dict = {}


#: Raw English model-catalogue label -> semantic dotted key in `ui.models.*`, so display labels come from the
#: JSON language packs while the raw English label stays the stored settings/catalogue identifier.
_MODEL_LABEL_KEYS: dict[str, str] = {
    'AniSD (Old Animation) (High Quality Source) (2X) (Fast)': "ui.models.label_anisd_old_animation_high_quality_source_2x_fast",
    'AniSD (Old Animation) (Low Quality Source) (2X) (Fast)': "ui.models.label_anisd_old_animation_low_quality_source_2x_fast",
    'AniSD (Old Animation) (Medium Quality Source) (2X) (Fast)': "ui.models.label_anisd_old_animation_medium_quality_source_2x_fast",
    'AnimeSR (Animation) (Low-High Quality Source) (4X) (Slow)': "ui.models.label_animesr_animation_low_high_quality_source_4x_slow",
    'DNcnn (Fast)': "ui.models.label_dncnn_fast",
    'DRUNET (Slow)': "ui.models.label_drunet_slow",
    'DeH264 PLKSR (Very Slow) (Low Quality Source)': "ui.models.label_deh264_plksr_very_slow_low_quality_source",
    'DeH264 RTMoSR (Fast) (High/Medium Quality Source)': "ui.models.label_deh264_rtmosr_fast_high_medium_quality_source",
    'DeH264 SPAN (Fast) (Medium/Low Quality Source)': "ui.models.label_deh264_span_fast_medium_low_quality_source",
    'DeH264 SuperUltraCompact (UltraFast) (High/Medium Quality Source)': "ui.models.label_deh264_superultracompact_ultrafast_high_medium_quality_source",
    'ESRGAN AnimeVideo V3 (Animation) (2X) (Fast)': "ui.models.label_esrgan_animevideo_v3_animation_2x_fast",
    'ESRGAN AnimeVideo V3 (Animation) (3X) (Fast)': "ui.models.label_esrgan_animevideo_v3_animation_3x_fast",
    'ESRGAN AnimeVideo V3 (Animation) (4X) (Fast)': "ui.models.label_esrgan_animevideo_v3_animation_4x_fast",
    'ESRGAN Plus (Animation Model) (4X) (Slow)': "ui.models.label_esrgan_plus_animation_model_4x_slow",
    'ESRGAN Plus (General Model) (4X) (Slow)': "ui.models.label_esrgan_plus_general_model_4x_slow",
    'GIMM (Slow Model, Realistic/General)': "ui.models.label_gimm_slow_model_realistic_general",
    'GMFSS (Slow Model, Animation)': "ui.models.label_gmfss_slow_model_animation",
    'GMFSS (Slow Model, Animation/Realistic)': "ui.models.label_gmfss_slow_model_animation_realistic",
    'GMFSS Pro (Slow Model, Animation) (Helps with text warping)': "ui.models.label_gmfss_pro_slow_model_animation_helps_with_text_warping",
    'GMFSS Pro (Slow Model, Animation/Realistic) (Helps with text warping)': "ui.models.label_gmfss_pro_slow_model_animation_realistic_helps_with_text_warping",
    'IFRNet (Fast Model, Realistic only)': "ui.models.label_ifrnet_fast_model_realistic_only",
    'JaNai V2 (Animation) (2X) (Fast)': "ui.models.label_janai_v2_animation_2x_fast",
    'JaNai V3 (Animation) (2X) (Fast)': "ui.models.label_janai_v3_animation_2x_fast",
    'NAFNet GoPro (Deblur) (Fast)': "ui.models.label_nafnet_gopro_deblur_fast",
    'NAFNet GoPro (Deblur) (Slow)': "ui.models.label_nafnet_gopro_deblur_slow",
    'Nomos8k (Realistic) (High Quality Source) (4X) (Fast)': "ui.models.label_nomos8k_realistic_high_quality_source_4x_fast",
    'Nomos8k (Realistic) (Low Quality Source) (4X) (Fast)': "ui.models.label_nomos8k_realistic_low_quality_source_4x_fast",
    'Nomos8k (Realistic) (Medium Quality Source) (4X) (Fast)': "ui.models.label_nomos8k_realistic_medium_quality_source_4x_fast",
    'OpenProteus (Realistic) (HD Input) (2X) (Fast)': "ui.models.label_openproteus_realistic_hd_input_2x_fast",
    'RIFE 4.15': "ui.models.label_rife_4_15",
    'RIFE 4.18 (Realistic)': "ui.models.label_rife_4_18_realistic",
    'RIFE 4.22 (Recommended Model)': "ui.models.label_rife_4_22_recommended_model",
    'RIFE 4.22 (Slow, Animation)': "ui.models.label_rife_4_22_slow_animation",
    'RIFE 4.22-lite (Latest LITE model)': "ui.models.label_rife_4_22_lite_latest_lite_model",
    'RIFE 4.25': "ui.models.label_rife_4_25",
    'RIFE 4.26 (Latest General Model, Recommended)': "ui.models.label_rife_4_26_latest_general_model_recommended",
    'RIFE 4.26 Heavy (Slowest RIFE Model, Animation)': "ui.models.label_rife_4_26_heavy_slowest_rife_model_animation",
    'RIFE 4.6 (Fastest Model)': "ui.models.label_rife_4_6_fastest_model",
    'RIFE 4.7 (Smoothest Model)': "ui.models.label_rife_4_7_smoothest_model",
    'RealCUGAN Pro (Animation) (2X) (Slow)': "ui.models.label_realcugan_pro_animation_2x_slow",
    'RealCUGAN Pro (Animation) (3X) (Slow)': "ui.models.label_realcugan_pro_animation_3x_slow",
    'RealisticVideo (4X) (Fast)': "ui.models.label_realisticvideo_4x_fast",
    'SCUNet Color (Slow)': "ui.models.label_scunet_color_slow",
    'SPAN (Animation) (2X)': "ui.models.label_span_animation_2x",
    'SPAN Spanimation V2 (Animation) (2X) (Fast)': "ui.models.label_span_spanimation_v2_animation_2x_fast",
    'SPANPlus Dynamic BHI (Realistic) (2X) (Fast)': "ui.models.label_spanplus_dynamic_bhi_realistic_2x_fast",
    'SPANPlus Spanimation V3 (Animation) (2X) (Fast)': "ui.models.label_spanplus_spanimation_v3_animation_2x_fast",
    'Spanimation (Animation) (2X) (Fast)': "ui.models.label_spanimation_animation_2x_fast",
    'Spanimation V2 (Animation) (2X) (Fast)': "ui.models.label_spanimation_v2_animation_2x_fast",
    'Sudo Shuffle SPAN (Animation) (2X) (Fast)': "ui.models.label_sudo_shuffle_span_animation_2x_fast",
    'sudo_maxxvit': "ui.models.label_sudo_maxxvit",
}


def display_model_label(label: str) -> str:
    """Translate one model-catalogue display label through `ui.models.*` (custom names pass through)."""
    key = _MODEL_LABEL_KEYS.get(label)
    if key is not None:
        return i18n.tr(key)
    return i18n.translate(label)


def _all_model_labels() -> tuple[str, ...]:
    """Every raw catalogue label the app holds, including live custom entries."""
    labels: list[str] = []
    seen: set[str] = set()
    for name, table in list(globals().items()):
        if not name.endswith("Models") or not isinstance(table, dict):
            continue
        for label in table:
            if isinstance(label, str) and label not in seen:
                seen.add(label)
                labels.append(label)
    return tuple(labels)


def _raw_label_index() -> dict[str, str]:
    """`display label -> raw English label` for the language in force; exact raw labels win."""
    language = i18n.current_language()
    index = _RAW_LABEL_INDEX.get(language)
    if index is None:
        raw_labels = _all_model_labels()
        index = {}
        for raw in raw_labels:
            index.setdefault(display_model_label(raw), raw)
        for raw in raw_labels:
            index[raw] = raw
        _RAW_LABEL_INDEX[language] = index
    return index


def raw_model_label(label: str) -> str:
    """Reverse a displayed (possibly translated) model label to its raw English catalogue label.

    The reverse map covers every model table; an exact raw label always maps to itself (so a raw key that
    happens to equal another entry's translation still names itself), and an unknown/dynamic name (a custom
    model file) passes through unchanged.
    """
    if not isinstance(label, str):
        return label
    index = _raw_label_index()
    if label in index:
        return index[label]
    if label in _all_model_labels():
        return label
    return label


def _fill_display_view(view: dict, table: dict) -> None:
    view.clear()
    for label, value in table.items():
        view[display_model_label(label)] = value


def _model_table_for_display(table: dict) -> dict:
    """The live mapping for one backend table: raw under English, a stable translated view under RU."""
    language = i18n.current_language()
    if language == "en":
        return table
    if not table:
        return _EMPTY_MODEL_TABLE
    key = (id(table), language)
    entry = _DISPLAY_MODEL_VIEWS.get(key)
    if entry is None:
        view: dict = {}
        _DISPLAY_MODEL_VIEWS[key] = (table, view)
    else:
        _table, view = entry
    _fill_display_view(view, table)
    return view


def model_facts(kind: str, name: str, backend: str | None = None) -> ModelFacts | None:
    """THE answer to "what is this model": one entry, one scale, for every consumer.

    `kind` is one of `_MODEL_KINDS` (`"upscale"`, `"interpolate"`, ...), `name` the catalogue key - the text the combo
    shows. The scale comes from the catalogue when it states one; a CUSTOM entry the catalogue cannot state is measured
    once by the loader that will run it (spandrel, through the app's bundled interpreter - the GUI has no torch) and the
    answer is cached by the file's own bytes. `None` when the name is not in the table at all.

    Why this exists as one function: the tuple used to be read by index in every consumer (`REAL-Video-Enhancer.py`
    builds the render options from it, the queue's properties dialog shows it, the preview asked it how big the picture
    is), so every consumer had its own idea of what a missing number means. One reader, one answer.
    """
    if not backend:
        # The catalogue is per backend; a caller without one has no table to read.
        return None
    tables = getModels(backend)
    try:
        table = tables[_MODEL_KINDS[kind]]
    except (KeyError, IndexError):
        return None
    raw_name = raw_model_label(name)
    entry = table.get(name)
    if entry is None:
        entry = table.get(display_model_label(raw_name))
    if entry is None:
        return None
    file, download, scale, arch = (list(entry) + [None, None, 0, ""])[:4]
    arch_text = str(arch or "")
    path = os.path.join(CUSTOM_MODELS_PATH, str(file or raw_name))
    if arch_text == "custom":
        cached_meta = _cached_model_meta(path)
        architecture = cached_meta[1] if cached_meta is not None else ""
    else:
        architecture = arch_text
    try:
        declared = int(scale or 0)
    except (TypeError, ValueError):
        declared = 0
    if declared > 0:
        # A CUSTOM entry's number was written by the scan, i.e. by the loader's measurement - the catalogue carries the
        # answer, not a claim. Every other entry's number is the table's own statement.
        origin = "probe" if arch_text == "custom" else "catalog"
        return ModelFacts(name=str(raw_name), file=str(file or ""), download=download,
                          arch=arch_text, scale=declared, source=origin,
                          architecture=architecture)
    measured = _custom_model_scale(str(raw_name), path) if os.path.isfile(path) else 0
    return ModelFacts(name=str(raw_name), file=str(file or ""), download=download, arch=arch_text,
                      scale=measured, source="probe" if measured > 0 else "unknown",
                      architecture=architecture)


def _composeTotalModels() -> dict:
    """Every name the app knows, from the LIVE tables (the same expression the import used to state once)."""
    return (
        onnxInterpolateModels
        | onnxUpscaleModels
        | pytorchInterpolateModels
        | pytorchUpscaleModels
        | pytorchDenoiseModels
        | pytorchDeblurModels
        | ncnnDeblurModels
        | ncnnInterpolateModels
        | ncnnUpscaleModels
        | tensorrtInterpolateModels
        | tensorrtUpscaleModels
        | tensorrtDeblurModels
    )  # this doesnt include all models due to overwriting, but includes every case of every unique model name


def _publishCustomModels(pytorch_entries: dict, ncnn_entries: dict) -> None:
    """Put one scan into the live tables IN PLACE (`getModels` hands these objects out, never copies)."""
    customPytorchUpscaleModels.clear()
    customPytorchUpscaleModels.update(pytorch_entries)
    customNCNNUpscaleModels.clear()
    customNCNNUpscaleModels.update(ncnn_entries)
    # A custom entry may shadow a shipped name (the tree wins, as it always did); a cleared entry restores the
    # shipped one because the base is re-applied first.
    for table, shipped, entries in (
        (pytorchUpscaleModels, _SHIPPED_PYTORCH_UPSCALE, customPytorchUpscaleModels),
        (tensorrtUpscaleModels, _SHIPPED_TENSORRT_UPSCALE, customPytorchUpscaleModels),
        (ncnnUpscaleModels, _SHIPPED_NCNN_UPSCALE, customNCNNUpscaleModels),
    ):
        table.clear()
        table.update(shipped)
        table.update(entries)
    totalModels.clear()
    totalModels.update(_composeTotalModels())
    _RAW_LABEL_INDEX.clear()
    current = i18n.current_language()
    for (_table_id, language), (table, view) in list(_DISPLAY_MODEL_VIEWS.items()):
        if language == current:
            _fill_display_view(view, table)


def rescanCustomModels(root: str | None = None) -> bool:
    """THE re-scan: read the models tree again and publish it into the live catalogue.

    Returns True when the custom set CHANGED. The UI's refresh uses that answer to leave every list exactly as it
    was when an import failed or the user re-imported a name the catalogue already had - a rebuild of identical
    content would still cost a repaint and could move a selection.

    One implementation: no page lists the tree itself and no second merge lives anywhere else.
    """
    before = (dict(customPytorchUpscaleModels), dict(customNCNNUpscaleModels))
    pytorch_entries, ncnn_entries = scanCustomModels(root)
    _publishCustomModels(pytorch_entries, ncnn_entries)
    return before != (dict(customPytorchUpscaleModels), dict(customNCNNUpscaleModels))


#: Every model name the app knows; a dict so `_publishCustomModels` can restate it in place.
totalModels: dict = {}
_publishCustomModels(*scanCustomModels())


def getModels(backend:str):
    """
    returns models based on backend, used for populating the model comboboxes [interpolate, upscale]
    """
    match backend.split(" ")[0]:
        case "ncnn":
            interpolateModels = ncnnInterpolateModels
            upscaleModels = ncnnUpscaleModels
            deblurModels = ncnnDeblurModels
            denoiseModels = ncnnDenoiseModels
            decompressModels = ncnnDecompressModels
            sceneChangeModels = ncnnSceneChangeModels
        case "pytorch":
            interpolateModels = pytorchInterpolateModels
            upscaleModels = pytorchUpscaleModels
            deblurModels = pytorchDeblurModels
            denoiseModels = pytorchDenoiseModels
            decompressModels = pytorchDecompressModels
            sceneChangeModels = pytorchSceneChangeModels
        case "tensorrt":
            interpolateModels = tensorrtInterpolateModels
            upscaleModels = tensorrtUpscaleModels
            deblurModels = tensorrtDeblurModels
            denoiseModels = tensorrtDenoiseModels
            decompressModels = tensorrtDecompressModels
            sceneChangeModels = pytorchSceneChangeModels
        case "directml":
            interpolateModels = onnxInterpolateModels
            upscaleModels = onnxUpscaleModels
            deblurModels = _EMPTY_MODEL_TABLE
            denoiseModels = _EMPTY_MODEL_TABLE
            decompressModels = _EMPTY_MODEL_TABLE
            sceneChangeModels = _EMPTY_MODEL_TABLE
        case _:
            RegularQTPopup(
                i18n.tr("ui.downloads.popup_backend_import_failed")
            )
            errorAndLog("Failed to import any backends!")
            return {}
    return tuple(
        _model_table_for_display(table)
        for table in (
            interpolateModels,
            upscaleModels,
            deblurModels,
            denoiseModels,
            decompressModels,
            sceneChangeModels,
        )
    )

def getModelDisplayName(model: str):
    try:
        raw = raw_model_label(model)
        cutPosition = raw.index(" (") if " (" in raw else len(raw)
        onlyName = raw[:cutPosition]
        return onlyName.lower().replace(' ', '-')
    except:
        try:
            return (model[0] + model[1]) if len(model) >= 2 else ""
        except Exception:
            return ""
