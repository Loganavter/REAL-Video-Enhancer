"""UI adapter for the model catalogue: translated display labels, reverse lookup and the popup seam.

`src/models/ModelHandler.py` owns the raw English catalogue tables, the custom-model scan and the model facts.
This module owns everything that depends on the interface language or opens a dialog: the translated display views
`getModels` hands to combos, the displayed -> raw label reverse map, the displayed-label-aware `model_facts` wrapper
and the unknown-backend popup. The raw English label stays the stored settings/catalogue identifier.
"""

from __future__ import annotations

from ..Util import errorAndLog
from ..models import ModelHandler
from .dialogs import QTcustom
from .text import i18n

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

#: Cache of raw-label lookup per display language and of translated model-table views.
_RAW_LABEL_INDEX: dict[str, dict[str, str]] = {}
_DISPLAY_MODEL_VIEWS: dict[tuple[int, str], tuple[dict, dict]] = {}
_EMPTY_MODEL_TABLE = ModelHandler._EMPTY_MODEL_TABLE
_CATALOGUE_VERSION: int | None = None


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
    for name, table in list(vars(ModelHandler).items()):
        if not name.endswith("Models") or not isinstance(table, dict):
            continue
        for label in table:
            if isinstance(label, str) and label not in seen:
                seen.add(label)
                labels.append(label)
    return tuple(labels)


def _raw_label_index() -> dict[str, str]:
    """`display label -> raw English label` for the language in force; exact raw labels win."""
    global _CATALOGUE_VERSION
    version = ModelHandler.catalogue_version()
    if _CATALOGUE_VERSION != version:
        _RAW_LABEL_INDEX.clear()
        _CATALOGUE_VERSION = version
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


def getModels(backend: str):
    """
    returns models based on backend, used for populating the model comboboxes [interpolate, upscale]
    """
    tables = ModelHandler.get_model_tables(backend)
    if tables is None:
        QTcustom.RegularQTPopup(
            i18n.tr("ui.downloads.popup_backend_import_failed")
        )
        errorAndLog("Failed to import any backends!")
        return {}
    return tuple(_model_table_for_display(table) for table in tables)


def model_facts(kind: str, name: str, backend: str | None = None) -> ModelHandler.ModelFacts | None:
    """Displayed-label-aware `ModelHandler.model_facts`: resolve the shown label to its raw catalogue key first."""
    return ModelHandler.model_facts(kind, raw_model_label(name), backend)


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
