"""RU catalogue domain module: downloads/model surfaces (wave D; keys are English source strings)."""

RU: dict[str, str] = {
    # --- Download dependencies (`src/integrations/DownloadDeps.py`) --------------------------------
    "Downloading Backend": "Загрузка Backend",
    "Downloading Python {version}": "Загрузка Python {version}",
    "Downloading FFMpeg": "Загрузка FFMpeg",
    "Downloading FFProbe": "Загрузка FFProbe",
    "Downloading VCRedist": "Загрузка VCRedist",
    "The installed version of Python is older than the current version of RVE. Update?": (
        "Установленная версия Python старше текущей версии RVE. Обновить?"
    ),
    "Update Python?": "Обновить Python?",
    "Failed to launch VCRedist installer. Please run it manually.": (
        "Не удалось запустить установщик VCRedist. Запустите его вручную."
    ),
    "Error launching VCRedist installer: {error}\nThe installer will now close.": (
        "Ошибка запуска установщика VCRedist: {error}\nУстановщик сейчас закроется."
    ),
    "Download Dependencies": "Загрузка зависимостей",
    "Removing Dependencies": "Удаление зависимостей",
    # --- Single model download (`src/integrations/DownloadModels.py`) ------------------------------
    "Downloading: {name}": "Загрузка: {name}",
    # --- Manifest runtime status/refusal reasons (`src/ui/tabs/DownloadTab.py`) ---------------------
    "platform {platform} is not supported (supports {supports})": (
        "платформа {platform} не поддерживается (поддерживаются: {supports})"
    ),
    "architecture {arch} is not supported (supports {supports})": (
        "архитектура {arch} не поддерживается (поддерживаются: {supports})"
    ),
    "Python {version} does not match required {required}": (
        "Python {version} не соответствует требуемой версии {required}"
    ),
    "requires a CPU-only host but GPU vendors are present: {vendors}": (
        "требуется хост только с CPU, но присутствуют производители GPU: {vendors}"
    ),
    "requires GPU vendor {vendors}": "требуется производитель GPU {vendors}",
    "driver {driver} is below minimum {minimum}": (
        "драйвер {driver} ниже минимальной версии {minimum}"
    ),
    "compute capability {current} is below minimum {minimum}": (
        "вычислительная способность {current} ниже минимальной {minimum}"
    ),
    # --- Model catalogue display labels (`src/models/ModelHandler.py`) -----------------------------
    "RIFE 4.6 (Fastest Model)": "RIFE 4.6 (самая быстрая модель)",
    "RIFE 4.7 (Smoothest Model)": "RIFE 4.7 (самая плавная модель)",
    "RIFE 4.15": "RIFE 4.15 (модель)",
    "RIFE 4.18 (Realistic)": "RIFE 4.18 (реалистичная)",
    "RIFE 4.22 (Slow, Animation)": "RIFE 4.22 (медленная, анимация)",
    "RIFE 4.22-lite (Latest LITE model)": "RIFE 4.22-lite (последняя LITE-модель)",
    "RIFE 4.25": "RIFE 4.25 (модель)",
    "RIFE 4.26 Heavy (Slowest RIFE Model, Animation)": (
        "RIFE 4.26 Heavy (самая медленная модель RIFE, анимация)"
    ),
    "RIFE 4.26 (Latest General Model, Recommended)": (
        "RIFE 4.26 (последняя универсальная модель, рекомендуется)"
    ),
    "GMFSS (Slow Model, Animation/Realistic)": "GMFSS (медленная модель, анимация/реализм)",
    "GMFSS Pro (Slow Model, Animation/Realistic) (Helps with text warping)": (
        "GMFSS Pro (медленная модель, анимация/реализм) (помогает с искажением текста)"
    ),
    "GIMM (Slow Model, Realistic/General)": "GIMM (медленная модель, реализм/универсальная)",
    "IFRNet (Fast Model, Realistic only)": "IFRNet (быстрая модель, только реализм)",
    "GMFSS (Slow Model, Animation)": "GMFSS (медленная модель, анимация)",
    "GMFSS Pro (Slow Model, Animation) (Helps with text warping)": (
        "GMFSS Pro (медленная модель, анимация) (помогает с искажением текста)"
    ),
    "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)": (
        "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"
    ),
    "Nomos8k (Realistic) (Medium Quality Source) (4X) (Fast)": (
        "Nomos8k (реалистичная) (источник среднего качества) (4X) (быстрая)"
    ),
    "Nomos8k (Realistic) (Low Quality Source) (4X) (Fast)": (
        "Nomos8k (реалистичная) (источник низкого качества) (4X) (быстрая)"
    ),
    "OpenProteus (Realistic) (HD Input) (2X) (Fast)": (
        "OpenProteus (реалистичная) (вход HD) (2X) (быстрая)"
    ),
    "RealCUGAN Pro (Animation) (2X) (Slow)": "RealCUGAN Pro (анимация) (2X) (медленная)",
    "RealCUGAN Pro (Animation) (3X) (Slow)": "RealCUGAN Pro (анимация) (3X) (медленная)",
    "RealisticVideo (4X) (Fast)": "RealisticVideo (4X) (быстрая)",
    "JaNai V2 (Animation) (2X) (Fast)": "JaNai V2 (анимация) (2X) (быстрая)",
    "JaNai V3 (Animation) (2X) (Fast)": "JaNai V3 (анимация) (2X) (быстрая)",
    "Spanimation (Animation) (2X) (Fast)": "Spanimation (анимация) (2X) (быстрая)",
    "ESRGAN AnimeVideo V3 (Animation) (2X) (Fast)": (
        "ESRGAN AnimeVideo V3 (анимация) (2X) (быстрая)"
    ),
    "AniSD (Old Animation) (High Quality Source) (2X) (Fast)": (
        "AniSD (старая анимация) (источник высокого качества) (2X) (быстрая)"
    ),
    "AniSD (Old Animation) (Medium Quality Source) (2X) (Fast)": (
        "AniSD (старая анимация) (источник среднего качества) (2X) (быстрая)"
    ),
    "AniSD (Old Animation) (Low Quality Source) (2X) (Fast)": (
        "AniSD (старая анимация) (источник низкого качества) (2X) (быстрая)"
    ),
    "ESRGAN AnimeVideo V3 (Animation) (3X) (Fast)": (
        "ESRGAN AnimeVideo V3 (анимация) (3X) (быстрая)"
    ),
    "ESRGAN AnimeVideo V3 (Animation) (4X) (Fast)": (
        "ESRGAN AnimeVideo V3 (анимация) (4X) (быстрая)"
    ),
    "ESRGAN Plus (General Model) (4X) (Slow)": (
        "ESRGAN Plus (универсальная модель) (4X) (медленная)"
    ),
    "ESRGAN Plus (Animation Model) (4X) (Slow)": (
        "ESRGAN Plus (модель анимации) (4X) (медленная)"
    ),
    "Sudo Shuffle SPAN (Animation) (2X) (Fast)": "Sudo Shuffle SPAN (анимация) (2X) (быстрая)",
    "SPAN Spanimation V2 (Animation) (2X) (Fast)": (
        "SPAN Spanimation V2 (анимация) (2X) (быстрая)"
    ),
    "SPANPlus Spanimation V3 (Animation) (2X) (Fast)": (
        "SPANPlus Spanimation V3 (анимация) (2X) (быстрая)"
    ),
    "SPANPlus Dynamic BHI (Realistic) (2X) (Fast)": (
        "SPANPlus Dynamic BHI (реалистичная) (2X) (быстрая)"
    ),
    "AnimeSR (Animation) (Low-High Quality Source) (4X) (Slow)": (
        "AnimeSR (анимация) (источник от низкого до высокого качества) (4X) (медленная)"
    ),
    "Spanimation V2 (Animation) (2X) (Fast)": "Spanimation V2 (анимация) (2X) (быстрая)",
    "NAFNet GoPro (Deblur) (Slow)": "NAFNet GoPro (устранение размытия) (медленная)",
    "NAFNet GoPro (Deblur) (Fast)": "NAFNet GoPro (устранение размытия) (быстрая)",
    "DNcnn (Fast)": "DNcnn (быстрая)",
    "DRUNET (Slow)": "DRUNET (медленная)",
    "SCUNet Color (Slow)": "SCUNet Color (медленная)",
    "DeH264 SuperUltraCompact (UltraFast) (High/Medium Quality Source)": (
        "DeH264 SuperUltraCompact (очень быстрая) (источник высокого/среднего качества)"
    ),
    "DeH264 SPAN (Fast) (Medium/Low Quality Source)": (
        "DeH264 SPAN (быстрая) (источник среднего/низкого качества)"
    ),
    "DeH264 RTMoSR (Fast) (High/Medium Quality Source)": (
        "DeH264 RTMoSR (быстрая) (источник высокого/среднего качества)"
    ),
    "DeH264 PLKSR (Very Slow) (Low Quality Source)": (
        "DeH264 PLKSR (очень медленная) (источник низкого качества)"
    ),
    "RIFE 4.22 (Recommended Model)": "RIFE 4.22 (рекомендуемая модель)",
    "SPAN (Animation) (2X)": "SPAN (анимация) (2X)",
    "sudo_maxxvit": "sudo_maxxvit (детектор сцены MaxViT)",
    # --- Model import failure popup (`src/models/ModelHandler.py`) ---------------------------------
    "Failed to import any backends!, please try to reinstall the app!": (
        "Не удалось импортировать бэкенды! Попробуйте переустановить приложение."
    ),
}
