"""RU catalogue domain module: shell/dialog surfaces (wave S; keys are English source strings)."""

RU: dict[str, str] = {
    # --- Main window toasts, popups, tooltips and file-dialog captions (REAL-Video-Enhancer.py) ---
    "Do you want to use simple installation?\n(Recommended for most users)":
        "Использовать простую установку?\n(Рекомендуется большинству пользователей)",
    "Please install at least one backend to enable processing.":
        "Установите хотя бы один бэкенд, чтобы включить обработку.",
    "Welcome to REAL Video Enhancer!\nPlease install at least one backend to get started.":
        "Добро пожаловать в REAL Video Enhancer!\nУстановите хотя бы один бэкенд, чтобы начать.",
    "End time must be greater than start time!":
        "Время окончания должно быть больше времени начала!",
    "Video is not loaded!": "Видео не загружено!",
    "Please select at least one model!": "Выберите хотя бы одну модель!",
    "Unable to download scene detection model, please check your network and try again.":
        "Не удалось загрузить модель определения сцен. Проверьте сеть и попробуйте снова.",
    "Unable to download model, please check your network and try again.":
        "Не удалось загрузить модель. Проверьте сеть и попробуйте снова.",
    "Unable to add to render queue.\nModel can't be downloaded.\nPlease check your network and try again.":
        "Не удалось добавить в очередь рендера.\nМодель не может быть загружена.\nПроверьте сеть и попробуйте снова.",
    "Still adding the folder...": "Добавление папки ещё идёт...",
    "Still reading the file...": "Чтение файла ещё идёт...",
    "Still reading the folder - adding every file when it finishes.":
        "Чтение папки ещё идёт — все файлы будут добавлены по завершении.",
    "No videos loaded - pick the folder again.":
        "Видео не загружены — выберите папку снова.",
    "Output file already in queue!": "Выходной файл уже в очереди!",
    "{name} Added to queue!": "{name} добавлен в очередь!",
    "Adding videos: {current} / {total}": "Добавление видео: {current} / {total}",
    "Render queue is empty!": "Очередь рендера пуста!",
    "Cannot start: {why}": "Невозможно запустить: {why}",
    "Please select a video file!": "Выберите видеофайл!",
    "No valid videos found in the selected folder!":
        "В выбранной папке не найдено подходящих видео!",
    "Not a valid input!": "Недопустимый входной файл!",
    "Reading videos: {current} / {total}": "Чтение видео: {current} / {total}",
    "No videos could be read - {count} refused: {names}":
        "Не удалось прочитать ни одного видео — отклонено {count}: {names}",
    "Loaded {loaded} of {total} videos - {count} could not be read: {names}":
        "Загружено {loaded} из {total} видео — {count} не удалось прочитать: {names}",
    "Could not read the folder: {message}": "Не удалось прочитать папку: {message}",
    "Select File": "Выбрать файл",
    "Video files (*.mp4 *.mov *.webm *.mkv);;All Files (*)":
        "Видеофайлы (*.mp4 *.mov *.webm *.mkv);;Все файлы (*)",
    "Select Input Directory": "Выбрать папку входа",
    "PyTorch Model (*.pth *.safetensors)": "Модель PyTorch (*.pth *.safetensors)",
    "Select PyTorch Model": "Выбрать модель PyTorch",
    "Please select a model file!": "Выберите файл модели!",
    "Model imported successfully!\nPlease restart the app for the changes to take effect.":
        "Модель успешно импортирована!\nПерезапустите приложение, чтобы изменения вступили в силу.",
    "Failed to import model!\nPlease try again.":
        "Не удалось импортировать модель!\nПопробуйте снова.",
    "NCNN Bin (*.bin)": "Бинарный файл NCNN (*.bin)",
    "Select NCNN Bin": "Выбрать bin-файл NCNN",
    "Please select a bin file!": "Выберите файл .bin!",
    "Select NCNN Param": "Выбрать param-файл NCNN",
    "Please select a param file!": "Выберите файл .param!",
    "Select Output Directory": "Выбрать папку вывода",
    "Are you sure you want to exit?": "Вы уверены, что хотите выйти?",
    "Another instance of REAL Video Enhancer is already running.\n\n"
    "Use --allow-multiple (or --unlock) to start another copy.":
        "Другой экземпляр REAL Video Enhancer уже запущен.\n\n"
        "Используйте --allow-multiple (или --unlock), чтобы запустить ещё одну копию.",
    "Instance Running": "Приложение уже запущено",
    "Multi File": "Несколько файлов",
    # --- Runtime/system report (src/ui/use_cases/startup.py) ---
    "System Information:": "Системная информация:",
    "Software Information:": "Программная информация:",
    "  OS: {os_info}": "  ОС: {os_info}",
    "  CPU: {cpu_info}": "  ЦП: {cpu_info}",
    "  GPU: Not detected": "  GPU: не обнаружен",
    "  GPU: {gpu}": "  GPU (видеокарта): {gpu}",
    "  GPU {index}: {name}": "  Видеокарта {index}: {name}",
    "  RAM: {ram_info}": "  ОЗУ: {ram_info}",
    "  REAL Video Enhancer: {app_version}":
        "  REAL Video Enhancer, версия: {app_version}",
    "  Python: {python_version}": "  Версия Python: {python_version}",
    "  Local backend: {value}": "  Локальный бэкенд: {value}",
    "  Working directory: {working_directory}": "  Рабочая папка: {working_directory}",
    "  RVE Backend: {version}": "  Бэкенд RVE: {version}",
    "  TensorRT: {tensorrt}": "  Версия TensorRT: {tensorrt}",
    "  Torch-TensorRT: {torch_tensorrt}": "  Torch-TensorRT версия: {torch_tensorrt}",
    "  TensorRT flavors: {flavors}": "  Варианты TensorRT: {flavors}",
    "  PyTorch: {pytorch}": "  PyTorch версия: {pytorch}",
    "  NCNN: {ncnn}": "  NCNN версия: {ncnn}",
    "  FP16 support: {value}": "  Поддержка FP16: {value}",
    "  Backends: {backends}": "  Бэкенды: {backends}",
    "Yes": "Да",
    "No": "Нет",
    # --- Home page accessible description and release-notes fallback ---
    "Read-only document. Home/End jump to the start/end; PageUp/PageDown scroll; "
    "Up/Down leave the pane; Tab moves focus on.":
        "Документ только для чтения. Home/End переходят к началу/концу; PageUp/PageDown прокручивают; "
        "Up/Down покидают панель; Tab переводит фокус дальше.",
    "_No release notes bundled._": "_Нет встроенных примечаний к выпуску._",
    # --- Toolkit dialog chrome (src/ui/dialogs/toolkit_dialogs.py) ---
    "Downloading": "Загрузка",
    "Cancel": "Отмена",
    "{title} — {percent}%": "{title} — {percent} %",
    "Setting up REAL Video Enhancer": "Настройка приложения",
    "Preparing downloads...": "Подготовка загрузок...",
    "Step {i}/{n} — {title}": "Шаг {i}/{n} — {title}",
    "(finishing)": "(завершение)",
    "Download failed: {message}": "Ошибка загрузки: {message}",
    "{title}: {error}": "{title} — {error}",
    "Setting Up Backend": "Настройка бэкенда",
    "Process finished with return code {code}": "Процесс завершён с кодом возврата {code}",
    "Running Command": "Выполнение команды",
    "Downloading {done} / {total} MB ({percent}%)":
        "Загрузка {done} / {total} МБ ({percent}%)",
    "Downloading {percent}%": "Загрузка {percent}%",
    "Installing packages...": "Установка пакетов...",
    "Information": "Информация",
    "OK": "ОК",
    # --- Network/fatal popups (QTcustom.py, Backendhandler.py) ---
    "No Network Connection": "Нет подключения к сети",
    "Network is required for this action!\nPlease connect to a network.":
        "Для этого действия нужна сеть!\nПодключитесь к сети.",
    "ERROR DETECTED IN BACKEND SETUP!\n{output}":
        "ОБНАРУЖЕНА ОШИБКА НАСТРОЙКИ БЭКЕНДА!\n{output}",
    "FATAL ERROR": "КРИТИЧЕСКАЯ ОШИБКА",
}
