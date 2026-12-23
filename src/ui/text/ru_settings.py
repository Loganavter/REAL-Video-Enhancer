"""RU catalogue domain module: encoder options, settings and preview surfaces (wave O).

Every key is the exact English source string passed to a translation seam in the owned files:
`encoder_options.py`, `render_settings.py`, `SettingsTab.py`, `general_settings.py`,
`preview/actions.py`, `preview/controls.py`, `preview/timeline.py`, `preview/widgets/video_preview.py`.
Keys already present in the base `i18n.py` table (such as `ORIGINAL`, `Open the Render Queue tab`,
the concrete `NCNN GPU ID -` title and the run-card fragments) stay there and are not duplicated here.
"""

RU: dict[str, str] = {
    # --- Encoder options: speed / tune labels and tooltip notes (src/ui/pages/encoder_options.py) --------
    "ultrafast": "предельно быстрая",
    "superfast": "сверхбыстрая",
    "veryfast": "очень быстрая",
    "faster": "ускоренная",
    "slower": "замедленная",
    "veryslow": "очень медленная",
    "speed": "скорость",
    "balanced": "баланс",
    "quality": "качество",
    "high_quality": "высокое качество",
    "default": "по умолчанию",
    "film": "кино",
    "animation": "анимация",
    "grain": "зерно",
    "stillimage": "стоп-кадр",
    "psnr": "PSNR",
    "ssim": "SSIM",
    "fastdecode": "быстрое декодирование",
    "zerolatency": "нулевая задержка",
    "screen": "экран",
    "hq": "высокое качество",
    "uhq": "сверхвысокое качество",
    "ll": "низкая задержка",
    "ull": "сверхнизкая задержка",
    "lossless": "без потерь",
    "This encoder has no speed control: there is no speed option to choose for it.":
        "Этот кодировщик не имеет управления скоростью: для него нет варианта скорости.",
    "libvpx-vp9 has no -preset: its speed is -cpu-used 0..8, where 8 is the fastest.":
        "У libvpx-vp9 нет -preset: его скорость задаётся -cpu-used 0..8, где 8 — самая быстрая.",
    "This encoder has no tune option: there is no tune to choose for it.":
        "Этот кодировщик не имеет параметра tune: для него нет варианта tune.",
    # --- Render settings: GPU-id tooltip templates (src/ui/pages/render_settings.py) ---------------------
    "{backend} GPU ID -": "GPU {backend} —",
    "This backend reports no GPU: {backend} was not detected, so there is no id to choose.":
        "Этот бэкенд не сообщает о GPU: {backend} не обнаружен, поэтому выбирать нечего.",
    "This backend reports one GPU (id 0): there is nothing to choose.":
        "Этот бэкенд сообщает об одном GPU (id 0): выбирать нечего.",
    "Sets what GPU is used for {backend}": "Задаёт GPU для {backend}",
    # --- SettingsTab: quality preset / reuse tooltips (src/ui/tabs/SettingsTab.py) ----------------------
    "Speed or fidelity.\nBest quality: full precision, the model's own picture.\n"
    "Fast: about 1.6x faster - 8-bit inner layers, full precision at the ends. "
    "Very close to Best; fine line art can differ once the video is encoded.":
        "Скорость или точность.\nЛучшее качество: полная точность, собственное изображение модели.\n"
        "Быстро: примерно в 1,6 раза быстрее — 8-битные внутренние слои, полная точность на краях. "
        "Очень близко к «Лучшему»; тонкие контурные линии могут отличаться после кодирования видео.",
    "Not offered: the Fast preset needs Triton in the backend Python. "
    "Install the PyTorch/CUDA dependencies on the Download page.":
        "Не предлагается: для быстрого пресета нужен Triton в Python бэкенда. "
        "Установите зависимости PyTorch/CUDA на странице «Загрузки».",
    "Not offered on this card: it needs an NVIDIA card whose int8 tensor cores our kernels can "
    "target (Ampere / RTX 30-series or newer).":
        "Не предлагается на этой карте: нужна видеокарта NVIDIA с тензорными ядрами int8, "
        "под которые нацелены наши ядра (Ampere / RTX 30-й серии или новее).",
    "Not offered: {reason}.": "Не предлагается: {reason}.",
    "Skip re-upscaling frames that barely changed and reuse the previous result, corrected for "
    "whatever did change - about 1.9x faster on held animation. The gate still refuses frames it "
    "cannot certify, so this only decides whether it is allowed to try.":
        "Пропускать повторное увеличение почти не изменившихся кадров и переиспользовать "
        "предыдущий результат с поправкой на то, что всё же изменилось — примерно в 1,9 раза "
        "быстрее на статичной анимации. Шлюз всё равно отклоняет кадры, которые не может "
        "подтвердить, так что этот параметр лишь решает, разрешено ли пытаться.",
    "Decide reuse on the drawing instead of on the film: a 3 px low-pass with the scan's sub-pixel "
    "wobble compensated, and the reused frame is moved by that estimate. On a denoised animation "
    "this raises the reusable share from ~12% to ~64% at the same acceptance, because a "
    "half-pixel wobble of a 1-2 px line otherwise reads as a changed cel. It also means grain, "
    "dust dots and the scan's own jitter are NOT preserved on the reused frames - that is the "
    "trade this switch makes.":
        "Решать о переиспользовании по рисунку, а не по плёнке: низкочастотный фильтр 3 px "
        "с компенсацией субпиксельного дрожания скана, и переиспользованный кадр сдвигается по "
        "этой оценке. На очищенной от шума анимации это повышает долю переиспользуемых кадров "
        "с ~12% до ~64% при той же приемлемости, потому что полупиксельное дрожание линии 1–2 px "
        "иначе считается изменённым целлулоидом. Кроме того, зерно, пылинки и собственное "
        "дрожание скана НЕ сохраняются на переиспользуемых кадрах — таков компромисс этого "
        "переключателя.",
    # --- Preview action catalog labels and tips (src/preview/actions.py) ---------------------------------
    "Single picture (1)": "Одно изображение (1)",
    "Side by side: source | result (2)": "Рядом: исходник | результат (2)",
    "Split: source left of the divider (3)": "Разделение: исходник слева от разделителя (3)",
    "Zoom out (-)": "Уменьшить масштаб (-)",
    "Fit": "Вписать",
    "Fit the picture to the pane (0)": "Вписать изображение в панель (0)",
    "One source pixel per screen pixel (9)": "Один пиксель исходника на пиксель экрана (9)",
    "Zoom in (+)": "Увеличить масштаб (+)",
    "One frame back (,)": "На кадр назад (,)",
    "Play / pause": "Воспроизведение / пауза",
    "One frame forward (.)": "На кадр вперёд (.)",
    # --- Preview controls notes / accessible descriptions / overflow tooltip (src/preview/controls.py) ---
    "Video is not processed yet": "Видео ещё не обработано",
    "The render failed - no output was produced": "Рендер не удался — выходной файл не создан",
    "Preview control. Left/Right or Home/End move along the bar; Enter/Space activate; "
    "Up/Down leave the bar.":
        "Элемент управления предпросмотром. Влево/Вправо или Home/End перемещают по панели; "
        "Enter/Пробел активируют; Вверх/Вниз выходят из панели.",
    "More preview tools": "Ещё инструменты предпросмотра",
    "More preview tools. Left/Right or Home/End move along the bar; Enter/Space open; "
    "Up/Down leave.":
        "Ещё инструменты предпросмотра. Влево/Вправо или Home/End перемещают по панели; "
        "Enter/Пробел открывают; Вверх/Вниз выходят.",
    "Preview. Space plays or pauses; Left/Right seek one second back or forward, "
    "Shift+Left/Right ten; comma and period step one frame; Home and End go to the ends; "
    "1, 2 and 3 choose single, side by side or split; plus and minus zoom, 0 fits, "
    "9 is one to one; F11 toggles full screen.":
        "Предпросмотр. Пробел воспроизводит или ставит на паузу; Влево/Вправо перематывают "
        "на секунду назад или вперёд, Shift+Влево/Вправо — на десять; запятая и точка шагают "
        "на кадр; Home и End ведут к началу и концу; 1, 2 и 3 выбирают одно изображение, "
        "рядом или разделение; плюс и минус меняют масштаб, 0 вписывает, 9 — один к одному; "
        "F11 переключает полный экран.",
    # --- Preview scrubber accessible description (src/preview/timeline.py) -------------------------------
    "Scrubber. Space plays or pauses; Left/Right seek one second, Shift ten; "
    "comma and period step one frame; Home and End go to the ends. "
    "Enter enters edit mode and captures the position; arrows then seek; "
    "Enter commits and Esc reverts.":
        "Полоса прокрутки. Пробел воспроизводит или ставит на паузу; Влево/Вправо "
        "перематывают на секунду, Shift — на десять; запятая и точка шагают на кадр; "
        "Home и End ведут к началу и концу. Enter входит в режим правки и захватывает "
        "позицию; стрелки затем перематывают; Enter подтверждает, Esc отменяет.",
}
