"""RU catalogue domain module: queue/process surfaces (wave Q; keys are English source strings)."""

RU: dict[str, str] = {
    'Idle':
        'Ожидание',
    'Preparing':
        'Подготовка',
    'Building engine…':
        'Сборка движка…',
    'Rendering':
        'Рендеринг',
    'Finalising':
        'Финализация',
    'Paused':
        'Пауза',
    'Not yet started':
        'Ещё не начато',
    'just now':
        'только что',
    '{failed} of {total} failed; ':
        '{failed} из {total} не удалось; ',
    '{percent}% failed after {duration}.':
        '{percent}% — ошибка через {duration}.',
    'Cancelled at {percent}% after {duration}. Put it back to work from the queue menu.':
        'Отменено на {percent}% через {duration}. Верните задачу в работу через меню очереди.',
    '{duration} ago':
        '{duration} назад',
    '100% end for {duration}, {ended}. Duration: {source_duration}':
        '100% завершено за {duration}, {ended}. Длительность: {source_duration}',
    ' at {fps}':
        ' при {fps}',
    '{percent}% {elapsed} of {estimate}{speed}. Duration: {produced_duration} of {source_duration}':
        '{percent}%: {elapsed} из {estimate}{speed}. Длительность: {produced_duration} из {source_duration}',
    'stopped from outside the app':
        'остановлен извне приложения',
    'a forced stop or the memory killer':
        'принудительная остановка или убийца памяти',
    'the backend crashed':
        'бэкенд упал',
    'the render process was killed by ':
        'процесс рендера убит сигналом ',
    'the backend exited with code ':
        'бэкенд завершился с кодом ',
    'killed by {name}':
        'убит сигналом {name}',
    '; first: ':
        '; первым: ',
    "a forced stop or the system's out-of-memory killer":
        'принудительная остановка или системный убийца при нехватке памяти',
    "outside the app - on this machine usually the system's memory killer (earlyoom)":
        'вне приложения — на этой машине обычно системный убийца памяти (earlyoom)',
    'the render process was killed by {name}':
        'процесс рендера убит сигналом {name}',
    'the backend exited with code {code}':
        'бэкенд завершился с кодом {code}',
    'signal {signal}':
        'сигнал {signal}',
    '{failed} of {total} render processes failed (codes: {codes}); first: {first}':
        '{failed} из {total} процессов рендера завершились с ошибкой (коды: {codes}); первым: {first}',
    'a job has no input file':
        'у задачи нет входного файла',
    'the input file is missing: {name}':
        'входной файл отсутствует: {name}',
    'renderer stopped after {frames} of {expected} frames':
        'рендерер остановился на {frames} из {expected} кадров',
    'Rendering failed: ':
        'Ошибка рендера: ',
    'Properties…':
        'Свойства…',
    'Pause':
        'Пауза',
    'Resume':
        'Продолжить',
    'Cancel':
        'Отмена',
    'Put back to work':
        'Вернуть в работу',
    'Remove from queue':
        'Убрать из очереди',
    'Move Up':
        'Выше',
    'Move Down':
        'Ниже',
    'Output files in render queue already exist, do you want to overwrite?':
        'Выходные файлы в очереди рендера уже существуют, перезаписать их?',
    'Yes':
        'Да',
    'No':
        'Нет',
    '(no file)':
        '(нет файла)',
    'probe: {source}':
        'проба: {source}',
    'no probe answered':
        'ни одна проба не ответила',
    'Render Queue row {row} of {rows}':
        'Строка очереди рендера {row} из {rows}',
    ' · {selected} rows selected — showing row {row}':
        ' · выбрано строк: {selected} — показана строка {row}',
    'Container':
        'Контейнер',
    'File':
        'Файл',
    'Codec':
        'Кодек',
    'Resolution':
        'Разрешение',
    'Pixel format':
        'Формат пикселей',
    'Chroma subsampling':
        'Субдискретизация цветности',
    'Bit depth':
        'Глубина цвета',
    'Frame rate':
        'Частота кадров',
    'Frames':
        'Кадры',
    'Duration':
        'Длительность',
    'Colour space':
        'Цветовое пространство',
    'Colour primaries':
        'Основные цвета',
    'Transfer':
        'Передача цвета',
    'Colour range':
        'Цветовой диапазон',
    'Video':
        'Видео',
    'Streams':
        'Потоки',
    'Audio':
        'Аудио',
    'Subtitles':
        'Субтитры',
    'Audio {index}':
        'Аудио {index}',
    'Subtitle {index}':
        'Субтитр {index}',
    'Channels':
        'Каналы',
    'Sample rate':
        'Частота дискретизации',
    'Bit rate':
        'Битрейт',
    'Upscale model':
        'Модель увеличения',
    'Interpolation model':
        'Модель интерполяции',
    'Deblur model':
        'Модель размытия',
    'Denoise model':
        'Модель шумоподавления',
    'Decompress model':
        'Модель распаковки',
    'Scene-change model':
        'Модель смены сцен',
    'Upscale model arch':
        'Архитектура модели увеличения',
    'Models':
        'Модели',
    'Override upscale scale':
        'Переопределение масштаба увеличения',
    'Interpolate times':
        'Число интерполяций',
    'Dynamic scale optical flow':
        'Динамический масштаб оптического потока',
    'Slow motion mode':
        'Режим замедления',
    'Benchmark mode':
        'Режим тестирования',
    'HDR mode':
        'Режим HDR',
    'Tile size':
        'Размер тайла',
    'Segment start':
        'Начало сегмента',
    'Segment end':
        'Конец сегмента',
    'Encoder':
        'Кодировщик',
    'Coefficients':
        'Коэффициенты',
    'Queue':
        'Очередь',
    'Position':
        'Позиция',
    '{current} of {total}':
        '{current} из {total}',
    'State':
        'Состояние',
    'Failure':
        'Сбой',
    'Result':
        'Результат',
    'Added':
        'Добавлено',
    'Started':
        'Запущено',
    'Render duration':
        'Длительность рендера',
    '{duration} so far':
        '{duration} (пока что)',
    'Frames rendered':
        'Отрендерено кадров',
    'Per-frame cost':
        'Стоимость кадра',
    'Run report':
        'Отчёт о рендере',
    'Timestamps':
        'Метки времени',
    'Input path':
        'Входной путь',
    'Input size':
        'Размер входного файла',
    'Output path':
        'Выходной путь',
    'Output size':
        'Размер выходного файла',
    'Files':
        'Файлы',
    'Temporal reuse threshold':
        'Порог временного переиспользования',
    'Max chain':
        'Максимальная цепочка',
    'Statistic':
        'Статистика',
    'Quality preset':
        'Пресет качества',
    'int8 fit':
        'Подгонка int8',
    'Per-phase cost (ms/frame)':
        'Стоимость по фазам (мс/кадр)',
    'Processing speed':
        'Скорость обработки',
    'Note':
        'Примечание',
    'Discrepancy':
        'Расхождение',
    'From the run report — {report}':
        'Из отчёта о рендере — {report}',
    'From the run report':
        'Из отчёта о рендере',
    'this run report does not record {field}':
        'этот отчёт о рендере не записывает {field}',
    'this run report records no per-frame speed series':
        'этот отчёт о рендере не записывает ряд скорости по кадрам',
    "each point is frames/seconds between two samples, not the model's throughput":
        'каждая точка — кадры/секунды между двумя замерами, а не пропускная способность модели',
    '{frames} frames / {seconds} s = {rate} fps (window rate)':
        '{frames} кадров / {seconds} с = {rate} к/с (оконная скорость)',
    'the run reports {run_frames} frames, the series {frames} - the series counts a different counter':
        'отчёт сообщает {run_frames} кадров, ряд — {frames} — ряд считает другой счётчик',
    'Copy all':
        'Копировать всё',
    'Close':
        'Закрыть',
    'the file does not declare a container format':
        'файл не объявляет формат контейнера',
    'no probe reported a video codec for this file':
        'проба не сообщила видеокодек для этого файла',
    'no probe reported the frame size of this file':
        'проба не сообщила размер кадра для этого файла',
    'no probe reported a pixel format for this file':
        'проба не сообщила формат пикселей для этого файла',
    'the file does not declare chroma subsampling':
        'файл не объявляет субдискретизацию цветности',
    'no probe reported a bit depth for this file':
        'проба не сообщила глубину цвета для этого файла',
    'no probe reported a frame rate for this file':
        'проба не сообщила частоту кадров для этого файла',
    'no probe reported a frame count for this file':
        'проба не сообщила число кадров для этого файла',
    'no probe reported a duration for this file':
        'проба не сообщила длительность для этого файла',
    'the file does not declare a colour space':
        'файл не объявляет цветовое пространство',
    'the file does not declare colour primaries':
        'файл не объявляет основные цвета',
    'the file does not declare a transfer characteristic':
        'файл не объявляет характеристику передачи',
    'the file does not declare a colour range':
        'файл не объявляет цветовой диапазон',
    'no probe reported this field':
        'проба не сообщила это поле',
    'ffprobe is not available':
        'ffprobe недоступен',
    'the queue item carries no output path, so no run report can exist':
        'элемент очереди не имеет выходного пути, поэтому отчёт о рендере не может существовать',
    'no run report for this output ({path} is not there)':
        'нет отчёта о рендере для этого вывода ({path} отсутствует)',
    'the run report could not be read ({error})':
        'не удалось прочитать отчёт о рендере ({error})',
    'the run report is not a JSON object':
        'отчёт о рендере не является JSON-объектом',
    'this stream does not declare {field}':
        'этот поток не объявляет {field}',
    'the probe found no audio stream in this file':
        'проба не нашла аудиопотока в этом файле',
    'the probe found no subtitle stream in this file':
        'проба не нашла потока субтитров в этом файле',
    'this queue item carries no model file':
        'элемент очереди не содержит файла модели',
    'this queue item carries no render coefficient':
        'элемент очереди не содержит коэффициентов рендера',
    'this queue item carries no job state, so its run has no recorded outcome':
        'элемент очереди не содержит состояния задачи, поэтому результат запуска не записан',
    'the queue recorded an unknown state ({state})':
        'очередь записала неизвестное состояние ({state})',
    'empty':
        'пусто',
    'the run failed and the queue recorded no reason':
        'запуск завершился ошибкой, и очередь не записала причину',
    'the queue did not record when this item was added':
        'очередь не записала, когда этот элемент был добавлен',
    'this item has not started rendering':
        'этот элемент ещё не начинал рендер',
    'this item has not finished rendering':
        'этот элемент ещё не завершил рендер',
    'this run report records no frame count':
        'этот отчёт о рендере не записывает число кадров',
    'no run report records the frame count, and this item has not finished rendering':
        'ни один отчёт о рендере не записывает число кадров, а этот элемент ещё не завершил рендер',
    'this run report records no per-frame total':
        'этот отчёт о рендере не записывает общую стоимость кадра',
    'no run report for this output records what a frame cost this run':
        'ни один отчёт о рендере для этого вывода не записывает, сколько стоил кадр в этом запуске',
    'this queue item carries no input file':
        'элемент очереди не содержит входного файла',
    'there is no input path to read a size from':
        'нет входного пути, чтобы прочитать размер',
    'the file could not be read: {path} ({error})':
        'не удалось прочитать файл: {path} ({error})',
    'this queue item carries no output path':
        'элемент очереди не содержит выходного пути',
    'there is no output path to read a size from':
        'нет выходного пути, чтобы прочитать размер',
    'the output file is not there ({path})':
        'выходной файл отсутствует ({path})',
    'the output file could not be read: {path} ({error})':
        'не удалось прочитать выходной файл: {path} ({error})',
}
