"""Row text builders: job fields, states and props lines as plain immutable row text."""

from __future__ import annotations

import dataclasses
import html as _html
import os
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import Qt

from ....render_jobs import fps_text, percentage, short_duration, state_text, task_rate
from ...theme.stage_accents import stage_accent
from .constants import (
    QUEUE_META_FONT_PX,
    QUEUE_META_MAX_LINES,
    QUEUE_PROPS_CONTAINER_SEP,
    QUEUE_PROPS_DOT,
    QUEUE_PROPS_ITEM_GAP,
    QUEUE_REGION_BADGE,
    QUEUE_REGION_META,
    QUEUE_REGION_PATH,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_TITLE,
    QUEUE_TOOLTIP_PATH_PX,
    QUEUE_UNTITLED,
    _QUEUE_STAGE_LABEL_KEYS,
)

def _english_translate(key: str) -> str:
    """The default translator for the pure helpers: resolves a dotted key through the English pack."""
    from ...text import i18n

    return i18n.translate(key, "en")


# =====================================================================================================================
# the row's text: every string a row paints, derived from the job (and its state) - no widget, no queue
# =====================================================================================================================


@dataclass(frozen=True)
class QueueRowText:
    """What one row says. Immutable on purpose: a refresh compares two of these and restates only what moved."""

    title: str = ""
    meta: str = ""
    #: The pipeline with every stage's model file - what the tooltip states, and what the row paints when it fits.
    props: str = ""
    #: The same pipeline without the model files: what the row paints when the full line does not fit its column.
    props_short: str = ""
    #: Accent hex per stage in `props` order (the HTML properties cell colours each leading dot with these).
    props_accents: tuple[str, ...] = ()
    path: str = ""
    status_top: str = ""
    status_bottom: str = ""
    percent: str = ""
    # The tooltip is compared by the row's own `set_row_text` (it only calls QWidget.setToolTip), never by
    # `QueueRowText` equality: a language switch that changes only the hover line does not rebuild a row.
    tooltip: str = dataclasses.field(default="", compare=False)
    #: Per-REGION tooltip facts: `(region_id, text)` pairs, the second line of the title block addressed as
    #: `QUEUE_REGION_META`. A region that is not in the map states the row's own `tooltip` (the job's state line),
    #: which is what the whole cell showed before the user asked each region to state its own fact.
    region_tooltips: tuple[tuple[str, str], ...] = ()
    selected: bool = False
    key: str = ""


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _number(value: Any) -> str:
    """`24`, `23.976` - a rate as short as it is, never `24.000` and never `24.0` twice."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    text = f"{number:.3f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-") else ""


def _estimate(seconds: float) -> str:
    """An ETA as short as the unit allows, capped at two digits of hours (`12h34m`) - the status column's budget."""
    seconds = max(1.0, float(seconds))
    if seconds < 60:
        return f"{int(round(seconds))}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{rest}s" if rest else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def queue_row_title(job: Any, untitled: str | None = None) -> str:
    """The job's name without its folder and extension - "Untitled" when the job carries no name at all."""
    path = str(getattr(job, "inputFile", "") or "")
    stem = os.path.splitext(os.path.basename(path.replace("\\", "/")))[0].strip()
    if stem:
        return stem
    return _english_translate(QUEUE_UNTITLED) if untitled is None else untitled


def queue_row_meta(job: Any) -> str:
    """`1944 × 2160px, 60 FPS` - only the parts the job actually states (a placeholder job states few)."""
    width = _as_int(getattr(job, "videoWidth", 0))
    height = _as_int(getattr(job, "videoHeight", 0))
    rate = _number(getattr(job, "videoFps", 0))
    parts = []
    if width > 0 and height > 0:
        parts.append(f"{width} × {height}px")
    if rate:
        parts.append(f"{rate} FPS")
    return ", ".join(parts)


def _line_height(font_px: int) -> int:
    """How tall one painted line of `font_px` is, so a two-row block can split a band by real line heights."""
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        return max(1, int(QFontMetrics(ui_font(pixel_size=font_px)).lineSpacing()))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return max(1, font_px + 2)


def _meta_lines(text: str, width: int, font_px: int = QUEUE_META_FONT_PX) -> list[str]:
    """`text` on the fewest lines that fit `width`, up to `QUEUE_META_MAX_LINES`; it stays ONE line otherwise.

    A short column used to elide `1440 × 1080px, 23.976...` while the row has height for two lines ((measured 2026-12-02),
    crop 3). The rule is: one line when it fits, two when the words break into two lines that both fit, and a single
    line (which the row then elides) when even two would not - never three lines in a 44 px cell. A `, ` boundary is
    preferred over a word break, so the "1440 × 1080px," / "23.976 FPS" pair stays two whole facts.
    """
    text = str(text or "")
    width = max(0, int(width))
    if not text:
        return []
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return [text]
    if width <= 0 or metrics.horizontalAdvance(text) <= width:
        return [text]
    # The line is a list of facts separated by ", " ("1440 × 1080px, 23.976 FPS"). Prefer that boundary over a word
    # break: it keeps a fact whole ("23.976 FPS") instead of orphaning its unit on a line of its own.
    facts = [part.strip() for part in text.split(",") if part.strip()]
    if len(facts) == 2:
        pair = [f"{facts[0]},", facts[1]]
        if all(metrics.horizontalAdvance(line) <= width for line in pair):
            return pair
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}".strip()
        if current and metrics.horizontalAdvance(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) > QUEUE_META_MAX_LINES or any(metrics.horizontalAdvance(line) > width
                                                for line in lines[:QUEUE_META_MAX_LINES]):
        return [text]
    return lines


def _tooltip_path(path: str) -> str:
    """The full path for a tooltip, trimmed only when it is genuinely huge - the row's own elision rule.

    The row's path line elides to its ~100 px column; the tooltip is not that column, so it states the path in full
    until it passes `QUEUE_TOOLTIP_PATH_PX` (design px, measured in the same meta face the row paints it in). Past
    that it elides with `Qt`'s own rule, exactly like the row's line does.
    """
    path = str(path or "")
    if not path:
        return ""
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=QUEUE_META_FONT_PX))
        return metrics.elidedText(path, Qt.TextElideMode.ElideRight, QUEUE_TOOLTIP_PATH_PX)
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return path


def _row_file_name(path: str) -> str:
    """The file's own name (extension included) - the title region's tooltip fact."""
    return os.path.basename(str(path or "").replace("\\", "/"))


def _model_file_name(path: Any) -> str:
    """The model's file name (extension included), so a properties line names WHICH model will run."""
    return _row_file_name(str(path or ""))


def queue_row_region_tooltips(job: Any, *, text: "QueueRowText") -> tuple[tuple[str, str], ...]:
    """Each region's own fact, as `(region_id, text)` pairs - one tooltip per region, not one for the whole cell.

    (measured 2026-12-02)... На кнопке с разрешением -
    разрешение"*. The row used to answer the job's state line for every point of the cell (`queue_tooltip`), so the
    path showed a status and the resolution showed nothing. The map is: the name over the file's own name, the
    resolution over the resolution and rate, the path over the full path (the two ACTION captions - the glyph's "open
    the folder" and the "..."'s "queue menu" - are answered by the row itself, translated at display time, so this map
    stays a set of JOB facts and a language switch does not rewrite every row's text). A region missing from the map
    falls back to `QueueRowText.tooltip` (the row's own line).
    """
    facts: list[tuple[str, str]] = []
    source = str(getattr(job, "inputFile", "") or "")
    title = _row_file_name(source) or text.title
    if title:
        facts.append((QUEUE_REGION_TITLE, title))
    if text.meta:
        facts.append((QUEUE_REGION_META, text.meta))
    if text.props:
        # The tooltip always names the models, even when the row had to drop them to fit (`_props_rows`).
        facts.append((QUEUE_REGION_PROPS, text.props))
    if text.path:
        facts.append((QUEUE_REGION_PATH, _tooltip_path(text.path)))
    if text.percent:
        facts.append((QUEUE_REGION_BADGE, text.percent))
    return tuple(facts)


def queue_row_effective_scale(job: Any) -> int:
    """The upscale factor the job will actually RENDER at: its override when set, the model's native factor else.

    `overrideUpscaleScale` is what `render_command` hands the backend (`--override_upscale_scale`) and what the
    properties dialog states as the override; `modelScale` is the model's own factor, which for a custom entry is a
    tabled placeholder (4x) rather than what the user asked for. The row must print the job's decision, not the
    model's table value (measured 2026-12-02).
    """
    override = _as_int(getattr(job, "overrideUpscaleScale", 0))
    if override > 0:
        return override
    return max(1, _as_int(getattr(job, "modelScale", 1)) or 1)


def queue_row_stage_entries(job: Any, translate: Callable[[str], str] | None = None, *,
                            models: bool = True) -> list[tuple[str, str]]:
    """The row's pipeline as `(stage_key, word)` entries, in render order.

    The stage_key is the catalogue key (`Denoise`, `Upscale`, ...); the word carries the stage name, its factor and -
    when `models` - its model file. One builder for both forms, so the short line can never drift from the full one:
    the row paints the variant that fits and the tooltip always states the full one. `models=False` answers stage
    names and factors only. A model is named by its FILE, not by a table caption: two entries can share an
    "Upscale 4x" label and only the file says which one will run (defect 12, measured 2026-12-08) - and the row used
    to name the upscaler alone, so Denoise and Deblur ran unnamed while the pane said they were on (reported
    2026-12-11). The upscale factor is the job's EFFECTIVE one (`queue_row_effective_scale`).
    """
    tr = translate or _english_translate

    def named(stage: str, path: Any, extra: str = "") -> tuple[str, str]:
        word = f"{tr(_QUEUE_STAGE_LABEL_KEYS[stage])}{extra}"
        return stage, (f"{word} ({_model_file_name(path)})" if models and path else word)

    entries: list[tuple[str, str]] = []
    if getattr(job, "decompressModelFile", None):
        entries.append(named("Decompress", job.decompressModelFile))
    if getattr(job, "denoiseModelFile", None):
        entries.append(named("Denoise", job.denoiseModelFile))
    if getattr(job, "deblurModelFile", None):
        entries.append(named("Deblur", job.deblurModelFile))
    times = max(1, _as_int(getattr(job, "interpolateTimes", 1)) or 1)
    if getattr(job, "interpolateModelFile", None):
        entries.append(named("Interpolate", job.interpolateModelFile, f" {times}x"))
    if getattr(job, "upscaleModelFile", None):
        entries.append(named("Upscale", job.upscaleModelFile, f" {queue_row_effective_scale(job)}x"))
    return entries


def queue_row_stage_words(job: Any, translate: Callable[[str], str] | None = None, *,
                          models: bool = True) -> list[str]:
    """The row's pipeline as words (the text half of `queue_row_stage_entries`)."""
    return [word for _key, word in queue_row_stage_entries(job, translate, models=models)]


def _properties_line(words: list[str], job: Any) -> str:
    suffix = os.path.splitext(str(getattr(job, "outputPath", "") or ""))[1].lstrip(".").upper()
    stages = QUEUE_PROPS_ITEM_GAP.join(f"{QUEUE_PROPS_DOT} {word}" for word in words)
    if suffix:
        return f"{stages}{QUEUE_PROPS_CONTAINER_SEP}{suffix}" if stages else suffix
    return stages


def queue_row_properties(job: Any, translate: Callable[[str], str] | None = None, *,
                         models: bool = True) -> str:
    """The pipeline the job will run plus its output container:
    `● Denoise (drunet_color.pth)  ● Upscale 2x (m.pth) · MKV`.

    `models=True` names every stage's model file, which is what the row paints when it fits and what its tooltip always
    states; `models=False` is the short form the row falls back to when the names do not fit the column - stage names,
    factors and the container, no model files (2026-12-11: the line elided a model mid-name instead).
    The container is the outcome file's own suffix, uppercased, and is simply absent when the output path has none.
    """
    return _properties_line(queue_row_stage_words(job, translate, models=models), job)

def queue_row_status(job: Any, state: Any, *, translate: Callable[[str], str] | None = None) -> tuple[str, str]:
    """`(time, word)` for the status column - the time the job states, and WHAT happened under it.

    Pending says `—` (nothing to estimate yet) and no word; a running row states its estimate over the measured rate;
    a terminal row states the time it ran over its state word - `Finished`, `Failed` or `Cancelled` - because a stopped
    row used to state a duration and nothing about what had happened (measured 2026-12-08). The words go through the
    row's `translate` callable, so a Russian row says them in Russian.

    The numbers come from the job's own `JobState` - its clock and the rate the PROCESSING CORE published into
    `state.fps`; below a second of elapsed time (or before any progress) the estimate is noise, so the row states the
    elapsed time instead of a fabricated ETA. Nothing here measures a rate: `job` is kept for the call surface both
    views share, not read for arithmetic.
    """
    tr = translate or _english_translate
    if state is None or getattr(state, "status", "pending") == "pending":
        return ("\u2014", "")
    elapsed = float(state.elapsed()) if hasattr(state, "elapsed") else 0.0
    status = getattr(state, "status", "pending")
    if status in ("done", "failed"):
        key = "ui.queue.rows.status_finished" if status == "done" else "ui.queue.rows.status_failed"
        return (short_duration(elapsed), tr(key))
    if status == "cancelled":
        # A stopped job stays in the queue (measured 2026-12-03) and can be put back: the column states the time it ran
        # and the word for what happened. A job stopped before it ever started has no time to state, so the word keeps
        # the only slot instead of a fabricated `0s`.
        word = tr("ui.queue.rows.status_cancelled")
        return (short_duration(elapsed), word) if elapsed > 0 else (word, "")
    progress = float(getattr(state, "progress", 0.0) or 0.0)
    if progress >= 1.0:
        # EVERY frame is produced and the backend is finalising: the row must not divide a frozen frame count by a
        # clock that keeps running (that is how the rate decayed for seconds after 100 % - (measured 2026-12-02)). The
        # honest statement is the elapsed time, exactly as a finished row states it.
        return (short_duration(elapsed), "")
    # The rate is the CORE's, never this module's arithmetic (defect 3, 2026-12-08): `JobState.fps` is written from
    # the render-status block where a frame is actually finished. The row used to divide `progress * frames / elapsed`
    # here, so one moment read 24.6 fps on the row and 24 on the card. No frame has arrived -> the core states 0, and
    # the row states no rate (a build's few seconds against the job's whole count read as "99.9fps").
    rate = task_rate(state)
    if elapsed < 1.0:
        return (short_duration(elapsed), fps_text(rate))
    if progress <= 0.0:
        return (short_duration(elapsed), "")
    return (_estimate(elapsed * (1.0 - progress) / max(progress, 1e-6)), fps_text(rate))


def queue_row_text(job: Any, *, untitled: str | None = None, translate: Callable[[str], str] | None = None,
                   selected: bool = False, tooltip: str | None = None,
                   tr: Callable[[str], str] | None = None,
                   trf: Callable[..., str] | None = None) -> QueueRowText:
    """One row's whole text, from the job and its own state.

    `tooltip` is the caller's state line when it has one (the card reads the tab's ONE tooltip provider); omitted, the
    row spells the state out itself through the injected `tr`/`trf` translators, which is what a card built without
    the glue has (English identity when none is given).
    """
    path = str(getattr(job, "inputFile", "") or "")
    state = getattr(job, "state", None)
    top, bottom = queue_row_status(job, state, translate=translate)
    percent = ""
    if state is not None and getattr(state, "status", "pending") not in ("pending", "cancelled"):
        # A cancelled job's bar is not a measurement of anything current: the chip is absent, like a pending row's.
        percent = f"{percentage(state)}%"
    entries = queue_row_stage_entries(job, translate)
    short_words = [word for _key, word in queue_row_stage_entries(job, translate, models=False)]
    accents = tuple(stage_accent(key) or "" for key, _word in entries)
    text = QueueRowText(
        title=queue_row_title(job, untitled),
        meta=queue_row_meta(job),
        props=_properties_line([word for _key, word in entries], job),
        props_short=_properties_line(short_words, job),
        props_accents=accents,
        path=path,
        status_top=top,
        status_bottom=bottom,
        percent=percent,
        tooltip=state_text(state, tr=tr, trf=trf) if tooltip is None else str(tooltip),
        selected=bool(selected),
        key=path,
    )
    return dataclasses.replace(text, region_tooltips=queue_row_region_tooltips(job, text=text))


def _props_line_fits(text: str, width: int, font_px: int) -> bool:
    """Whether the pipeline line would be painted WHOLE at `width` (a `ButtonRow` elides with an ellipsis otherwise).

    The instrument is `_meta_lines`' - `QFontMetrics` of the toolkit's own font at the row's size - and it is measured
    against the column the row HAS, not a design minimum: the compact card's column is a third of the tab's.
    """
    width = int(width)
    if width <= 0 or not str(text or ""):
        return False
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return True
    # 2 px of slack: the button's own content is inset, and a line that only fits by a hair would still elide.
    return metrics.horizontalAdvance(str(text)) <= max(0, width - 2)


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split `text` on `separator` outside parentheses (a model file can contain ` (1) `-style parentheses)."""
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            parts.append(text[start:index])
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(text[start:])
    return parts


def _rfind_top_level(text: str, separator: str) -> int:
    """Index of the last `separator` outside parentheses, or -1."""
    depth = 0
    found = -1
    index = 0
    while index < len(text):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            found = index
            index += len(separator)
            continue
        index += 1
    return found


def _props_parts(full: str) -> tuple[list[tuple[str, str | None]], str | None]:
    """Split `● Stage (model)  ● Stage (model) · MKV` into `([(head, model|None), ...], container|None)`.

    Stages are separated by the dot marker (`QUEUE_PROPS_DOT`) outside parentheses, so a model file named like
    `2x-Custom-Anime(1).pth` stays one segment. The container after the last middle dot is fixed text. A bare stage
    or the container has `model=None`.
    """
    text = str(full or "")
    container = None
    cut = _rfind_top_level(text, QUEUE_PROPS_CONTAINER_SEP)
    if cut >= 0:
        container = text[cut + len(QUEUE_PROPS_CONTAINER_SEP):].strip() or None
        text = text[:cut]
    parsed: list[tuple[str, str | None]] = []
    for segment in _split_top_level(text, QUEUE_PROPS_DOT):
        segment = segment.strip()
        if not segment:
            continue
        open_at = segment.find(" (")
        if open_at > 0 and segment.endswith(")"):
            parsed.append((segment[:open_at], segment[open_at + 2:-1]))
        else:
            parsed.append((segment, None))
    return parsed, container


def _props_join(stage_parts: list[str], container: str | None) -> str:
    """Reassemble a properties line with the dot grammar (dot left of every stage, `·` before the container)."""
    stages = QUEUE_PROPS_ITEM_GAP.join(
        f"{QUEUE_PROPS_DOT} {part}" for part in stage_parts if part
    )
    if container:
        return f"{stages}{QUEUE_PROPS_CONTAINER_SEP}{container}" if stages else container
    return stages


def _strip_model_extensions(full: str) -> str:
    """`full` with each model file's extension cut (`2x-AniScale.pth` -> `2x-AniScale`), stages untouched."""
    stages, container = _props_parts(full)
    parts = [f"{head} ({os.path.splitext(name)[0]})" if name is not None else head
             for head, name in stages]
    return _props_join(parts, container)


def _fit_props_line(full: str, width: int, font_px: int) -> str | None:
    """`full` with the model names elided greedily, left to right, into the width the stage words leave.

    The user asked for the names to be cut with an ellipsis instead of
    deleted wholesale (2026-12-13): when one model did not fit, BOTH model
    names used to vanish into the short form. Every stage keeps its name
    (factor included) and the container. The width is spent in order: a
    model that fits whole keeps its full name untouched, only the one the
    budget runs out on is elided (`● Deblur (nafnet_gopro1x)  ● Upscale 2x
    (2x-AniS…) · MKV`), and stages after it lose their model (not even the
    ellipsis fits) while keeping their stage word. `None` when the stage
    words alone do not fit - the caller falls back to the short form then.
    """
    width = int(width)
    if width <= 0 or not str(full or ""):
        return None
    try:
        from PySide6.QtGui import QFontMetrics

        from sli_ui_toolkit.managers import ui_font

        fm = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return None

    available = max(0, width - 2)  # the same 2px slack as `_props_line_fits`
    # The painted line drops the model files' extension (`2x-AniScale.pth` -> `2x-AniScale`): the tooltip keeps
    # the full file name, the cell does not spend its width on `.pth` (2026-12-13).
    stages, container = _props_parts(full)
    if not any(name is not None for _head, name in stages):
        return full

    def assemble(shown: list[str | None]) -> str:
        parts = [f"{head} ({name})" if name is not None else head
                 for (head, _model), name in zip(stages, shown)]
        return _props_join(parts, container)

    ellipsis_w = fm.horizontalAdvance("…")
    # The fixed cost keeps each model's parentheses too (`Head ()`); budgeting only the bare words made the greedy
    # pass overshoot and return None for every width between the short form and the full line.
    fixed = _props_join([f"{head} ()" if model is not None else head for head, model in stages], container)
    budget = available - fm.horizontalAdvance(fixed)
    if budget < ellipsis_w:
        return None

    # Greedy left to right (2026-12-13): a model that fits whole keeps its full name; only the one the
    # remaining budget runs out on is elided, and stages after it lose their model entirely.
    shown: list[str | None] = []
    remaining = budget
    for _head, name in stages:
        if name is None:
            shown.append(None)
            continue
        clean = os.path.splitext(name)[0]
        advance = fm.horizontalAdvance(clean)
        if advance <= remaining:
            shown.append(clean)
            remaining -= advance
        elif remaining >= ellipsis_w:
            # Do not paint a bare `(…)` when only the ellipsis fits: drop the model file instead, keeping the stage
            # word clean (the tooltip still states the whole line).
            elided = fm.elidedText(clean, Qt.TextElideMode.ElideRight, remaining)
            if elided and elided != "…":
                shown.append(elided)
            else:
                shown.append(None)
            remaining = 0
        else:
            shown.append(None)

    fitted = assemble(shown)
    return fitted if fm.horizontalAdvance(fitted) <= available else None


def _props_html(line: str, accents: tuple[str, ...]) -> str | None:
    """Inline HTML for the stage-marked properties line: each `●` becomes an accent-coloured span."""
    if QUEUE_PROPS_DOT not in line or not accents:
        return None
    parts = line.split(QUEUE_PROPS_DOT)
    out = [_html.escape(parts[0])]
    for index, part in enumerate(parts[1:]):
        accent = accents[index] if index < len(accents) else ""
        if accent:
            out.append(f'<span style="color:{accent}">{QUEUE_PROPS_DOT}</span>')
        else:
            out.append(QUEUE_PROPS_DOT)
        out.append(_html.escape(part))
    return "".join(out)
