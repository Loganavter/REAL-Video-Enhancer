"""Process-owning support that is not the previewer's: today, the render job.

The render job lived in `src/preview/` until the boundary wave (2026-12-11). It is not about showing a picture: it
starts the backend process, reads its stream, keeps the return codes, decides whether a finished pass may leave its
frame on the pane, and feeds the run card. It imported the page's packages (`src.ui.files`,
`src.ui.render.{inference_limit,render_failure,render_log,terminal_log}`) and that made the preview package look like it
depended on the page - the edge was real, but the module was in the wrong package. The Qt-free render domain now lives
in `src.render.{inference_limit,render_failure,render_log,terminal_log}`, so this package imports render/core only.

The `RenderJobController` still drives the pane through an injected host; nothing else about it changed.
"""
