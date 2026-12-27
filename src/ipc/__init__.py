"""Small platform primitives shared by the page and the preview package.

Not Qt, not UI: nothing in here may import PySide6 or name a widget, so the transport half of the preview package can
use it without going through the GUI package (the boundary wave, 2026-12-11: `preview/transport/channel.py` owns its
own shared block through this package, not through the render package).

`shared_flag` lives here: the pane's display block, the paused flag and the harness all create POSIX segments with the
same lifetime rules, and none of the three is a render-package concern.
"""
