# Fira Mono Medium (bundled)

The app's bundled face is **Fira Mono Medium** (`src/ui/text/bundled_fonts.py::FAMILY`): the Home page's 25 pt
display heading, the general info pane's monospace cells and the Default interface family all use it. On a host that
only has **Fira Code** installed, `fc-match "Fira Mono"` answers `NotoSans-Regular` and the heading silently renders
in the wrong face. The user's decision (2026-11-24, narrowed 2026-12-20) is to ship the one Medium face with the
application; Regular and Bold are not bundled.

Files, from the upstream [mozilla/Fira](https://github.com/mozilla/Fira) release (Fira Mono 3.206):

| file | style | bytes |
|---|---|---|
| `FiraMono-Medium.ttf` | Medium (500) | 173,516 |

Total bundled cost: **177,995 bytes** (173,516 TTF + 4,479 OFL license; ~174 KiB).

`OFL.txt` is the upstream license, SIL Open Font License 1.1. It ships next to the fonts so a packager cannot miss it:
the OFL requires the license to travel with the font files, and it permits bundling and redistribution inside a larger
work as long as the fonts themselves are not sold on their own and any derivative keeps the reserved names.

They are registered at runtime by `src/ui/text/bundled_fonts.py::ensure()` (called from `src/ui/theme/toolkit_boot.py::ensure()`
before the theme and before any page is built); nothing is installed system-wide, so an uninstalled copy of the app
still gets the face.
