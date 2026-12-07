#!/usr/bin/env python3
"""Render the five tile loops from the committed mockup, at the shape asked for.

Why this file exists. The five ``assets/tiles/<effect>.webp`` loops were rendered from this mockup by a
script that was never committed, so the next re-render had to guess. Worse, the ``*_square.webp`` files
were produced by containing the 240x160 wide loop in a 240x240 frame: the top and bottom 40 px were the
plate colour, i.e. a letterbox, and the owner rejected it (2026-12-05). The mockup's draw loop is
height-normalised - ``const H = 120; s = ph / H; effect(g, pw / s, t, view)`` - so a square canvas gives a
genuine square composition (``w = pw / s = 120`` logical px), not a crop and not a stretch.

This script drives headless Chromium through chromedriver and:

1. loads the mockup unchanged (``tiles(1).html`` is the tracked source);
2. pauses its ``requestAnimationFrame`` loop and calls the captured frame callback at a fixed clock
   (``t = i / 15``, 66 frames), on canvases resized to the requested pixel size;
3. applies the patch set the committed wide loops were rendered with, recovered from those loops and
   measurable against them (see ``_patch_source``): the wipe is one-way and runs once per loop, the
   per-effect phase offsets are gone, upscale never shrinks back, the wipe cards carry no `до`/`после`
   captions (the sweep and its handle already name the sides), and interpolation is a before/after
   sweep between a low-rate lane and the 60 fps one instead of two stacked lanes. That low lane HOLDS the
   ball on each of its samples - the only honest way to show a low rate in a 15 fps clip - and draws no
   ghost trail; its pill names 30 fps (the RIFE x2 input rate) while the motion is coarser, 6 fps, which
   is what reads as "choppy" at 15 fps capture. Because identical frames would be merged by the WebP anim
   encoder (66 -> 62, breaking the widget's fixed 15 fps stepping), the sweep starts on the FIRST frame so
   every frame differs. Rendering at ``--size 240x160 --prefix ""`` still reproduces the committed wide
   loops to a mean |diff| of ~3/255 per effect (encoding noise) for the four untouched effects, which is
   the check that the patch set is the one those files came from.
4. encodes each effect to an animated WebP (15 fps, 66 frames, loop 0) and writes the 96x96 button render
   by uniform downscale.

Usage (from the repository root):

    python3 design/mockups/tiles/capture_tile_loops.py                 # square 240 + 96, into assets/tiles
    python3 design/mockups/tiles/capture_tile_loops.py --size 240x160 --prefix "" --out /tmp/opencode/wide
    python3 design/mockups/tiles/capture_tile_loops.py --only interp   # one effect while iterating

``--size 240x160 --prefix ""`` reproduces the wide set and is the check that this patch set still matches
the committed wide loops (``--compare`` reports the mean absolute error per effect).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOCKUP = HERE / "tiles(1).html"
ROOT = HERE.parents[2]
ASSETS = ROOT / "assets" / "tiles"
EFFECTS = ("interp", "decomp", "denoise", "deblur", "upscale")
FRAMES = 66
FPS = 15
SMALL = 96

#: The wipe the committed wide loops show, measured off them and fitted frame by frame: a 7-frame hold on
#: the fully damaged picture, then a smoothstep to fully processed over frames 7..32, then the clean picture
#: for the rest of the loop. The mockup's authored expression is a backward-and-forward cosine; the wide set
#: (and therefore this one) is one-way. ``ease`` is the mockup's own smoothstep.
WIPE_P = (
    "const p = view.still ? .5 : ease(clamp((t - 7 / 15) / (25 / 15)));"
)
AUTHORED_P = "const p = view.still ? .5 : clamp(.5 - .65 * Math.cos(t * TAU / 4.4));"

#: Interpolation after the before->after change: every lane keeps the authored geometry but sits at
#: ``top = 30`` so one lane is centred; the wipe reveals the smooth 60 fps lane over the 8 fps one.
INTERP = """  /* Интерполяция: слева 60 fps (плавно), справа 8 fps (рывки) - та же before/after-шторка */
  function interpolation(g, w, t, view) {
    g.fillStyle = '#161922';
    g.fillRect(0, 0, w, H);

    // The sweep starts on the FIRST frame. A static stretch would hold the low lane alone, and a 4 fps hold
    // makes those frames identical - the WebP anim encoder merges identical frames (66 -> 62), which breaks the
    // 15 fps / 66-frame grid the widget steps by. With the curtain moving from frame 0 every frame differs.
    const p = view.still ? .5 : ease(clamp(t / 2.2));
    const x = p * w;

    const lane = (fps, ticks, color) => {
      const ball = (time) => {
        const u = (time * .42) % 2;
        const bx = 12 + (w - 24) * (u < 1 ? u : 2 - u);
        const by = 30 + 42 - Math.abs(Math.sin(time * 3.4)) * 31;
        g.globalAlpha = 1;
        circle(g, bx, by, view.large ? 9 : 12);
      };
      g.fillStyle = color;
      // ONE ball per lane, no comet: the ghost trail (10 ghosts on the 60 fps lane, 3 on the 8 fps one) read
      // as a smeared tail over the picture (owner, 2026-12-07: "нужно убрать хвосты у анимаций кружков, ну
      // или же госты"). The LOW lane really holds: the ball sits on a 1/fps sample and jumps to the next one,
      // so its motion is what the eye reads, not a caption. 6 fps, not the label's rate - at a 15 fps capture
      // an 8 fps hold survives 1-2 frames and reads as smooth, 4 fps reads like a slideshow, and 6 holds the
      // ball for 2-3 frames, which steps visibly without stuttering (owner, 2026-12-07: "4 фпс чёт перебор.
      // давай 6").
      const now = fps > 8 ? t : Math.floor(t * fps) / fps;
      ball(now);

      const current = Math.floor(t * fps) % ticks;
      const step = (w - 12) / ticks;
      for (let i = 0; i < ticks; i++) {
        g.globalAlpha = i === current ? 1 : .35;
        g.fillRect(6 + i * step, 83, Math.max(step - 2, 1), 3.5);
      }
      g.globalAlpha = 1;
    };

    lane(6, 8, '#aeb7cc');          // 6 fps of motion; the pill names the source rate the tile illustrates
    if (p > 0) {
      g.save();
      g.beginPath(); g.rect(0, 0, x, H); g.clip();
      g.fillStyle = '#161922';
      g.fillRect(0, 0, x, H);
      lane(60, 36, '#fbbf24');
      g.restore();
    }
    if (p > 0 && p < 1) {
      g.fillStyle = '#fff';
      g.fillRect(x - .9, 0, 1.8, H);
      circle(g, x, H / 2, 4.5);
    }
    if (view.large) {
      if (x > 42) tag(g, '60 fps', 5, 4);
      if (w - x > 30) tag(g, '30 fps', w - 5, 4, true);
    }
  }

"""


def _patch_source(html: str) -> str:
    """Apply the wide-set behaviour to the mockup's animation script, in place."""
    if AUTHORED_P not in html:
        raise SystemExit(f"the mockup's wipe expression changed; expected:\n  {AUTHORED_P}")
    html = html.replace(AUTHORED_P, WIPE_P)
    # The mocked phases hid which half of the cosine a tile started on; the wide set removed them.
    for phase in ("t + .6", "t + 1.7", "t + 2.8"):
        html = html.replace(phase, "t")
    # Upscale used to shrink back to x1 at u >= .9; hold the final frame instead. The wide set drives u
    # from the loop clock (4.4 s), not the authored 5 s, so the last frame is never a shrinking one.
    html = html.replace(
        "const u = view.still ? .75 : (t / 5) % 1;",
        "const u = view.still ? .75 : Math.min((t / 4.4) % 1, .85);",
    )
    # Replace the stacked two-lane interpolation with the before/after wipe between the two lanes.
    start = html.find("  /* Интерполяция:")
    end = html.find("  /* Апскейл:")
    if start < 0 or end < 0 or end < start:
        raise SystemExit("could not locate the interpolation block in the mockup")
    html = html[:start] + INTERP + html[end:]
    # The wipe cards carry no caption (owner, 2026-12-07: "убери плашки 'до' и 'после'"). The mockup's two
    # corner tags were the only text on those three clips; the sweep and its handle already say which side is
    # the damaged one and which is the result.
    wipe_tags = (
        "      if (x > 42) tag(g, 'после', 5, 5);\n"
        "      if (w - x > 30) tag(g, 'до', w - 5, 5, true);\n"
    )
    if wipe_tags not in html:
        raise SystemExit("the mockup's wipe captions changed; expected:\n" + wipe_tags)
    html = html.replace(wipe_tags, "")
    # Pause the page's own clock before the animation script runs: the capture drives the frames.
    hook = (
        "<script>window.__raf=[];window.requestAnimationFrame=function(cb){"
        "window.__raf.push(cb);return window.__raf.length;};</script>\n"
    )
    html = html.replace("</head>", hook + "</head>", 1)
    return html


# --------------------------------------------------------------------------- chromedriver (HTTP, stdlib only)


class Driver:
    def __init__(self, binary: str | None = None):
        self.port = _free_port()
        self.proc = subprocess.Popen(
            ["chromedriver", f"--port={self.port}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.base = f"http://127.0.0.1:{self.port}"
        self.session = None
        for _ in range(100):
            try:
                self._call("GET", "/status")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.1)
        else:
            self.stop()
            raise SystemExit("chromedriver did not start")
        options = {
            "browserName": "chrome",
            "goog:chromeOptions": {
                "binary": binary or shutil.which("chromium") or shutil.which("google-chrome-stable"),
                "args": [
                    "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=1", "--window-size=1280,1024",
                    "--allow-file-access-from-files", "--disable-dev-shm-usage",
                ],
            },
        }
        answer = self._call("POST", "/session", {"capabilities": {"alwaysMatch": options}})
        self.session = answer["value"]["sessionId"]

    def _call(self, method: str, path: str, payload=None, timeout: float = 120.0):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    def get(self, url: str) -> None:
        self._call("POST", f"/session/{self.session}/url", {"url": url})

    def execute(self, script: str, args=None):
        answer = self._call(
            "POST", f"/session/{self.session}/execute/sync",
            {"script": script, "args": args or []},
        )
        value = answer.get("value")
        if isinstance(value, dict) and value.get("error"):
            raise RuntimeError(value.get("message", value))
        return value

    def stop(self) -> None:
        try:
            if self.session:
                self._call("DELETE", f"/session/{self.session}")
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# --------------------------------------------------------------------------- capture


SETUP = """
const W = arguments[0], H = arguments[1];
const faces = [...document.querySelectorAll('.tile__face canvas.fx')];
faces.forEach(el => {
  el.style.position = 'fixed';
  el.style.left = '0px';
  el.style.top = '0px';
  el.style.width = W + 'px';
  el.style.height = H + 'px';
  el.style.flex = 'none';
});
window.__capture = (ms) => {
  const cb = window.__raf.pop();
  window.__raf.length = 0;
  if (!cb) throw new Error('the mockup stopped its animation loop');
  cb(ms);
  return faces.map(el => el.toDataURL('image/png'));
};
return {ratio: devicePixelRatio, effects: faces.map(el => el.dataset.fx)};
"""

CAPTURE = """
const urls = window.__capture(arguments[0]);
return urls;
"""


def render(html: str, width: int, height: int, outdir: Path, only=()) -> None:
    page = outdir / "_render.html"
    page.write_text(html, encoding="utf-8")
    driver = Driver()
    try:
        driver.get(page.as_uri())
        info = driver.execute(SETUP, [width, height])
        effects = info["effects"]
        if info.get("ratio") != 1:
            raise SystemExit(f"devicePixelRatio is {info.get('ratio')}, expected 1 for an exact render")
        if effects != list(EFFECTS):
            raise SystemExit(f"canvas order {effects} does not match {list(EFFECTS)}")
        frames_dir = outdir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        selected = [e for e in EFFECTS if not only or e in only]
        for index in range(FRAMES):
            urls = driver.execute(CAPTURE, [index * 1000.0 / FPS])
            for effect, url in zip(effects, urls):
                if effect not in selected:
                    continue
                head, _, payload = url.partition(",")
                if head != "data:image/png;base64":
                    raise SystemExit(f"{effect} frame {index}: unexpected data URL")
                target = frames_dir / effect
                target.mkdir(exist_ok=True)
                (target / f"{index:03d}.png").write_bytes(base64.b64decode(payload))
            if index % 10 == 0:
                print(f"  frame {index:02d}/{FRAMES}", flush=True)
    finally:
        driver.stop()
    return selected


def encode(outdir: Path, out: Path, prefix: str, selected) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to encode the loops")
    for effect in selected:
        source = outdir / "frames" / effect / "%03d.png"
        target = out / f"{effect}{prefix}.webp"
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-framerate", str(FPS), "-i", str(source),
             "-c:v", "libwebp_anim", "-lossless", "0", "-q:v", "82", "-loop", "0", "-an", str(target)],
            check=True,
        )
        print(f"  {target.name}: {target.stat().st_size // 1024} KiB", flush=True)


def downscale(out: Path, prefix: str, small_prefix: str, size: int, selected) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to resize the loops")
    for effect in selected:
        source = out / f"{effect}{prefix}.webp"
        target = out / f"{effect}{small_prefix}.webp"
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(source),
             "-vf", f"scale={size}:{size}:flags=lanczos",
             "-c:v", "libwebp_anim", "-lossless", "0", "-q:v", "82", "-loop", "0", "-an", str(target)],
            check=True,
        )
        print(f"  {target.name}: {target.stat().st_size // 1024} KiB", flush=True)


def probe(path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise SystemExit("ffprobe is required to verify the loops")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)["streams"][0]


def compare(frames_dir: Path, reference: Path, effects) -> None:
    """Mean absolute error against a committed loop, frame by frame (the patch-set regression check)."""
    from PIL import Image, ImageChops, ImageStat

    for effect in effects:
        ref_dir = frames_dir / f"ref_{effect}"
        ref_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [shutil.which("ffmpeg"), "-y", "-v", "error", "-i", str(reference / f"{effect}.webp"),
             str(ref_dir / "%03d.png")],
            check=True,
        )
        total, count = 0.0, 0
        for index in range(FRAMES):
            mine = Image.open(frames_dir / effect / f"{index:03d}.png").convert("RGB")
            ref = Image.open(ref_dir / f"{index + 1:03d}.png").convert("RGB")
            if ref.size != mine.size:
                ref = ref.resize(mine.size)
            stat = ImageStat.Stat(ImageChops.difference(mine, ref))
            total += sum(stat.mean) / 3
            count += 1
        print(f"  {effect}: mean |diff| {total / count:.2f}/255 vs {reference.name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", default="240x240", help="canvas pixels, e.g. 240x240 or 240x160")
    parser.add_argument("--prefix", default="_square", help="asset name suffix ('' for the wide set)")
    parser.add_argument("--out", default=str(ASSETS), help="output directory")
    parser.add_argument("--small", type=int, default=SMALL, help="also write <prefix>_small at this size (0 = off)")
    parser.add_argument("--only", nargs="*", default=(), help="subset of effects, for iterating")
    parser.add_argument("--compare", action="store_true", help="report mean |diff| against the committed loops")
    parser.add_argument("--keep-frames", action="store_true", help="leave the decoded PNGs in the output dir")
    args = parser.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    html = _patch_source(MOCKUP.read_text(encoding="utf-8"))

    work = Path(tempfile.mkdtemp(prefix="tile-loops-", dir=os.environ.get("TMPDIR", "/tmp/opencode")))
    print(f"rendering {width}x{height} from {MOCKUP.name}", flush=True)
    try:
        selected = render(html, width, height, work, only=set(args.only))
        encode(work, out, args.prefix, selected)
        if args.small:
            small_prefix = f"{args.prefix}_small" if args.prefix else "_small"
            downscale(out, args.prefix, small_prefix, args.small, selected)
        for effect in selected:
            stream = probe(out / f"{effect}{args.prefix}.webp")
            print(
                f"  {effect}{args.prefix}.webp: {stream['width']}x{stream['height']} "
                f"{stream['nb_read_frames']} frames @ {stream['r_frame_rate']} fps",
                flush=True,
            )
        if args.compare:
            compare(work / "frames", ASSETS, selected)
    finally:
        if args.keep_frames:
            print(f"frames kept in {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
