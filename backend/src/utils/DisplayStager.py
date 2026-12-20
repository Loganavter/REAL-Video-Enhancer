"""One-frame-late staging for the display channel: the render loop submits, never waits.

The composited frame lives on the GPU, and a synchronous copy back would make every published frame
pay the device's whole latency - measured on this card (RTX 4060 Ti, 118-frame runs) at 0.5 ms median
but 1.1-2.2 ms in the tail, and the tail did not follow the byte count: it follows whatever the model,
the encoder and the desktop's own GPU clients are doing at that moment.

So the loop does not synchronise. `submit()` resizes the frame into the pane's box, copies it into a
page-locked host buffer with `non_blocking=True` and records an event; `take()` hands the PREVIOUS
frame's bytes back once that event has fired. A preview one frame late is invisible at the viewer's
2-5 Hz. The three pieces of the copy contract are the ones the deleted `PreviewStager` established
(`busy()` / `take()` / `submit()`); what changed is the source: the composite goes through the whole
model path, so a pane shows the picture the export is writing rather than a thumbnail of the source.

`submit_pair()` is the same contract for a COMPARE: the composite (result) and the input frame it came
from (original) are resized into the same box, copied into ONE page-locked buffer - the result first,
the original after it - and carry ONE event. One submission, one wait, one moment: two separate submits
would let the pane take a result whose partner belongs to a different frame, and a second event would
make the loop drain twice for the same pair.

Import stays torch-free so the harness can import this module on an interpreter without CUDA: the
torch handle is read lazily from `utils.Frame` (which only initialises it when a render builds a
Frame), and `submit` refuses to work when it is not there.
"""

from __future__ import annotations

from . import frame as frame_module

#: Luma coefficients for decoding a packed payload back to RGB for the preview pane
#: (kept in sync with `pytorch/torch_utils.py::_LUMA_MATRICES`).
_YUV_MATRICES = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
}


def fit_box(in_width: int, in_height: int, box_width: int, box_height: int) -> tuple[int, int]:
    """The largest `in_width x in_height` picture that fits the box, aspect preserved.

    The box is the pane's long side: a 1920x1080 frame into a 640x360 box becomes exactly 640x360, and a
    4:3 frame into the same box becomes 480x360 (fitted, never stretched). A frame smaller than the box is
    scaled up to it - the pane asked for that box. Never zero, never larger than the box.
    """
    in_width, in_height = max(1, int(in_width)), max(1, int(in_height))
    box_width, box_height = max(1, int(box_width)), max(1, int(box_height))
    scale = min(box_width / in_width, box_height / in_height)
    width = max(1, min(box_width, int(round(in_width * scale))))
    height = max(1, min(box_height, int(round(in_height * scale))))
    return width, height


class DisplayStager:
    """Resize a composited frame into the pane's box and copy it back without blocking the loop."""

    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)
        self.device = None        # resolved on first use: torch is initialised lazily
        self._torch = None
        self._pinned = None       # page-locked host buffer the device copies into
        self._event = None
        self._pending = False
        self._pending_time: float | None = None
        self._pending_fmt = 1
        self._pending_w = 0
        self._pending_h = 0
        self._pending_len = 0
        self._pending_has_original = False
        self._pending_original_index: int | None = None

    def busy(self) -> bool:
        """True while a frame is still crossing the link (one in flight, so nothing is lost)."""
        return self._pending

    def set_box(self, width: int, height: int) -> None:
        """Change the box frames are fitted into, without touching anything in flight.

        The next `submit` fits into the new box; a frame already staged keeps the geometry it was staged with, and its
        header (written by `publish`) names that geometry - so a resize is a sequence of whole frames, never a mix. The
        pane announces its box and the renderer applies it at a frame boundary, which is the shape the professional
        sources use for exactly this (mpv refuses to reconfigure while a frame is displaying; VLC only reshapes the
        viewport; OBS resizes the draw target, not the canvas).
        """
        self.width = max(2, int(width))
        self.height = max(2, int(height))

    def _handle(self):
        torch = frame_module._torch
        if torch is None:
            return None
        if self._torch is not torch:
            self._torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch

    def _raw_payload_picture(self, torch, frame):
        """Decode a packed yuv420p / yuv420p10le payload into a (1, 3, H, W) float RGB image, or None.

        The int8 tail writes the pipe payload itself (`RVE_TAIL_YUV` / `RVE_TAIL_YUV10`); the pane still
        needs an RGB picture, so the planes are expanded and converted with the same limited-range matrix
        the tail used. Only the preview pays this - the export path copies the payload untouched.
        """
        tensor = getattr(frame, "_tensor", None)
        if tensor is None:
            return None
        width = int(getattr(frame, "width", 0) or 0)
        height = int(getattr(frame, "height", 0) or 0)
        if width <= 0 or height <= 0:
            return None
        n = width * height
        cw, ch = (width + 1) // 2, (height + 1) // 2
        if int(tensor.numel()) != n + 2 * cw * ch:
            return None
        dtype = getattr(tensor, "dtype", None)
        uint8 = getattr(torch, "uint8", None)
        uint16 = getattr(torch, "uint16", None)
        if uint8 is not None and dtype == uint8:
            bits, matrix = 8, "bt709"
        elif uint16 is not None and dtype == uint16:
            bits = 10
            matrix = str(getattr(frame, "yuv10_matrix", "bt709") or "bt709").lower()
        else:
            return None
        try:
            y = tensor[:n].float().view(1, 1, height, width)
            u = tensor[n:n + cw * ch].float().view(1, 1, ch, cw)
            v = tensor[n + cw * ch:].float().view(1, 1, ch, cw)
            if ch != height or cw != width:
                import torch.nn.functional as F
                u = F.interpolate(u, size=(height, width), mode="nearest")
                v = F.interpolate(v, size=(height, width), mode="nearest")
            if bits == 8:
                sy, oy, sc, oc = 219.0, 16.0, 224.0, 128.0
            else:
                sy, oy, sc, oc = 876.0, 64.0, 896.0, 512.0
            y = (y - oy) / sy
            cb = (u - oc) / sc
            cr = (v - oc) / sc
            kr, kg, kb = _YUV_MATRICES.get(matrix, _YUV_MATRICES["bt709"])
            r = y + 2.0 * (1.0 - kr) * cr
            b = y + 2.0 * (1.0 - kb) * cb
            g = (y - kr * r - kb * b) / kg
            return torch.cat((r, g, b), dim=1).clamp(0.0, 1.0)
        except Exception:
            return None

    def _picture(self, torch, frame, target_w: int, target_h: int):
        """`frame` as a flat uint8 RGB tensor resized to `target_w x target_h`, or None when it is unusable.

        The device-side resize and the format normalisation live here, once, so a single picture and a pair's
        two halves are converted by the same code - a second copy of this arithmetic is how the halves would end
        up in different colour pipelines.
        """
        tensor = getattr(frame, "_tensor", None)
        raw = bool(getattr(frame, "_is_raw_payload", None) and frame._is_raw_payload())
        if raw:
            tensor = self._raw_payload_picture(torch, frame)
            if tensor is None:
                return None
        elif tensor is None:
            getter = getattr(frame, "get_frame_tensor", None)
            tensor = getter() if getter is not None else None
        if tensor is None or getattr(tensor, "dim", lambda: 0)() != 4:
            return None
        channels = int(tensor.shape[1])
        if channels < 1:
            return None
        in_height, in_width = int(tensor.shape[-2]), int(tensor.shape[-1])
        if target_w <= 0 or target_h <= 0:
            return None
        try:
            image = tensor[:, :3] if channels >= 3 else tensor[:, :1].expand(-1, 3, -1, -1)
            import torch.nn.functional as F
            mode = "area" if target_w < in_width or target_h < in_height else "bilinear"
            small = F.interpolate(image, size=(target_h, target_w), mode=mode)
            uint16 = getattr(torch, "uint16", None)
            if small.dtype == torch.uint8:
                rgb = small
            elif uint16 is not None and small.dtype == uint16:
                rgb = (small >> 8).to(torch.uint8)
            else:
                # NOT in place: the tensor belongs to the frame the writer is about to pack, and a
                # clamp/round into it would change the exported picture to make the preview brighter.
                rgb = (small.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            flat = rgb[0].permute(1, 2, 0).contiguous().reshape(-1)
        except Exception:
            return None
        n = target_w * target_h * 3
        if int(flat.numel()) != n:
            return None
        return flat

    def _source_picture(self, torch, frame):
        """`(frame, in_width, in_height)` for a frame the caller hands over, or None when it cannot be read."""
        if getattr(frame, "_is_raw_payload", None) and frame._is_raw_payload():
            width = int(getattr(frame, "width", 0) or 0)
            height = int(getattr(frame, "height", 0) or 0)
            if width <= 0 or height <= 0:
                return None
            return width, height
        tensor = getattr(frame, "_tensor", None)
        if tensor is None:
            getter = getattr(frame, "get_frame_tensor", None)
            tensor = getter() if getter is not None else None
        if tensor is None or getattr(tensor, "dim", lambda: 0)() != 4:
            return None
        return int(tensor.shape[-1]), int(tensor.shape[-2])

    def _begin(self, torch, total: int):
        """Make sure the pinned buffer holds `total` bytes and the event exists; returns the buffer."""
        if self._pinned is None or int(self._pinned.numel()) < total:
            self._pinned = torch.empty(total, dtype=torch.uint8, pin_memory=bool(self.device == "cuda"))
            self._event = torch.cuda.Event() if self.device == "cuda" else None
        return self._pinned

    def submit(self, frame, width: int | None = None, height: int | None = None,
               fmt: int = 1, time_s: float | None = None) -> bool:
        """Stage `frame` (a `utils.Frame.Frame`) into the box and start the copy back.

        `width`/`height` are the geometry the caller believes the frame has; the tensor's own shape is
        the authority (a header can lag the tensor it holds), so they are kept for the contract only.
        False when the frame cannot be shown (no torch, a raw YUV payload, a frame already in flight).

        One picture only: this is the seek path's submission (a forced frame has no partner of the same
        moment) and any caller that has no original to hand over. It CLEARS the pair state, so a single
        picture never inherits the previous publication's original.
        """
        if self._pending:
            return False
        torch = self._handle()
        if torch is None or frame is None:
            return False
        source = self._source_picture(torch, frame)
        if source is None:
            return False
        in_width, in_height = source
        target_w, target_h = fit_box(in_width, in_height, self.width, self.height)
        flat = self._picture(torch, frame, target_w, target_h)
        if flat is None:
            return False
        n = target_w * target_h * 3
        pinned = self._begin(torch, n)
        pinned[:n].copy_(flat, non_blocking=True)
        if self._event is not None:
            self._event.record()
        self._pending_fmt = int(fmt)
        self._pending_w = target_w
        self._pending_h = target_h
        self._pending_len = n
        self._pending_has_original = False
        self._pending_original_index = None
        #: The media time of THIS picture, or None when the caller could not name it. It travels with the staged
        #: payload because a normal render publishes one frame late: the time of the picture being PUBLISHED is the
        #: staged one, not whatever the newest frame carries.
        self._pending_time = time_s
        self._pending = True
        return True

    def submit_pair(self, result, source, time_s: float | None = None,
                    original_index: int | None = None) -> bool:
        """Stage `result` and its `source` as ONE payload (`result || original`) with ONE event.

        The pair's geometry is the RESULT's fit into the box; the source is resized to that same geometry, because
        one publication names one `width`/`height` per picture and the pane pairs the two halves at that size. Both
        halves are the same moment's pictures - the caller hands the frame it composited together with the input
        frame it read on that same iteration - so they are copied under a single event and read back as one unit.

        A result that cannot be shown answers False (nothing is staged). A SOURCE that cannot be shown (raw YUV,
        no tensor) degrades to the result alone: the pane still paints, and `take` says `has_original` is False -
        the extra picture is never the price of the picture.
        """
        if self._pending:
            return False
        torch = self._handle()
        if torch is None or result is None:
            return False
        fitted = self._source_picture(torch, result)
        if fitted is None:
            return False
        in_width, in_height = fitted
        target_w, target_h = fit_box(in_width, in_height, self.width, self.height)
        result_flat = self._picture(torch, result, target_w, target_h)
        if result_flat is None:
            return False
        n = target_w * target_h * 3
        source_flat = None
        if source is not None:
            # Same box, same geometry: the source's own aspect is not allowed to reshape the pair, it is fitted
            # into the RESULT's picture - the pane draws the two halves side by side at one size.
            source_flat = self._picture(torch, source, target_w, target_h)
        total = n * 2 if source_flat is not None else n
        pinned = self._begin(torch, total)
        pinned[:n].copy_(result_flat, non_blocking=True)
        if source_flat is not None:
            pinned[n:total].copy_(source_flat, non_blocking=True)
        if self._event is not None:
            # One record for the whole pair: a second one would make the loop drain the same pair twice.
            self._event.record()
        self._pending_fmt = 1
        self._pending_w = target_w
        self._pending_h = target_h
        self._pending_len = total
        self._pending_has_original = source_flat is not None
        self._pending_original_index = int(original_index) if (source_flat is not None
                                                             and original_index is not None) else None
        self._pending_time = time_s
        self._pending = True
        return True

    def take(self, force: bool = False) -> tuple[bytes, int, int, int, float | None, bool, int | None] | None:
        """`(payload, fmt, width, height, time_s, has_original, original_index)` of the previous frame, or None.

        `payload` is ONE picture (`width * height * 3`) unless `has_original`: then it is the pair,
        `result || original`, two pictures of that same geometry - the order the slot expects.

        `force` waits for the in-flight copy instead of answering None. Only the seek path uses it: a
        requested frame has to be on screen now, while a normal render can happily be one frame late.
        """
        if not self._pending:
            return None
        if self._event is not None and not self._event.query():
            if not force:
                return None
            self._event.synchronize()
        self._pending = False
        payload = self._pinned[:self._pending_len].numpy().tobytes()
        return (payload, self._pending_fmt, self._pending_w, self._pending_h, self._pending_time,
                self._pending_has_original, self._pending_original_index)
