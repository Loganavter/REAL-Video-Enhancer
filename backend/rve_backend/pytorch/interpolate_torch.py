import torch
import torch.nn.functional as F
from abc import ABCMeta, abstractmethod
from queue import Queue

from ..utils.ssim import SSIM

# from backend.rve_backend.pytorch.InterpolateArchs.GIMM import GIMM
from .InterpolateArchs.detect_interpolate_arch import ArchDetect
from .interpolate_gmfss import InterpolateGMFSSTorch
from .interpolate_gimm import InterpolateGIMMTorch
from .interpolate_rife import InterpolateRifeTorch, InterpolateRIFEDRBA
from .interpolate_ifrnet import InterpolateIFRNetTorch


class InterpolateFactory:
    @staticmethod
    def build_interpolation_method(interpolate_model_path, backend, drba=False, **options):
        """Resolve the interpolation class for a model.

        ``preflight``/``preflight_frames``/``trt_flavor`` are accepted here and passed to the
        constructed class by :meth:`build_interpolation`; RIFE reads them in ``__init__`` and
        forwards them to the TensorRT handler (resolved preflight fast -> RTX, best -> standard).
        """
        ad = ArchDetect(interpolate_model_path)
        base_arch = ad.getArchBase()
        match base_arch:
            case "rife":
                if drba:
                    return InterpolateRIFEDRBA
                return InterpolateRifeTorch
            case "gimm":
                return InterpolateGIMMTorch
            case "gmfss":
                return InterpolateGMFSSTorch
            case "ifrnet":
                return InterpolateIFRNetTorch  # IFRNet is a RIFE based architecture

    @staticmethod
    def build_interpolation(interpolate_model_path, backend, drba=False, **options):
        """Resolve and instantiate the interpolator, passing preflight/flavor through unchanged."""
        method = InterpolateFactory.build_interpolation_method(
            interpolate_model_path, backend, drba
        )
        # The selector consumes backend/drba/modelPath but the constructed interpolator needs
        # them too (RIFE chooses its backend from the `backend` argument). Keep them in the
        # forwarded options instead of dropping the selector's positional arguments.
        options.setdefault("modelPath", interpolate_model_path)
        options.setdefault("backend", backend)
        options.setdefault("drba", drba)
        return method(**options)
