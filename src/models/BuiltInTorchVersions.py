from dataclasses import dataclass

@dataclass
class TorchVersion:
    torch_version: str
    torchvision_version: str
    cuda_version: str
    rocm_version: str
    xpu_version: str
    mps_version: str

class Torch2_9(TorchVersion):
    torch_version = "2.9.0"
    torchvision_version = "0.24.0"
    cuda_version = "+cu130"
    rocm_version = "+rocm6.4"
    xpu_version = "+xpu"
    mps_version = ""

class Torch2_8(TorchVersion):
    torch_version = "2.8.0"
    torchvision_version = "0.23.0"
    cuda_version = "+cu129"
    rocm_version = "+rocm6.4"
    xpu_version = "+xpu"
    mps_version = ""
   

class Torch2_6(TorchVersion):
    torch_version = "2.6.0"
    torchvision_version = "0.21.0"
    cuda_version = "+cu118"
    rocm_version = "+rocm6.2.4"
    xpu_version = "+xpu"
    mps_version = ""

class Torch2_15(TorchVersion):
    # CUDA 2.15.0+cu132 is the verified TensorRT dual-stack runtime (see src/integrations/TrtStacks.py).
    torch_version = "2.15.0"
    # Verified in the isolated torch 2.15.0+cu132 probe (2026-12-17): torchvision 0.29.1+cu132.
    torchvision_version = "0.29.1"
    cuda_version = "+cu132"
    rocm_version = "+rocm6.4"
    xpu_version = "+xpu"
    mps_version = ""


