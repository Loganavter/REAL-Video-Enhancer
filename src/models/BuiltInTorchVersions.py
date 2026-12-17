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
    # UNVERIFIED pairing: no torchvision version for torch 2.15.0 is recorded in this repository; 0.30.0 follows
    # the existing offset (torch minor + 0.15: 2.6->0.21, 2.8->0.23, 2.9->0.24) and needs wheel verification.
    torchvision_version = "0.30.0"
    cuda_version = "+cu132"
    rocm_version = "+rocm6.4"
    xpu_version = "+xpu"
    mps_version = ""


