"""Run the app with PyTorch's allocator replaced by the compressible one, and print what the render says.

Why: `int8-hop-activation-entropy.txt` measured inline compression at 1.453x on a DRAM-bound read and 1.042x on the hop's
own pattern - the memory system does the work, no kernel change. This wrapper installs that allocator before the app makes
any CUDA allocation and then runs the backend exactly as the CLI would, so the A/B is one env switch:

    RVE_COMPRESSIBLE_ALLOC=<path to compressible_alloc.so> <python> harness/scripts/run_with_compressible_alloc.py -- <app args>

Without the variable it just runs the app, which is what the control arm needs.
"""
import os
import runpy
import sys

SO = os.environ.get("RVE_COMPRESSIBLE_ALLOC", "")
if SO:
    import ctypes

    import torch

    ctypes.CDLL(SO).compressible_allocator_probe()
    alloc = torch.cuda.memory.CUDAPluggableAllocator(SO, "my_malloc", "my_free")
    torch.cuda.memory.change_current_allocator(alloc)
    print(f"[compressible-alloc] installed from {SO}", flush=True)

argv = sys.argv[1:]
if argv and argv[0] == "--":
    argv = argv[1:]
backend = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
app = os.path.join(backend, "rve-backend.py")
os.chdir(backend)                      # the app imports `src.*`, so it must run from backend/
sys.path.insert(0, backend)
sys.argv = [app] + argv
runpy.run_path(app, run_name="__main__")
