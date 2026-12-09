import sys
import torch
from torch.utils.cpp_extension import _get_cuda_arch_flags

print("torch", torch.__version__, "cuda", torch.version.cuda, "py", sys.version_info[:2])
print("arch_flags", _get_cuda_arch_flags())
