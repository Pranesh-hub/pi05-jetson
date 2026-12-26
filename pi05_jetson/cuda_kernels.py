"""Python side of kernels/pi05.cu. Every call is queued on the given torch stream; all tensors are contiguous and on the GPU."""
import ctypes
import os
import sys
from pathlib import Path

import torch

LIB = Path(os.environ.get("PI05_LIB", Path(__file__).parent / "kernels" / ("pi05.dll" if sys.platform == "win32" else "libpi05.so")))
if not LIB.is_file():
    raise SystemExit(f"{LIB} is missing: build the kernels first (see README.md)")
_l = ctypes.CDLL(str(LIB))
_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
for _name, _types in {"pi05_pack_cache": [_P] * 3 + [_I, _P], "pi05_expert_layer3": [ctypes.POINTER(_P), _P, _P] + [_I] * 3 + [_P], "pi05_expert_pair": [ctypes.POINTER(_P), _P, _P] + [_I] * 5 + [_P],
                      "pi05_vision_layer": [ctypes.POINTER(_P), _I, _I, _F, _I, _P], "pi05_backbone_layer": [ctypes.POINTER(_P), _I, _P],
                      "pi05_expert_attention": [_P] * 5 + [_I] * 2 + [_P], "pi05_vision_attention": [_P] * 2 + [_I, _P], "pi05_prefix_attention": [_P] * 7 + [_I, _P]}.items():      # the last three: only for test_kernels.py
    getattr(_l, _name).argtypes = _types
expert_layer3 = _l.pi05_expert_layer3                                   # one expert layer; also the first norm of the next one, whose weights are fetched ahead
expert_pair = _l.pi05_expert_pair                                       # one expert layer for two denoising steps at once
vision_layer, backbone_layer = _l.pi05_vision_layer, _l.pi05_backbone_layer


def pointers(*t):
    """An argument list for the layer functions, made once"""
    return (_P * len(t))(*[x.data_ptr() for x in t])


def pack(w, m):
    """int8 weights (inputs, outputs) and the largest value of each output -> tiles in the order the kernels read them, scales"""
    K, N = w.shape
    w = w.reshape(K // 32, 2, 16, N // 64, 8, 8).permute(3, 0, 4, 1, 5, 2).contiguous()
    w = w.view(-1).view(torch.int32).view(-1, 4, 32).transpose(1, 2).contiguous().view(torch.int8)      # the four words one thread needs stand side by side
    return w, (m.float() / 127).contiguous()


def room(S, K, device="cuda"):
    """Space for S 8-bit tokens and their scales"""
    return torch.empty((S + 63) // 64 * 64 * K, dtype=torch.uint8, device=device), torch.empty(S, device=device)
