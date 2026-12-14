"""
fp16 version of a network without STFT, for fp16 ONNX export (export_to_onnx.py --fp16).

TensorRT >= 11 builds only strongly typed networks (there is no BuilderFlag.FP16 anymore): the engine precision
comes from the ONNX model, so an fp16 engine needs an fp16 ONNX. onnxruntime CUDA also runs it faster.

What stays in fp32 (as torch autocast would do it):
  - GroupNorm and LayerNorm (statistics overflow / lose precision in fp16)
  - rotary embeddings (angles), DFT matrices of SCNet / SC-Former
Inputs and outputs stay fp32, so pre / post processing and inference code do not change.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Fp32GroupNorm(nn.Module):
    """GroupNorm computed in fp32 inside an fp16 network."""

    def __init__(self, gn: nn.GroupNorm):
        super().__init__()
        self.num_groups = gn.num_groups
        self.eps = gn.eps
        self.weight = nn.Parameter(gn.weight.detach().float().clone(), requires_grad=False) if gn.affine else None
        self.bias = nn.Parameter(gn.bias.detach().float().clone(), requires_grad=False) if gn.affine else None

    def forward(self, x):
        return F.group_norm(x.float(), self.num_groups, self.weight, self.bias, self.eps).to(x.dtype)


class Fp32LayerNorm(nn.Module):
    """LayerNorm computed in fp32 inside an fp16 network."""

    def __init__(self, ln: nn.LayerNorm):
        super().__init__()
        self.shape = ln.normalized_shape
        self.eps = ln.eps
        self.weight = None if ln.weight is None else nn.Parameter(ln.weight.detach().float().clone(), requires_grad=False)
        self.bias = None if ln.bias is None else nn.Parameter(ln.bias.detach().float().clone(), requires_grad=False)

    def forward(self, x):
        return F.layer_norm(x.float(), self.shape, self.weight, self.bias, self.eps).to(x.dtype)


class HalfIO(nn.Module):
    """fp32 inputs -> fp16 network -> fp32 outputs."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, *xs):
        y = self.core(*[x.half() for x in xs])
        if isinstance(y, (tuple, list)):
            return tuple(t.float() for t in y)
        return y.float()


def _patch_rotary_embedding_torch():
    """
    rotary_embedding_torch builds positions with arange in the query dtype (fp16), and ONNX Range has no fp16.
    Use fp32 positions (exact anyway: positions < 2048 are representable in fp16 and are cast to fp32 right after).
    """
    try:
        from rotary_embedding_torch import RotaryEmbedding
    except ImportError:
        return None

    def _seq_pos_fp32(self, seq_len, device, dtype, offset=0):
        return (torch.arange(seq_len, device=device, dtype=torch.float32) + offset) / self.interpolate_factor

    RotaryEmbedding.get_seq_pos = _seq_pos_fp32
    return RotaryEmbedding


def to_half(model: nn.Module) -> nn.Module:
    """Convert a network without STFT to fp16 with fp32 I/O (see module docstring). Modifies the model in place."""
    from models_without_stft.scnet_no_stft import DFTFeatureConversion

    model = model.half()
    keep_fp32 = (DFTFeatureConversion,)
    rotary_cls = _patch_rotary_embedding_torch()
    if rotary_cls is not None:
        keep_fp32 = keep_fp32 + (rotary_cls,)
    sc_former_rotary = None
    try:
        from models.sc_former.sc_former import RotaryEmbedding as sc_former_rotary
        keep_fp32 = keep_fp32 + (sc_former_rotary,)
    except ImportError:
        pass

    for module in model.modules():
        if isinstance(module, keep_fp32):
            module.float()
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.GroupNorm):
                setattr(parent, name, Fp32GroupNorm(child))
            elif isinstance(child, nn.LayerNorm):
                setattr(parent, name, Fp32LayerNorm(child))
    return HalfIO(model)
