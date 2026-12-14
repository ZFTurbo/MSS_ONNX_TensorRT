"""
SC-Former without STFT / iSTFT, for ONNX / TensorRT export.

Input:  network input from models.preprocess.SCFormer_processor.stft, shape (B, 2 * audio_channels, F, T)
Output: complex masks for all sources (real / imag in the channel dim), shape (B, S, 2 * audio_channels, F, T)
        -> SCFormer_processor.istft applies them to the mixture spectrogram and does the iSTFT.

Weights are the same as models.sc_former.SCFormer (state dict is compatible).
torch.fft.rfft / irfft inside the separation network are replaced with an exact real DFT done with matmuls
(same as in scnet_no_stft.py): TensorRT has no FFT layer.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from models.sc_former.sc_former import SCFormer, Attention, _pair_swap
from models_without_stft.scnet_no_stft import DFTFeatureConversion


class ConstRotaryAttention(Attention):
    """
    Attention of SC-Former with rotary cos / sin tables given as constants.
    The original builds them in the graph (cache, in-place sign assignment, autocast context), which makes
    the TorchScript ONNX exporter crash. Angles are computed in fp32 as in the original.
    """
    def _rotary_tables(self, seq_len, device, dtype):
        key = (seq_len, str(device), dtype)
        if not hasattr(self, '_tables'):
            self._tables = {}
        if key not in self._tables:
            rotary = self.rotary_embed
            freqs = rotary.freqs.detach().float().cpu().numpy()
            positions = np.arange(seq_len, dtype=np.float32) / np.float32(rotary.interpolate_factor)
            angles = np.repeat(positions[:, None] * freqs[None, :], 2, axis=-1)
            sign = np.ones(angles.shape[-1], dtype=np.float32)
            sign[0::2] = -1
            c = torch.tensor(np.cos(angles), dtype=dtype, device=device)
            s = torch.tensor(np.sin(angles) * sign, dtype=dtype, device=device)
            self._tables[key] = (c, s)
        return self._tables[key]

    def forward(self, x):
        x = self.norm(x)

        q, k, v = rearrange(self.to_qkv(x), 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            c, s = self._rotary_tables(int(q.shape[-2]), q.device, q.dtype)
            q = q * c + _pair_swap(q) * s
            k = k * c + _pair_swap(k) * s

        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        gates = self.to_gates(x)
        out = out * rearrange(gates, 'b n h -> b h n 1').sigmoid()

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class SCFormer_no_stft(SCFormer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.separation_net.feature_conversion = nn.ModuleList([
            DFTFeatureConversion(fc.channels, fc.inverse) for fc in self.separation_net.feature_conversion
        ])
        for module in self.modules():
            if type(module) is Attention:
                module.__class__ = ConstRotaryAttention

    def forward(self, x):
        x = self.first_conv(x)

        save_skip, save_lengths, save_original_lengths = [], [], []
        # encoder
        for sd_layer in self.encoder:
            x, skip, lengths, original_lengths = sd_layer(x)
            save_skip.append(skip)
            save_lengths.append(lengths)
            save_original_lengths.append(original_lengths)

        # separation
        x = self.separation_net(x)

        # decoders: one per source, each predicts a complex mask
        masks = []
        for source in self.sources:
            y = x
            for level, (fusion_layer, su_layer) in enumerate(self.decoders[source]):
                depth = len(save_skip) - 1 - level
                y = fusion_layer(y, save_skip[depth])
                y = su_layer(y, save_lengths[depth], save_original_lengths[depth])
            masks.append(F.glu(y, dim=1))
        return torch.stack(masks, dim=1).float()
