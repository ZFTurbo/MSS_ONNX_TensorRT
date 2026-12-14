"""
SCNet without STFT / iSTFT, for ONNX / TensorRT export.

Input:  STFT representation from models.preprocess.SCNet_processor.stft, shape (B, 2 * audio_channels, F, T)
Output: decoder output, shape (B, 2 * audio_channels * len(sources), F, T) -> SCNet_processor.istft

Weights are the same as models.scnet.SCNet (state dict is compatible).
torch.fft.rfft / irfft inside the separation network (FeatureConversion) are replaced with an exact
real DFT done with matmuls: ONNX has no rfft/irfft for this case and TensorRT has no FFT layer.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from models.scnet.scnet import SCNet


class DFTFeatureConversion(nn.Module):
    """Same as models.scnet.separation.FeatureConversion (rfft / irfft along dim 3, norm='ortho'), via matmuls."""

    def __init__(self, channels, inverse):
        super().__init__()
        self.inverse = inverse
        self.channels = channels
        self._mats = {}

    def _get_mats(self, n, device):
        key = (n, str(device))
        if key not in self._mats:
            k = n // 2 + 1
            t = np.arange(n, dtype=np.float64)
            f = np.arange(k, dtype=np.float64)
            ang = 2 * math.pi * t[:, None] * f[None, :] / n  # (n, k)
            scale = 1.0 / math.sqrt(n)
            if not self.inverse:
                # (.., n) @ (n, k)
                re = np.cos(ang) * scale
                im = -np.sin(ang) * scale
            else:
                # irfft of a one-sided spectrum: bins 1..k-2 are counted twice, DC and Nyquist once.
                # The imaginary part of DC / Nyquist is ignored (sin = 0 there), as in torch.fft.irfft.
                w = np.full((k,), 2.0)
                w[0] = 1.0
                if n % 2 == 0:
                    w[-1] = 1.0
                re = w[:, None] * np.cos(ang.T) * scale  # (k, n)
                im = -w[:, None] * np.sin(ang.T) * scale
            self._mats[key] = (torch.tensor(re, dtype=torch.float32, device=device),
                               torch.tensor(im, dtype=torch.float32, device=device))
        return self._mats[key]

    def forward(self, x):
        # B, C, F, T = x.shape
        # computed in fp32; the result is returned in the input dtype (matters only for fp16 networks)
        dtype_in = x.dtype
        x = x.float()
        if not self.inverse:
            re, im = self._get_mats(int(x.shape[3]), x.device)
            y = torch.cat([torch.matmul(x, re), torch.matmul(x, im)], dim=1)
        else:
            c = self.channels // 2
            k = int(x.shape[3])  # static: T is fixed by audio.chunk_size
            re, im = self._get_mats(2 * (k - 1), x.device)  # same default output length as torch.fft.irfft
            y = torch.matmul(x[:, :c], re) + torch.matmul(x[:, c:], im)
        return y.to(dtype_in)


class SCNet_no_stft(SCNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.separation_net.feature_conversion = nn.ModuleList([
            DFTFeatureConversion(fc.channels, fc.inverse) for fc in self.separation_net.feature_conversion
        ])

    def forward(self, x):
        save_skip, save_lengths, save_original_lengths = [], [], []
        # encoder
        for sd_layer in self.encoder:
            x, skip, lengths, original_lengths = sd_layer(x)
            save_skip.append(skip)
            save_lengths.append(lengths)
            save_original_lengths.append(original_lengths)

        # separation
        x = self.separation_net(x)

        # decoder
        for fusion_layer, su_layer in self.decoder:
            x = fusion_layer(x, save_skip.pop())
            x = su_layer(x, save_lengths.pop(), save_original_lengths.pop())
        return x
