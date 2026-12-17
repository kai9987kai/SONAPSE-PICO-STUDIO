"""NumPy reference inference for PICO GRU policies (float32 compute, weights dequantised at load).
Mathematically identical to SONAPSE-PICO runtime.py: PyTorch GRU gate order (r, z, n), n = tanh(W_in x + b_in +
r * (W_hn h + b_hn)), h' = (1-z) n + z h, logits = head_w h' + head_b, action = argmax (first max on ties)."""
from __future__ import annotations

import numpy as np

from . import pico


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class GRUAgent:
    def __init__(self, tensors: dict, name="gru", hdr=None):
        self.T = {k: np.asarray(v, np.float32) for k, v in tensors.items()}
        self.H = self.T["w_hh"].shape[1]
        self.name = name
        self.hdr = hdr or {}
        self.h = None
        self.logits = None

    @classmethod
    def from_file(cls, path, name=None):
        hdr, t = pico.load(path)
        return cls(t, name or str(path), hdr)

    def reset(self, batch=1):
        self.h = np.zeros((batch, self.H), np.float32)

    def step(self, obs):
        x = np.asarray(obs, np.float32)
        if x.ndim == 1:
            x = x[None]
        T, H = self.T, self.H
        gi = x @ T["w_ih"].T + T["b_ih"][0]
        gh = self.h @ T["w_hh"].T + T["b_hh"][0]
        r = _sig(gi[:, :H] + gh[:, :H])
        z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        self.h = ((1 - z) * n + z * self.h).astype(np.float32)
        self.logits = self.h @ T["head_w"].T + T["head_b"][0]
        return self.logits.argmax(-1)

    @property
    def state_bytes(self):
        return 4 * self.H

    def params(self):
        return pico.param_count(self.T)
