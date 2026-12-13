"""Slow Fluorescence Sensor Convolution Filter (GCaMP / GRAB_DA2m).

Reproduces the slow-kinetics fluorometry convolution described in
Amo et al. (2022), Figure 6 & Methods ("Estimation of TD errors using simulations"):
convolving raw TD error signals with a slow calcium/dopamine sensor kernel
accumulates and amplifies small backward-shifting bumps across delay time windows.
"""

import numpy as np


def make_gcamp_kernel(
    dt: float = 0.1,
    tau_rise: float = 0.12,
    tau_decay: float = 0.65,
    duration: float = 2.5,
) -> np.ndarray:
    """Create a normalized bi-exponential fluorescence response kernel.

    Args:
        dt: Time step in seconds.
        tau_rise: Rise time constant (s).
        tau_decay: Decay time constant (s).
        duration: Total kernel duration (s).

    Returns:
        Normalized 1D numpy kernel array.
    """
    t = np.arange(0.0, duration, dt)
    kernel = (1.0 - np.exp(-t / max(tau_rise, 1e-4))) * np.exp(-t / max(tau_decay, 1e-4))
    kernel = np.maximum(kernel, 0.0)
    if kernel.sum() > 0:
        kernel = kernel / kernel.sum()
    return kernel.astype(np.float32)


def convolve_td_signals(td_signals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve TD error signals along the time axis with a causal GCaMP kernel.

    Args:
        td_signals: Array of shape (..., T) where T is time steps per trial.
        kernel: 1D causal filter kernel.

    Returns:
        Convolved array of the same shape as `td_signals`.
    """
    orig_shape = td_signals.shape
    flat = td_signals.reshape(-1, orig_shape[-1])
    T = orig_shape[-1]
    out = np.zeros_like(flat, dtype=np.float32)
    for i in range(flat.shape[0]):
        conv = np.convolve(flat[i], kernel, mode="full")[:T]
        out[i] = conv
    return out.reshape(orig_shape)
