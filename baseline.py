from __future__ import annotations

import math
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import PhysicsConfig


def _require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is not available. This framework targets Apple Silicon.")
    return torch.device("mps")


class ClassicalLocalizer:
    """Classical baseline localization using cross-correlation and TDOA."""

    def __init__(self, physics: PhysicsConfig) -> None:
        self.physics = physics
        self.device = _require_mps()

    def cross_correlate(self, tx: torch.Tensor, rx: torch.Tensor) -> torch.Tensor:
        """Compute cross-correlation using convolution."""
        tx = tx.to(self.device).flatten()
        rx = rx.to(self.device).flatten()

        tx_flipped = torch.flip(tx, dims=[0]).view(1, 1, -1)
        rx_batched = rx.view(1, 1, -1)
        xcorr = F.conv1d(rx_batched, tx_flipped, padding=tx.numel() - 1)
        return xcorr.view(-1)

    def estimate_distance(
        self, tx: torch.Tensor, rx: torch.Tensor
    ) -> Tuple[float, float, torch.Tensor]:
        """Estimate 1D range using ToF from cross-correlation peak."""
        xcorr = self.cross_correlate(tx, rx)
        peak_idx = int(torch.argmax(xcorr).item())
        lag = peak_idx - (tx.numel() - 1)
        delta_t = lag / self.physics.sample_rate_hz
        distance = abs(self.physics.c * delta_t / 2.0)
        return distance, delta_t, xcorr

    def estimate_azimuth(
        self, rx_a: torch.Tensor, rx_b: torch.Tensor, sensor_spacing_m: float
    ) -> Tuple[float, float, torch.Tensor]:
        """Estimate azimuth using time-difference-of-arrival."""
        xcorr = self.cross_correlate(rx_a, rx_b)
        peak_idx = int(torch.argmax(xcorr).item())
        lag = peak_idx - (rx_a.numel() - 1)
        delta_t = lag / self.physics.sample_rate_hz
        argument = (self.physics.c * delta_t) / sensor_spacing_m
        argument = max(min(argument, 1.0), -1.0)
        theta = math.asin(argument)
        return theta, delta_t, xcorr

    def plot_signals(
        self,
        tx: torch.Tensor,
        rx: torch.Tensor,
        xcorr: torch.Tensor,
        show: bool = True,
        title: str | None = None,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot transmit, receive, and cross-correlation peak."""
        tx_cpu = tx.detach().cpu().numpy()
        rx_cpu = rx.detach().cpu().numpy()
        xcorr_cpu = xcorr.detach().cpu().numpy()

        t_tx = np.arange(tx_cpu.size) / self.physics.sample_rate_hz
        t_rx = np.arange(rx_cpu.size) / self.physics.sample_rate_hz
        t_corr = np.arange(xcorr_cpu.size) / self.physics.sample_rate_hz

        fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=False)
        axes[0].plot(t_tx, tx_cpu, label="tx")
        axes[0].set_title("Transmit")
        axes[1].plot(t_rx, rx_cpu, label="rx", color="tab:orange")
        axes[1].set_title("Receive")
        axes[2].plot(t_corr, xcorr_cpu, label="xcorr", color="tab:green")
        peak_idx = int(np.argmax(xcorr_cpu))
        axes[2].axvline(t_corr[peak_idx], color="red", linestyle="--", label="peak")
        axes[2].set_title("Cross-Correlation")
        axes[2].legend()

        if title:
            fig.suptitle(title)
        fig.tight_layout()
        if show:
            plt.show()
        return fig, axes
