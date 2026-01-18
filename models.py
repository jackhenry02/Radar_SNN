from __future__ import annotations

from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from snntorch import spikegen, spikeplot as splt
import snntorch as snn


def _require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is not available. This framework targets Apple Silicon.")
    return torch.device("mps")


class JeffressCoincidence(nn.Module):
    """Jeffress-style coincidence detection with delay lines."""

    def __init__(self, num_delays: int, beta: float = 0.9, threshold: float = 1.0) -> None:
        super().__init__()
        self.num_delays = num_delays
        self.beta = beta
        self.threshold = threshold
        self.device = _require_mps()
        self.detectors = nn.ModuleList(
            [snn.Leaky(beta=beta, threshold=threshold) for _ in range(num_delays)]
        )

    def encode_signal(self, signal: torch.Tensor, mode: str) -> torch.Tensor:
        """Encode an analog signal into a 1D spike train."""
        signal = signal.to(self.device).flatten()
        signal = signal - torch.min(signal)
        max_val = torch.max(signal)
        if max_val > 0:
            signal = signal / max_val

        if mode == "sound":
            spikes = spikegen.latency(signal, num_steps=signal.numel(), normalize=False)
        elif mode == "light":
            spikes = spikegen.delta(signal)
        else:
            raise ValueError("mode must be 'sound' or 'light'.")

        return self._collapse_to_time(spikes, signal.numel())

    def forward(self, spikes_a: torch.Tensor, spikes_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run coincidence detection across delay lines."""
        spikes_a = self._ensure_time(spikes_a).to(self.device)
        spikes_b = self._ensure_time(spikes_b).to(self.device)
        num_steps = spikes_a.shape[0]

        spk_record = []
        mem_record = []
        for delay_idx, detector in enumerate(self.detectors):
            delayed_b = self._delay(spikes_b, delay_idx)
            combined = spikes_a + delayed_b
            mem = detector.init_leaky().to(self.device)
            spk_steps = []
            mem_steps = []
            for t in range(num_steps):
                spk, mem = detector(combined[t], mem)
                spk_steps.append(spk)
                mem_steps.append(mem)
            spk_record.append(torch.stack(spk_steps))
            mem_record.append(torch.stack(mem_steps))

        spk_out = torch.stack(spk_record, dim=1).squeeze(-1)
        mem_out = torch.stack(mem_record, dim=1).squeeze(-1)
        return spk_out, mem_out

    def plot_spiketrain(
        self, spikes: torch.Tensor, show: bool = True, title: str | None = None
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plot spike raster for a spike train."""
        spikes = self._ensure_time(spikes).detach().cpu()
        fig, ax = plt.subplots(figsize=(8, 3))
        splt.raster(spikes, ax=ax)
        ax.set_xlabel("time step")
        ax.set_ylabel("neuron")
        if title:
            ax.set_title(title)
        fig.tight_layout()
        if show:
            plt.show()
        return fig, ax

    def plot_membrane_potentials(
        self,
        mem: torch.Tensor,
        detectors: Iterable[int] | None = None,
        show: bool = True,
        title: str | None = None,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plot membrane potentials for selected detectors."""
        mem = mem.detach().cpu().numpy()
        if mem.ndim == 3:
            mem = np.squeeze(mem, axis=-1)
        if mem.ndim == 1:
            mem = mem[:, None]

        fig, ax = plt.subplots(figsize=(8, 4))
        indices = list(detectors) if detectors is not None else range(mem.shape[1])
        for idx in indices:
            ax.plot(mem[:, idx], label=f"detector {idx}")
        ax.set_xlabel("time step")
        ax.set_ylabel("membrane potential")
        if title:
            ax.set_title(title)
        if indices:
            ax.legend()
        fig.tight_layout()
        if show:
            plt.show()
        return fig, ax

    def _delay(self, spikes: torch.Tensor, delay_steps: int) -> torch.Tensor:
        if delay_steps <= 0:
            return spikes
        if delay_steps >= spikes.shape[0]:
            return torch.zeros_like(spikes)
        pad = torch.zeros(delay_steps, spikes.shape[1], device=self.device)
        return torch.cat([pad, spikes[:-delay_steps]], dim=0)

    @staticmethod
    def _ensure_time(spikes: torch.Tensor) -> torch.Tensor:
        if spikes.dim() == 1:
            return spikes.unsqueeze(1)
        return spikes

    @staticmethod
    def _collapse_to_time(spikes: torch.Tensor, num_steps: int) -> torch.Tensor:
        if spikes.dim() == 1:
            return spikes
        if spikes.shape[0] == num_steps:
            collapsed = spikes.reshape(num_steps, -1).max(dim=1).values
            return collapsed
        if spikes.shape[-1] == num_steps:
            collapsed = spikes.reshape(-1, num_steps).max(dim=0).values
            return collapsed
        spikes = spikes.reshape(num_steps, -1)
        return spikes.max(dim=1).values
