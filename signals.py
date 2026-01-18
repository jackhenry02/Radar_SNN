from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import PhysicsConfig

Position = Union[Tuple[float, float], float, np.ndarray]


def _require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is not available. This framework targets Apple Silicon.")
    return torch.device("mps")


class Environment:
    """Manages sensor and object positions in 1D or 2D."""

    def __init__(self, sensors: Sequence[Position], objects: Sequence[Position] | None = None) -> None:
        self.sensors: List[np.ndarray] = [self._normalize_position(pos) for pos in sensors]
        self.objects: List[np.ndarray] = []
        if objects:
            for obj in objects:
                self.objects.append(self._normalize_position(obj))

    def add_sensor(self, position: Position) -> None:
        """Add a new sensor position."""
        self.sensors.append(self._normalize_position(position))

    def add_object(self, position: Position) -> None:
        """Add a new object position."""
        self.objects.append(self._normalize_position(position))

    def plot_scene(self, show: bool = True) -> Tuple[plt.Figure, plt.Axes]:
        """Plot sensors and objects in a 2D plane."""
        fig, ax = plt.subplots()
        sensors = np.array(self.sensors)
        objects = np.array(self.objects) if self.objects else np.zeros((0, 2))

        if sensors.size:
            ax.scatter(sensors[:, 0], sensors[:, 1], marker="^", s=80, label="sensors")
        if objects.size:
            ax.scatter(objects[:, 0], objects[:, 1], marker="o", s=80, label="objects")

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", "box")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

        if show:
            plt.show()
        return fig, ax

    def dimension(self) -> int:
        """Return 1 if all y-coordinates are zero, otherwise 2."""
        if not self.sensors and not self.objects:
            return 2
        all_positions = self.sensors + self.objects
        return 1 if all(abs(pos[1]) < 1e-9 for pos in all_positions) else 2

    @staticmethod
    def _normalize_position(position: Position) -> np.ndarray:
        if isinstance(position, np.ndarray):
            arr = position.astype(float).reshape(-1)
        elif isinstance(position, (int, float)):
            arr = np.array([float(position), 0.0], dtype=float)
        else:
            arr = np.array(position, dtype=float).reshape(-1)
        if arr.size == 1:
            return np.array([arr[0], 0.0], dtype=float)
        if arr.size != 2:
            raise ValueError("Position must be a float or a 2D coordinate.")
        return arr


class SignalGenerator:
    """Generates transmit signals and simulates ToF-delayed returns."""

    def __init__(self, physics: PhysicsConfig, environment: Environment) -> None:
        self.physics = physics
        self.environment = environment
        self.device = _require_mps()

    def time_vector(self, duration_s: float) -> torch.Tensor:
        """Create a time vector aligned to the physics sampling rate."""
        num_samples = max(1, int(round(duration_s * self.physics.sample_rate_hz)))
        t = torch.arange(num_samples, device=self.device, dtype=torch.float32)
        return t / self.physics.sample_rate_hz

    def generate_fmcw_chirp(
        self, duration_s: float, f_start_hz: float, f_end_hz: float
    ) -> torch.Tensor:
        """Generate a linear FMCW chirp."""
        t = self.time_vector(duration_s)
        k = (f_end_hz - f_start_hz) / max(duration_s, 1e-12)
        phase = 2.0 * np.pi * (f_start_hz * t + 0.5 * k * t**2)
        return torch.sin(phase)

    def generate_pulse(self, duration_s: float, carrier_hz: float, pulse_width_s: float) -> torch.Tensor:
        """Generate a gated pulse suitable for pulse-echo experiments."""
        t = self.time_vector(duration_s)
        carrier = torch.sin(2.0 * np.pi * carrier_hz * t)
        gate = (t <= pulse_width_s).to(dtype=torch.float32)
        return carrier * gate

    def apply_tof_delay(self, signal: torch.Tensor, tof_s: float) -> torch.Tensor:
        """Delay a signal by an integer number of ToF samples."""
        delay_samples = int(round(tof_s * self.physics.sample_rate_hz))
        if delay_samples <= 0:
            return signal.clone()
        if delay_samples >= signal.numel():
            return torch.zeros_like(signal)
        padding = torch.zeros(delay_samples, device=self.device, dtype=signal.dtype)
        return torch.cat([padding, signal[:-delay_samples]])

    def simulate_received(
        self, tx: torch.Tensor, objects: Iterable[Position] | None = None
    ) -> List[torch.Tensor]:
        """Simulate received signals for each sensor using ToF delays."""
        targets = [Environment._normalize_position(obj) for obj in objects] if objects else self.environment.objects
        rx_signals: List[torch.Tensor] = []
        for sensor in self.environment.sensors:
            rx = torch.zeros_like(tx)
            for obj in targets:
                distance = float(np.linalg.norm(obj - sensor))
                tof_s = 2.0 * distance / self.physics.c
                delayed = self.apply_tof_delay(tx, tof_s)
                attenuation = 1.0 / max(distance**2, 1e-6)
                rx = rx + attenuation * delayed
            rx_signals.append(rx)
        return rx_signals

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
