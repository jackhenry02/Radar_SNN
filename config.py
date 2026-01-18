from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class PhysicsConfig:
    """Physics configuration that toggles between sound and light propagation."""

    wave_type: Literal["sound", "light"] = "sound"
    sound_frequency_hz: float = 40_000.0
    light_frequency_hz: float = 10_000_000.0
    samples_per_cycle: int = 20
    c: float = field(init=False)
    wavelength_m: float = field(init=False)
    sample_rate_hz: float = field(init=False)
    base_frequency_hz: float = field(init=False)

    def __post_init__(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Update derived quantities based on the current wave type."""
        if self.wave_type == "sound":
            self.c = 343.0
            self.base_frequency_hz = self.sound_frequency_hz
        elif self.wave_type == "light":
            self.c = 299_792_458.0
            self.base_frequency_hz = self.light_frequency_hz
        else:
            raise ValueError("wave_type must be 'sound' or 'light'.")

        self.wavelength_m = self.c / self.base_frequency_hz
        self.sample_rate_hz = self.base_frequency_hz * self.samples_per_cycle

    def set_wave_type(self, wave_type: Literal["sound", "light"]) -> None:
        """Set the wave type and refresh derived parameters."""
        self.wave_type = wave_type
        self.refresh()

    @property
    def dt_s(self) -> float:
        """Sampling period in seconds."""
        return 1.0 / self.sample_rate_hz
