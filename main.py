from __future__ import annotations

import math
import time

import numpy as np
import torch

from baseline import ClassicalLocalizer
from config import PhysicsConfig
from models import JeffressCoincidence
from signals import Environment, SignalGenerator


def _require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is not available. This framework targets Apple Silicon.")
    return torch.device("mps")


def run_demo() -> None:
    """Run a single end-to-end comparison between classical and SNN pipelines."""
    device = _require_mps()

    physics = PhysicsConfig(wave_type="sound")
    sensors = [(-0.05, 0.0), (0.05, 0.0)]
    target = (1.0, 0.2)
    env = Environment(sensors=sensors, objects=[target])

    signal_gen = SignalGenerator(physics, env)
    tx = signal_gen.generate_fmcw_chirp(
        duration_s=0.01,
        f_start_hz=physics.base_frequency_hz * 0.8,
        f_end_hz=physics.base_frequency_hz * 1.2,
    )
    rx_signals = signal_gen.simulate_received(tx)
    rx_a, rx_b = rx_signals[0], rx_signals[1]

    classical = ClassicalLocalizer(physics)
    start = time.perf_counter()
    distance_m, delta_t_s, xcorr = classical.estimate_distance(tx, rx_a)
    theta_rad, tdoa_s, xcorr_tdoa = classical.estimate_azimuth(
        rx_a, rx_b, sensor_spacing_m=0.1
    )
    classical_latency = time.perf_counter() - start

    snn = JeffressCoincidence(num_delays=64).to(device)
    start = time.perf_counter()
    spikes_a = snn.encode_signal(rx_a, mode=physics.wave_type)
    spikes_b = snn.encode_signal(rx_b, mode=physics.wave_type)
    spk_out, mem_out = snn(spikes_a, spikes_b)
    spike_counts = spk_out.sum(dim=0)
    best_delay = int(torch.argmax(spike_counts).item())
    snn_delta_t = best_delay / physics.sample_rate_hz
    snn_theta = math.asin(
        max(min((physics.c * snn_delta_t) / 0.1, 1.0), -1.0)
    )
    snn_latency = time.perf_counter() - start

    sensor_mid = np.mean(np.array(sensors), axis=0)
    target_vec = np.array(target) - sensor_mid
    true_range = float(np.linalg.norm(target_vec))
    true_theta = math.asin(target_vec[0] / max(true_range, 1e-9))
    true_distance = float(np.linalg.norm(np.array(target) - np.array(sensors[0])))

    distance_err = abs(distance_m - true_distance)
    theta_err = abs(theta_rad - true_theta)
    snn_theta_err = abs(snn_theta - true_theta)

    print("Classical Baseline")
    print(f"  distance: {distance_m:.3f} m (error {distance_err:.3f} m)")
    print(f"  azimuth:  {math.degrees(theta_rad):.2f} deg (error {math.degrees(theta_err):.2f} deg)")
    print(f"  latency:  {classical_latency * 1e3:.2f} ms")
    print()
    print("SNN Jeffress")
    print(f"  azimuth:  {math.degrees(snn_theta):.2f} deg (error {math.degrees(snn_theta_err):.2f} deg)")
    print(f"  latency:  {snn_latency * 1e3:.2f} ms")


if __name__ == "__main__":
    run_demo()
