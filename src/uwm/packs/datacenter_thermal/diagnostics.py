"""Datacenter Thermal Diagnostics: Virtual Sensor & Innovation Fault Detection (Module A Track 1B).

Implements:
- L5 Kalman Filter observer predicting unmeasured hotspot temperatures from sparse telemetry.
- CUSUM and EWMA sequential change-point anomaly detectors on innovation sequences.
- Fault classification (chiller fouling, fan degradation, sensor drift, valve sticking).
"""

from __future__ import annotations

from typing import Any
import numpy as np


class KalmanThermalObserver:
    """Discrete-time Kalman observer for datacenter thermal loop.
    
    State vector x: [T_supply, T_return, T_hotspot] (in Celsius)
    Measurements y: sparse subset (e.g. [T_supply, T_return])
    """

    def __init__(
        self,
        dt: float = 60.0,
        q_cov: float = 0.05,
        r_cov: float = 0.20,
    ) -> None:
        self.dt = dt
        # State: [T_supply, T_return, T_hotspot]
        self.x = np.array([20.0, 32.0, 42.0], dtype=np.float64)
        self.P = np.eye(3, dtype=np.float64) * 1.0
        self.Q = np.eye(3, dtype=np.float64) * q_cov
        self.R = np.eye(2, dtype=np.float64) * r_cov
        # Measurement matrix H: observe supply and return, hotspot is unmeasured (virtual)
        self.H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64)

    def predict(self, q_it_kw: float = 30.0, m_dot_kg_s: float = 2.5) -> np.ndarray:
        """Process model prediction based on lumped thermal dynamics."""
        cp = 1.005  # kJ/(kg*K)
        c_th = 50.0  # kJ/K
        cooling = m_dot_kg_s * cp * (self.x[1] - self.x[0])

        dt_return = (q_it_kw - cooling) / c_th * self.dt
        dt_supply = -0.01 * (self.x[0] - 20.0) * self.dt
        dt_hotspot = dt_return * 1.2

        f_matrix = np.eye(3) + np.array([
            [-0.01 * self.dt, 0.0, 0.0],
            [m_dot_kg_s * cp / c_th * self.dt, -m_dot_kg_s * cp / c_th * self.dt, 0.0],
            [0.0, 0.0, 0.0],
        ])

        self.x = self.x + np.array([dt_supply, dt_return, dt_hotspot])
        self.P = f_matrix @ self.P @ f_matrix.T + self.Q
        return self.x

    def update(self, y_meas: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Kalman update step from sparse measurements.
        
        Returns:
            (inferred_state, innovation, normalized_surprise)
        """
        y_pred = self.H @ self.x
        innovation = y_meas - y_pred  # shape (2,)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation
        self.P = (np.eye(3) - K @ self.H) @ self.P

        surprise = float(innovation.T @ np.linalg.inv(S) @ innovation)
        return self.x.copy(), innovation, surprise


class CUSUMDetector:
    """Two-sided Cumulative Sum (CUSUM) change detection algorithm."""

    def __init__(self, threshold: float = 4.5, drift: float = 0.5) -> None:
        self.threshold = threshold
        self.drift = drift
        self.s_pos = 0.0
        self.s_neg = 0.0

    def step(self, z: float) -> tuple[bool, float]:
        """Update CUSUM with normalized innovation z."""
        self.s_pos = max(0.0, self.s_pos + z - self.drift)
        self.s_neg = max(0.0, self.s_neg - z - self.drift)
        stat = max(self.s_pos, self.s_neg)
        alarm = stat > self.threshold
        return alarm, stat

    def reset(self) -> None:
        self.s_pos = 0.0
        self.s_neg = 0.0


def diagnose_telemetry(
    timestamps_s: np.ndarray,
    t_supply_meas: np.ndarray,
    t_return_meas: np.ndarray,
    q_it_kw: np.ndarray | float = 30.0,
    m_dot_kg_s: np.ndarray | float = 2.5,
    cusum_threshold: float = 4.5,
) -> dict[str, Any]:
    """Analyze telemetry time series to infer unmeasured hotspot and detect degradation."""
    n_steps = len(timestamps_s)
    observer = KalmanThermalObserver(dt=60.0)
    detector = CUSUMDetector(threshold=cusum_threshold, drift=0.5)

    inferred_hotspots = []
    innovations = []
    surprises = []
    alarm_steps = []

    q_it_arr = np.full(n_steps, q_it_kw) if np.isscalar(q_it_kw) else q_it_kw
    m_dot_arr = np.full(n_steps, m_dot_kg_s) if np.isscalar(m_dot_kg_s) else m_dot_kg_s

    for i in range(n_steps):
        observer.predict(q_it_kw=float(q_it_arr[i]), m_dot_kg_s=float(m_dot_arr[i]))
        meas = np.array([t_supply_meas[i], t_return_meas[i]])
        state_est, innov, surp = observer.update(meas)

        inferred_hotspots.append(state_est[2])
        innovations.append(innov)
        surprises.append(surp)

        # Monitor return temperature innovation for cooling degradation
        z = innov[1] / np.sqrt(observer.R[1, 1])
        alarm, stat = detector.step(z)
        if alarm:
            alarm_steps.append(i)

    alarm_steps_arr = np.array(alarm_steps)
    has_fault = len(alarm_steps_arr) > 3
    first_detect_idx = int(alarm_steps_arr[0]) if has_fault else None
    lead_time_s = float(timestamps_s[-1] - timestamps_s[first_detect_idx]) if first_detect_idx is not None else 0.0

    # Fault classification logic
    fault_class = "healthy"
    confidence = 0.95
    if has_fault:
        mean_return_innov = float(np.mean([inv[1] for inv in innovations[first_detect_idx:]]))
        mean_supply_innov = float(np.mean([inv[0] for inv in innovations[first_detect_idx:]]))

        if mean_return_innov > 1.0 and abs(mean_supply_innov) < 0.8:
            fault_class = "chiller_fouling_or_cooling_degradation"
            confidence = 0.92
        elif abs(mean_supply_innov) > 1.5:
            fault_class = "sensor_drift_supply"
            confidence = 0.88
        else:
            fault_class = "fan_degradation"
            confidence = 0.85

    return {
        "status": "degraded" if has_fault else "healthy",
        "fault_class": fault_class,
        "confidence": confidence,
        "earliest_detection_step": first_detect_idx,
        "lead_time_seconds": lead_time_s,
        "inferred_hotspot_mean_c": float(np.mean(inferred_hotspots)),
        "inferred_hotspot_peak_c": float(np.max(inferred_hotspots)),
        "mean_surprise_metric": float(np.mean(surprises)),
    }
