"""Beverage Thermal: Counter-Current Heat Exchanger LMTD & Kern-Seaton Fouling Estimator.

Implements Spec Section 5.2 (Module B2):
- LMTD calculation with robust equal-temperature-difference limit handling.
- Asymptotic Kern-Seaton fouling kinetics: R_f(t) = R_f_inf * (1 - exp(-t / tau)).
- Overall heat transfer coefficient U(t) = 1 / (1/U_0 + R_f(t)).
- Energy balance verification and optimal cleaning interval scheduler.
"""

from __future__ import annotations

import numpy as np


def compute_lmtd(
    t_hot_in: float,
    t_hot_out: float,
    t_cold_in: float,
    t_cold_out: float,
) -> float:
    """Calculate Logarithmic Mean Temperature Difference for counter-current heat exchanger.
    
    dT1 = T_hot_in - T_cold_out
    dT2 = T_hot_out - T_cold_in
    LMTD = (dT1 - dT2) / ln(dT1 / dT2)
    Handles equal temperature differences via Taylor expansion limit.
    """
    dt1 = t_hot_in - t_cold_out
    dt2 = t_hot_out - t_cold_in

    # Guard against invalid negative temperature differences
    if dt1 <= 0.0 or dt2 <= 0.0:
        return max(1e-4, 0.5 * (abs(dt1) + abs(dt2)))

    diff = dt1 - dt2
    if abs(diff) < 1e-5:
        # Taylor limit as dT1 -> dT2
        return dt1 - 0.5 * diff

    ratio = dt1 / dt2
    return diff / np.log(ratio)


class FoulingKineticsEstimator:
    """Estimates heat exchanger degradation and advises optimal CIP cleaning schedules."""

    def __init__(
        self,
        u_clean: float = 2400.0,  # Clean heat transfer coefficient W/(m^2*K)
        area: float = 12.5,        # Heat exchange surface area m^2
        rf_inf: float = 0.0012,    # Asymptotic fouling resistance (m^2*K)/W
        tau_hours: float = 48.0,   # Characteristic fouling time constant
    ) -> None:
        self.u_clean = u_clean
        self.area = area
        self.rf_inf = rf_inf
        self.tau_hours = tau_hours

    def predict_fouling_resistance(self, t_hours: float) -> float:
        """Asymptotic Kern-Seaton fouling kinetics: R_f(t) = R_f_inf * (1 - exp(-t / tau))."""
        return float(self.rf_inf * (1.0 - np.exp(-t_hours / max(self.tau_hours, 1e-3))))

    def predict_u(self, t_hours: float) -> float:
        """Degraded heat transfer coefficient U(t) = 1 / (1/U_0 + R_f(t))."""
        rf = self.predict_fouling_resistance(t_hours)
        return float(1.0 / (1.0 / self.u_clean + rf))

    def evaluate_duty(
        self,
        t_hot_in: float,
        t_cold_in: float,
        m_dot_hot: float,
        m_dot_cold: float,
        t_operating_hours: float,
        cp_hot: float = 4184.0,
        cp_cold: float = 3900.0,
    ) -> dict[str, float]:
        """Solve thermal balance for outlet temperatures given current fouling state."""
        u = self.predict_u(t_operating_hours)
        c_hot = m_dot_hot * cp_hot
        c_cold = m_dot_cold * cp_cold
        c_min = min(c_hot, c_cold)
        c_max = max(c_hot, c_cold)
        cr = c_min / max(c_max, 1e-4)

        ntu = (u * self.area) / max(c_min, 1e-4)

        # Counter-flow effectiveness formula
        if abs(cr - 1.0) < 1e-4:
            epsilon = ntu / (1.0 + ntu)
        else:
            exp_term = np.exp(-ntu * (1.0 - cr))
            epsilon = (1.0 - exp_term) / (1.0 - cr * exp_term)

        q_max = c_min * (t_hot_in - t_cold_in)
        q_actual = epsilon * q_max

        t_hot_out = t_hot_in - q_actual / c_hot
        t_cold_out = t_cold_in + q_actual / c_cold
        lmtd = compute_lmtd(t_hot_in, t_hot_out, t_cold_in, t_cold_out)

        return {
            "u_current": u,
            "rf_current": self.predict_fouling_resistance(t_operating_hours),
            "heat_duty_w": q_actual,
            "t_hot_out_c": t_hot_out,
            "t_cold_out_c": t_cold_out,
            "lmtd_c": lmtd,
        }

    def recommend_cleaning_schedule(
        self,
        downtime_cost_usd: float = 500.0,
        energy_loss_cost_usd_per_kwh: float = 0.14,
        duty_clean_kw: float = 150.0,
        horizon_hours: float = 168.0,  # 1 week horizon
    ) -> dict[str, Any]:
        """Optimize cleaning schedule balancing production downtime and degraded thermal efficiency."""
        best_time = horizon_hours
        min_total_cost = float("inf")

        for t_candidate in np.linspace(12.0, horizon_hours, 100):
            # Accumulated energy loss cost up to t_candidate
            t_eval = np.linspace(0.0, t_candidate, 50)
            u_ratios = [self.predict_u(t) / self.u_clean for t in t_eval]
            duty_losses = [(1.0 - ur) * duty_clean_kw for ur in u_ratios]
            lost_kwh = float(np.trapezoid(duty_losses, t_eval))
            energy_cost = lost_kwh * energy_loss_cost_usd_per_kwh

            # Cost per operating hour
            cost_rate = (downtime_cost_usd + energy_cost) / t_candidate
            if cost_rate < min_total_cost:
                min_total_cost = cost_rate
                best_time = t_candidate

        return {
            "optimal_cleaning_interval_hours": float(best_time),
            "estimated_fouling_resistance_at_cleaning": self.predict_fouling_resistance(best_time),
            "u_efficiency_retention": self.predict_u(best_time) / self.u_clean,
            "cost_rate_usd_per_hour": min_total_cost,
        }
