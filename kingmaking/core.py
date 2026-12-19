"""
Core Analytical Equations, Calibration Schedules, and Equilibrium Solvers
for Sections I-V and Appendices A-B of Zava (2026).
"""

import json
import os
import numpy as np
import pandas as pd
from scipy import optimize

from kingmaking.quadrature import exact_lambda_mM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "replication_results.json")


def save_results_manifest(payload: dict, json_path: str = RESULTS_JSON_PATH) -> None:
    """Merges structured verification & calibration outputs into replication_results.json."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    existing = {}
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def pareto_lorenz_top_share(p, alpha):
    """Appendix B: Under Pr(K > k) = (k_min/k)^alpha, top fraction p holds share p^(1 - 1/alpha)."""
    return np.asarray(p, dtype=float) ** (1.0 - 1.0 / np.asarray(alpha, dtype=float))


def pareto_alpha_from_top_share(p: float, share: float) -> float:
    """Appendix B: Inverting share = p^(1 - 1/alpha) gives alpha = 1 / [1 - ln(share)/ln(p)]."""
    return float(1.0 / (1.0 - np.log(share) / np.log(p)))


def kingmakers_exact(F, N, kappa, k_min, alpha, c=1.0, gamma=1.0):
    """Proposition 1, Equation (3): Expected number of allocators able to fund F."""
    F_arr = np.asarray(F, dtype=float)
    effective_threshold = kappa * c * gamma * k_min
    prob = np.minimum(1.0, (effective_threshold / F_arr) ** alpha)
    res = N * prob
    return float(res) if np.ndim(F) == 0 else res


def kingmakers_n(F, alpha=1.25, n_ref=100.0, F_ref=100.0, c=1.0, gamma=1.0):
    """Normalized interior kingmaker schedule: n(F) = (c*gamma)^alpha * n_ref * (F/F_ref)^(-alpha)."""
    F_arr = np.asarray(F, dtype=float)
    res = ((c * gamma) ** alpha) * n_ref * (F_arr / F_ref) ** (-alpha)
    return float(res) if np.ndim(F) == 0 else res


def effective_judgments(n, rho):
    """Lemma 1, Equation (4): n_eff(n, rho) = n / [1 + (n - 1)*rho] <= 1/rho."""
    n_arr = np.asarray(n, dtype=float)
    res = n_arr / (1.0 + (n_arr - 1.0) * rho)
    return float(res) if np.ndim(n) == 0 else res


def correlation_r_Pi(Pi, sigma_q=1.0):
    """Proposition 2, Equation (5): r(Pi) = sqrt(sigma_q^2 Pi / (1 + sigma_q^2 Pi))."""
    Pi_arr = np.asarray(Pi, dtype=float)
    sq = (sigma_q ** 2) * Pi_arr
    res = np.sqrt(sq / (1.0 + sq))
    return float(res) if np.ndim(Pi) == 0 else res


def expected_funded_quality(Pi, m=5, M=100, q_bar=0.0, sigma_q=1.0, lambda_mM=None):
    """Proposition 2, Equation (5): Expected average quality Q of the m funded teams."""
    if lambda_mM is None:
        lambda_mM = exact_lambda_mM(m, M)
    return q_bar + sigma_q * lambda_mM * correlation_r_Pi(Pi, sigma_q=sigma_q)


def elasticity_effective_judgments(n, rho, alpha=1.25):
    """Proposition 3, Equation (6): Elasticity d ln(n_eff) / d ln(F)."""
    n_arr = np.asarray(n, dtype=float)
    res = -alpha * (1.0 - rho) / (1.0 + (n_arr - 1.0) * rho)
    return float(res) if np.ndim(n) == 0 else res


def elasticity_selection_gain(n, rho, pi=1.0, sigma_q=1.0, alpha=1.25):
    """Proposition 3: Elasticity of selection gain Q - q_bar with respect to F."""
    eps = elasticity_effective_judgments(n, rho, alpha=alpha)
    Pi = pi * effective_judgments(n, rho)
    return eps / (2.0 * (1.0 + (sigma_q ** 2) * Pi))


def threshold_F_star(alpha, rho, n_ref=100.0, F_ref=100.0) -> float:
    """Proposition 3(iii), Equation (7): Threshold F* where n(F*) = 1 / rho."""
    return float(F_ref * (n_ref * rho) ** (1.0 / alpha))


def required_precision_ratio_few_vs_many(n_C, n_D, rho) -> float:
    """Corollary 1, Equation (8): Minimum ratio pi_C / pi_D for n_C to beat n_D."""
    return float((n_D / n_C) * (1.0 + (n_C - 1.0) * rho) / (1.0 + (n_D - 1.0) * rho))


def beauty_contest_weight(pi_y, pi_p, r):
    """Proposition 4, Equation (10): Equilibrium relative weight omega(r) on background y_j."""
    r_arr = np.asarray(r, dtype=float)
    res = pi_y / (pi_y + (1.0 - r_arr) * pi_p)
    return float(res) if np.ndim(r) == 0 else res


def beauty_contest_linear_coeffs(pi_y, pi_p, r, q_bar=0.0, sigma_q=1.0) -> dict:
    """Proof of Proposition 4 (Appendix A): Exact linear strategy coefficients."""
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y = pi_y / Pi_0
    beta_p = pi_p / Pi_0
    c_0 = pi_q * q_bar / Pi_0

    denom = 1.0 - r * beta_p
    v = (1.0 - r) * beta_p / denom
    w = beta_y / denom
    k_0 = c_0 / denom
    lam = w + v
    omega = w / lam
    return {"k_0": float(k_0), "w": float(w), "v": float(v), "lambda": float(lam), "omega": float(omega)}


def equilibrium_rho(pi_y, pi_p, r):
    """Proposition 4, Equation (11): Equilibrium correlation rho(r) of valuations."""
    u = 1.0 - np.asarray(r, dtype=float)
    res = np.asarray(pi_y, dtype=float) / (np.asarray(pi_y, dtype=float) + (u ** 2) * np.asarray(pi_p, dtype=float))
    return float(res) if np.ndim(res) == 0 else res


def equilibrium_individual_precision(pi_y, pi_p, r):
    """Proposition 4, Equation (11): Individual valuation precision pi(r)."""
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    res = ((py + u * pp) ** 2) / (py + (u ** 2) * pp)
    return float(res) if np.ndim(res) == 0 else res


def precision_valuation(n, pi_y, pi_p, r):
    """Proposition 4, Equation (12): Precision Pi(n) of the average valuation of n kingmakers."""
    n_arr = np.asarray(n, dtype=float)
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    numerator = n_arr * (py + u * pp) ** 2
    denominator = n_arr * py + (u ** 2) * pp
    res = numerator / denominator
    return float(res) if np.ndim(res) == 0 else res


def efficient_pooling_precision(n, pi_y, pi_p):
    """Proposition 4(ii): Precision pi_y + n * pi_p of efficient signal pooling."""
    res = pi_y + np.asarray(n, dtype=float) * pi_p
    return float(res) if np.ndim(n) == 0 else res


def background_hurts_threshold(n, pi_p, r) -> float:
    """Proposition 5, Equation (13): Threshold on pi_y below which sharper background lowers Pi(n)."""
    u = 1.0 - r
    return float(u * pi_p * (1.0 - 2.0 * u / n))


def ceiling_precision(pi_y, pi_p, r):
    """Proposition 6, Equation (14): Asymptotic precision ceiling Pi_bar as n -> infinity."""
    u = 1.0 - np.asarray(r, dtype=float)
    res = ((pi_y + u * pi_p) ** 2) / pi_y
    return float(res) if np.ndim(r) == 0 else res


def headcount_gain_bound(n, pi_y, pi_p, r) -> float:
    """Proposition 6(i): Exact gap Pi_bar - Pi(n) bounding any increase in kingmaker count."""
    u = 1.0 - r
    D = pi_y + u * pi_p
    return float((D ** 2) * (u ** 2) * pi_p / (pi_y * (n * pi_y + (u ** 2) * pi_p)))


def required_pilot_delta_closed_form(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Exact closed-form solution Delta*(n) to Pi(n; pi_p + Delta*) = Pi_bar(pi_p)."""
    u = 1.0 - r
    Pi_bar_0 = ceiling_precision(pi_y, pi_p, r)
    A = n * (u ** 2)
    B = u * (2.0 * n * pi_y - u * Pi_bar_0)
    C = n * pi_y * (pi_y - Pi_bar_0)
    disc = B ** 2 - 4.0 * A * C
    P_star = (-B + np.sqrt(disc)) / (2.0 * A)
    return float(P_star - pi_p)


def required_pilot_delta(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Numerical Brent root solver cross-checked against closed form."""
    target = ceiling_precision(pi_y, pi_p, r)

    def obj(delta):
        return precision_valuation(n, pi_y, pi_p + delta, r) - target

    hi = max(1.0, pi_p)
    while obj(hi) < 0.0:
        hi *= 2.0
    root_num = float(optimize.brentq(obj, 0.0, hi, xtol=1e-14))
    root_cf = required_pilot_delta_closed_form(n, pi_y, pi_p, r)
    assert np.isclose(root_num, root_cf, rtol=1e-11, atol=1e-13)
    return root_cf


def compute_table_1(n_ref: float = 100.0, rho: float = 0.2) -> pd.DataFrame:
    """Replicates Table I (p. 15): The Kingmaker Set and What It Knows at Observed Round Sizes."""
    F_vals = [100.0, 300.0, 1000.0, 2000.0]
    alphas = [1.10, 1.25, 1.40]
    ceiling = 1.0 / rho

    rows = []
    for alpha in alphas:
        F_star = threshold_F_star(alpha, rho, n_ref=n_ref)
        n_vals = [kingmakers_n(F, alpha=alpha, n_ref=n_ref) for F in F_vals]
        neff_vals = [effective_judgments(n, rho) for n in n_vals]
        share_vals = [neff / ceiling for neff in neff_vals]
        elast_vals = [abs(elasticity_effective_judgments(n, rho, alpha)) for n in n_vals]

        rows.append({
            "alpha": f"{alpha:.2f}",
            "Metric": "Kingmakers, n(F)",
            "$100m": f"{n_vals[0]:.1f}",
            "$300m": f"{n_vals[1]:.1f}",
            "$1bn": f"{n_vals[2]:.1f}",
            "$2bn": f"{n_vals[3]:.1f}",
            "Threshold F*": f"${F_star / 1000.0:.2f}bn",
        })
        rows.append({
            "alpha": "",
            "Metric": "Effective judgments, n_eff",
            "$100m": f"{neff_vals[0]:.2f}",
            "$300m": f"{neff_vals[1]:.2f}",
            "$1bn": f"{neff_vals[2]:.2f}",
            "$2bn": f"{neff_vals[3]:.2f}",
            "Threshold F*": "",
        })
        rows.append({
            "alpha": "",
            "Metric": "Share of ceiling, rho * n_eff",
            "$100m": f"{share_vals[0]:.2f}",
            "$300m": f"{share_vals[1]:.2f}",
            "$1bn": f"{share_vals[2]:.2f}",
            "$2bn": f"{share_vals[3]:.2f}",
            "Threshold F*": "",
        })
        rows.append({
            "alpha": "",
            "Metric": "Elasticity, |e(F)|",
            "$100m": f"{elast_vals[0]:.2f}",
            "$300m": f"{elast_vals[1]:.2f}",
            "$1bn": f"{elast_vals[2]:.2f}",
            "$2bn": f"{elast_vals[3]:.2f}",
            "Threshold F*": "",
        })
    return pd.DataFrame(rows)


def compute_table_BI() -> pd.DataFrame:
    """Replicates Table BI (p. 40): The Threshold F* Under Alternative Calibrations ($ millions)."""
    nref_vals = [50, 100, 200]
    rhos = [0.05, 0.2, 0.5]
    alphas = [1.10, 1.25, 1.40]

    data = []
    for nref in nref_vals:
        for rho in rhos:
            row = {"n_ref": nref, "rho": rho}
            for alpha in alphas:
                f_star = threshold_F_star(alpha, rho, n_ref=nref)
                row[f"alpha={alpha:.2f}"] = int(round(f_star))
            data.append(row)
    return pd.DataFrame(data)
