"""
Formalized Mathematical & Numerical Solvers for Section VII Open Theoretical Extensions:
  1. Proposition D1 (Prices): n(F)-bidder Common-Value Second-Price Auction with Correlated
     Signals (Milgrom and Weber, 1982), Winner's-Curse Shading, and Public Background
     Pass-Through Share across experiment cost F.
  2. Proposition D2 (Speed): Fudenberg-Tirole Preemption Race vs. Pilot Evidence Delay,
     closed-form critical pilot duration tau*(Delta, r, n), and speed-evidence phase map.
  3. Proposition D3 (Dynamic Spawning & Self-Fulfilling Consensus): Multi-cohort dynamic
     recursion for public pedigree precision pi_{y,t+1}, exact interior steady state pi_y*,
     endogenous correlation drift rho_t, and funding-boost self-confirming divergence.
  4. Proposition D4 (Staged Real Options): Upfront Commitment F vs. Staged Pilot-to-Scale
     Financing (psi*F + abandonment option on (1-psi)*F), additive decomposition into
     Selection Gain + Exact Bachelier/Gaussian Put Option Value of Abandonment.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import stats

from kingmaking import require
from kingmaking.core import (
    beauty_contest_weight,
    correlation_r_Pi,
    equilibrium_rho,
    kingmakers_n,
    precision_valuation,
)
from kingmaking.quadrature import (
    exact_lambda_mM,
    exact_prob_apparent_ex_post_winner,
    exact_prob_winner_funded,
)


# =============================================================================
# Extension 1 (Proposition D1): Equilibrium Pre-Product Valuations (Prices)
# =============================================================================

def milgrom_weber_pivotal_bid(
    y_j: float,
    x_signal: float,
    n_bidders: float,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    q_bar: float = 0.0,
    sigma_q: float = 1.0,
    n_quad: int = 80,
) -> dict:
    """
    Proposition D1: Numerical Gauss-Hermite evaluation of the symmetric equilibrium bid
    integral representation in an n-bidder second-price / English common-value auction
    with public background y_j = q_j + zeta_j and private diligence d_ij = q_j + xi_ij:
        b*(y_j, x; n) = E[q_j | y_j, d_1 = x, max_{k>=2} d_k = x].

    Exact closed-form linear expression at n = 2; evaluated via n_quad-node Gauss-Hermite
    quadrature against the conditional Gaussian posterior q | (y_j, d_1=x, d_2=x) for n > 2.
    """
    require(pi_y > 0.0 and pi_p > 0.0 and sigma_q > 0.0, "Precisions pi_y, pi_p, and sigma_q must be > 0.")
    require(n_quad >= 16, f"n_quad must be >= 16, got {n_quad}.")
    n_eff_bidders = max(2.0, float(n_bidders))
    pi_q = 1.0 / (sigma_q ** 2)

    naive_post = (pi_q * q_bar + pi_y * y_j + pi_p * x_signal) / (pi_q + pi_y + pi_p)

    Pi_2 = pi_q + pi_y + 2.0 * pi_p
    mu_2 = (pi_q * q_bar + pi_y * y_j + 2.0 * pi_p * x_signal) / Pi_2
    sd_2 = 1.0 / np.sqrt(Pi_2)

    if abs(n_eff_bidders - 2.0) < 1e-12:
        return {
            "pivotal_bid": float(mu_2),
            "two_bidder_linear_bid": float(mu_2),
            "naive_posterior": float(naive_post),
            "winners_curse_shading_vs_naive": float(naive_post - mu_2),
            "winners_curse_shading_vs_n2": 0.0,
        }

    gh_x, gh_w = np.polynomial.hermite.hermgauss(int(n_quad))
    q_nodes = mu_2 + np.sqrt(2.0) * sd_2 * gh_x
    cdf_factor = stats.norm.cdf(np.sqrt(pi_p) * (x_signal - q_nodes)) ** (n_eff_bidders - 2.0)
    weights = gh_w * cdf_factor
    denom = float(np.sum(weights))
    require(denom > 1e-250, f"Underflow in Milgrom-Weber quadrature denominator ({denom:.3e}).")
    pivotal_bid = float(np.sum(weights * q_nodes) / denom)

    return {
        "pivotal_bid": pivotal_bid,
        "two_bidder_linear_bid": float(mu_2),
        "naive_posterior": float(naive_post),
        "winners_curse_shading_vs_naive": float(naive_post - pivotal_bid),
        "winners_curse_shading_vs_n2": float(mu_2 - pivotal_bid),
    }


def second_order_stat_standard_normal_moments(n: float, n_quad: int = 96) -> tuple[float, float]:
    """
    Numerical Gauss-Hermite quadrature evaluation of the mean and variance of the
    second-largest order statistic Z_{(n-1:n)} under the continuous Beta-Gaussian density
    representation for real n >= 2:
        f(z; n) = n * (n - 1) * Phi(z)^(n - 2) * (1 - Phi(z)) * phi(z).
    At n = 2, agrees analytically with mean = -1/sqrt(pi) and var = 1 - 1/pi.
    """
    nc = float(n)
    require(nc >= 2.0 - 1e-12, f"Require n >= 2 for second-price auction, got {n}.")
    require(n_quad >= 16, f"n_quad must be >= 16, got {n_quad}.")
    nc = max(2.0, nc)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(int(n_quad))
    z = np.sqrt(2.0) * gh_x
    prob_w = gh_w / np.sqrt(np.pi)
    c = stats.norm.cdf(z)
    s = stats.norm.sf(z)
    factor = nc * (nc - 1.0) * (c ** (nc - 2.0)) * s * prob_w
    norm_c = float(np.sum(factor))
    require(norm_c > 0.0, "Non-positive normalization in second_order_stat_standard_normal_moments.")
    m1 = float(np.sum(z * factor) / norm_c)
    m2 = float(np.sum((z ** 2) * factor) / norm_c)
    return m1, float(max(0.0, m2 - m1 ** 2))


def simulate_common_value_auction_across_F(
    F_grid: np.ndarray,
    alpha: float = 1.25,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    r_values: tuple[float, ...] = (0.0, 0.5),
    active_r: float = 0.0,
    sigma_q: float = 1.0,
    n_sims: int = 20000,
    seed: int = 2026,
) -> dict:
    """
    Evaluates common-value auction pricing across experiment costs F (for active
    bidders n(F) >= 2), including exact F = $1,000m ($1bn) benchmarks and Monte Carlo
    cross-checks of second-order-statistic clearing-price variance shares.
    """
    r_list = list(r_values)
    if not any(abs(active_r - rv) < 1e-9 for rv in r_list):
        r_list.append(float(active_r))

    rng = np.random.default_rng(seed)
    wc_shading_curve = []
    mw_passthrough_share_pct = []
    mw_bg_share_mc = []
    resale_bg_shares = {f"r={rv:.2g}" if rv not in (0.0, 0.5) else f"r={rv:.1f}": [] for rv in r_list}

    def _r_key(rv: float) -> str:
        return f"r={rv:.1f}" if rv in (0.0, 0.5) else f"r={rv:.2g}"

    def eval_at_F(F_scalar: float) -> tuple[float, float, dict, float]:
        n_cont = max(2.0, float(kingmakers_n(float(F_scalar), alpha=alpha, n_ref=n_ref, F_ref=F_ref)))
        mw_info = milgrom_weber_pivotal_bid(
            y_j=0.0,
            x_signal=1.5 * sigma_q,
            n_bidders=n_cont,
            pi_y=pi_y,
            pi_p=pi_p,
            q_bar=0.0,
            sigma_q=sigma_q,
        )
        m1_2nd, var_2nd = second_order_stat_standard_normal_moments(n_cont)
        x_typ = m1_2nd / np.sqrt(pi_p)
        h = 1e-3
        db_dy = (
            milgrom_weber_pivotal_bid(h, x_typ, n_cont, pi_y=pi_y, pi_p=pi_p, sigma_q=sigma_q)["pivotal_bid"]
            - milgrom_weber_pivotal_bid(-h, x_typ, n_cont, pi_y=pi_y, pi_p=pi_p, sigma_q=sigma_q)["pivotal_bid"]
        ) / (2.0 * h)
        db_dx = (
            milgrom_weber_pivotal_bid(0.0, x_typ + h, n_cont, pi_y=pi_y, pi_p=pi_p, sigma_q=sigma_q)["pivotal_bid"]
            - milgrom_weber_pivotal_bid(0.0, x_typ - h, n_cont, pi_y=pi_y, pi_p=pi_p, sigma_q=sigma_q)["pivotal_bid"]
        ) / (2.0 * h)
        rel_bg_pct = float(db_dy / max(db_dy + db_dx, 1e-12) * 100.0)
        s_dict = {}
        for rv in r_list:
            rho_r = float(equilibrium_rho(pi_y, pi_p, rv))
            s_bg = rho_r / (rho_r + var_2nd * (1.0 - rho_r))
            s_dict[_r_key(rv)] = float(s_bg * 100.0)
        rho_act = float(equilibrium_rho(pi_y, pi_p, active_r))
        s_act = float(rho_act / (rho_act + var_2nd * (1.0 - rho_act)) * 100.0)
        return float(mw_info["winners_curse_shading_vs_n2"]), rel_bg_pct, s_dict, s_act

    active_r_curve = []
    n_floored_at_2 = 0
    for F_val in F_grid:
        raw_n = float(kingmakers_n(float(F_val), alpha=alpha, n_ref=n_ref, F_ref=F_ref))
        if raw_n < 2.0:
            n_floored_at_2 += 1
        wc_val, rel_bg, s_dict, s_act = eval_at_F(float(F_val))
        wc_shading_curve.append(wc_val)
        mw_passthrough_share_pct.append(rel_bg)
        active_r_curve.append(s_act)
        for k_r, val_r in s_dict.items():
            resale_bg_shares[k_r].append(val_r)

    wc_1bn, rel_bg_1bn, s_1bn, s_act_1bn = eval_at_F(1000.0)

    for n_b in (2, 5, 10, 25):
        zeta = rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=n_sims)
        xi = rng.normal(0.0, 1.0 / np.sqrt(pi_p), size=(n_sims, n_b))
        xi_2nd = np.partition(xi, -2, axis=1)[:, -2]
        om05 = float(beauty_contest_weight(pi_y, pi_p, 0.5))
        bg_comp = om05 * zeta
        priv_comp = (1.0 - om05) * xi_2nd
        tot_err = bg_comp + priv_comp
        mc_share_05 = float(np.var(bg_comp) / np.var(tot_err)) * 100.0
        rho05 = float(equilibrium_rho(pi_y, pi_p, 0.5))
        _, v2 = second_order_stat_standard_normal_moments(n_b)
        ana_share_05 = float(rho05 / (rho05 + v2 * (1.0 - rho05))) * 100.0
        if int(n_sims) >= 1500:
            require(
                abs(mc_share_05 - ana_share_05) < 5.0,
                f"Prop D1 MC price variance share mismatch at n={n_b}: mc={mc_share_05:.2f}% vs exact={ana_share_05:.2f}%.",
            )
        mw_bg_share_mc.append({
            "n_bidders": n_b,
            "mc_bg_price_var_share_r05_pct": mc_share_05,
            "exact_bg_price_var_share_r05_pct": ana_share_05,
            "wc_shading_vs_n2_at_1p5sigma": milgrom_weber_pivotal_bid(0.0, 1.5 * sigma_q, n_b, pi_y, pi_p, sigma_q=sigma_q)[
                "winners_curse_shading_vs_n2"
            ],
        })

    return {
        "F_grid": np.asarray(F_grid, dtype=float).tolist(),
        "auction_min_bidders_floor": 2.0,
        "n_bidders_floored_at_2_grid_points": int(n_floored_at_2),
        "winners_curse_shading": wc_shading_curve,
        "mw_bg_passthrough_share_pct": mw_passthrough_share_pct,
        "bg_price_variance_share_pct": resale_bg_shares,
        "bg_price_variance_share_active_r_pct": active_r_curve,
        "at_F1bn": {
            "winners_curse_shading_vs_n2": wc_1bn,
            "mw_bg_passthrough_share_r0_pct": rel_bg_1bn,
            "bg_price_variance_share_pct": s_1bn,
            "bg_price_variance_share_active_r_pct": s_act_1bn,
        },
        "mc_auction_validation": mw_bg_share_mc,
    }


# =============================================================================
# Extension 2 (Proposition D2): Speed vs. Evidence Race (Fudenberg-Tirole)
# =============================================================================

def critical_pilot_duration_tau_star(
    delta_pi_p,
    r=0.0,
    n: float = 10.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    sigma_q: float = 1.0,
    lambda_race: float = 0.25,
):
    """
    Proposition D2: Exact critical pilot duration tau*(Delta, r, n) (in years when
    lambda_race is annual preemption arrival rate) below which running a pilot with
    ABSOLUTE private-precision increase ``delta_pi_p`` (= boost_fraction * pi_p)
    strictly increases expected discounted/unpreempted frontier surplus:
        tau* = (1 / lambda_race) * ln( r(Pi(n; pi_p + Delta, r)) / r(Pi(n; pi_p, r)) ).
    """
    require(math.isfinite(float(lambda_race)) and float(lambda_race) > 0.0, f"lambda_race must be > 0, got {lambda_race}.")
    delta_arr = np.asarray(delta_pi_p, dtype=float)
    require(bool(np.all(np.isfinite(delta_arr)) and np.all(delta_arr > 0.0)), f"delta_pi_p must be finite and > 0, got {delta_pi_p!r}.")
    Pi_0 = precision_valuation(n, pi_y, pi_p, r)
    Pi_1 = precision_valuation(n, pi_y, np.asarray(pi_p, dtype=float) + delta_arr, r)
    r_0 = np.asarray(correlation_r_Pi(Pi_0, sigma_q=sigma_q), dtype=float)
    r_1 = np.asarray(correlation_r_Pi(Pi_1, sigma_q=sigma_q), dtype=float)
    res = np.log(r_1 / np.maximum(r_0, 1e-300)) / float(lambda_race)
    return float(res) if res.ndim == 0 else res


def analyze_speed_vs_evidence_race(
    n: float = 10.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    active_r: float = 0.0,
    pilot_boost: float = 0.50,
    lambda_race: float = 0.25,
) -> dict:
    """Computes critical pilot duration curves across fractional pilot boosts (Delta / pi_p) and r.

    ``pilot_boost`` is a fractional gain relative to ``pi_p`` (e.g., ``0.50`` means ``+50%``
    diligence precision, i.e., ``Delta_abs = 0.50 * pi_p``), matching ``KingmakingConfig.pilot_boost``,
    Stage 2 (``script1``), and Proposition D4 across all ``pi_p``.
    """
    require(float(pi_p) > 0.0 and float(pilot_boost) > 0.0, "pi_p and pilot_boost must be > 0.")
    boost_fraction_grid = np.linspace(0.05, 1.50, 120)
    delta_grid_abs = boost_fraction_grid * float(pi_p)
    r_grid = np.linspace(0.0, 0.95, 120)

    tau_by_r = {
        "r=0.0": (critical_pilot_duration_tau_star(delta_grid_abs, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
        "r=0.5": (critical_pilot_duration_tau_star(delta_grid_abs, r=0.5, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
        "r=0.8": (critical_pilot_duration_tau_star(delta_grid_abs, r=0.8, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
    }

    delta_50_abs = 0.50 * float(pi_p)
    delta_100_abs = 1.00 * float(pi_p)
    delta_active_abs = float(pilot_boost) * float(pi_p)

    tau_50pct_r0_months = float(critical_pilot_duration_tau_star(delta_50_abs, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0)
    tau_50pct_r05_months = float(critical_pilot_duration_tau_star(delta_50_abs, r=0.5, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0)
    tau_100pct_r0_months = float(critical_pilot_duration_tau_star(delta_100_abs, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0)
    tau_active_months = float(
        critical_pilot_duration_tau_star(delta_active_abs, r=active_r, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0
    )

    u_probe = min(1e-5, 0.01 * float(pi_y) / max(float(pi_p) + delta_active_abs, 1e-12))
    tau_u1_months = float(
        critical_pilot_duration_tau_star(
            delta_active_abs, r=1.0 - u_probe, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race
        )
        * 12.0
    )
    tau_u2_months = float(
        critical_pilot_duration_tau_star(
            delta_active_abs, r=1.0 - 0.1 * u_probe, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race
        )
        * 12.0
    )
    require(
        tau_u1_months > 0.0 and tau_u2_months < 0.12 * tau_u1_months,
        f"Expected O(1 - r) vanishing of tau* as r -> 1, got tau(1-u)={tau_u1_months:.6e}, tau(1-0.1u)={tau_u2_months:.6e}.",
    )

    return {
        "lambda_race_annual": float(lambda_race),
        "active_r": float(active_r),
        "active_pilot_boost_fraction": float(pilot_boost),
        "active_delta_pi_p_abs": float(delta_active_abs),
        "boost_fraction_grid": boost_fraction_grid.tolist(),
        "delta_grid": delta_grid_abs.tolist(),
        "r_grid": r_grid.tolist(),
        "tau_star_months_by_r": tau_by_r,
        "tau_star_delta50_r0_months": tau_50pct_r0_months,
        "tau_star_delta50_r05_months": tau_50pct_r05_months,
        "tau_star_delta100_r0_months": tau_100pct_r0_months,
        "tau_star_active_config_months": tau_active_months,
    }


# =============================================================================
# Extension 3 (Proposition D3): Dynamic Spawning & Self-Fulfilling Consensus
# =============================================================================

def dynamic_spawning_steady_state_pi_y(
    n: float = 10.0,
    pi_p: float = 1.0,
    r: float = 0.0,
    delta_y: float = 0.25,
    eta_spawn: float = 0.14,
) -> float:
    """
    Proposition D3: Exact closed-form interior steady state pi_y* of the
    entrepreneurial spawning recursion:
        pi_{y,t+1} = (1 - delta_y)*pi_{y,t} + eta_spawn * omega(pi_{y,t}, r) * Pi(n; pi_{y,t}, pi_p, r).
    Unique positive fixed point exists iff (1 - r)/n < eta_spawn / delta_y < 1:
        pi_y* = u * pi_p * (eta_spawn * n - delta_y * u) / [n * (delta_y - eta_spawn)].
    """
    u = 1.0 - float(r)
    require(
        delta_y > eta_spawn and eta_spawn * n > delta_y * u,
        f"Require (1-r)/n < eta_spawn / delta_y < 1 for interior steady state, "
        f"got (1-r)/n={u / max(n, 1e-12):.4g}, eta_spawn/delta_y={eta_spawn / max(delta_y, 1e-12):.4g}.",
    )
    return float(u * pi_p * (eta_spawn * n - delta_y * u) / (n * (delta_y - eta_spawn)))


def simulate_dynamic_spawning_and_self_fulfilling(
    T_cohorts: int = 15,
    n: float = 10.0,
    pi_y_0: float = 0.15,
    pi_p: float = 1.0,
    r: float = 0.0,
    delta_y: float = 0.25,
    eta_spawn: float = 0.14,
    funding_boost_sigma: float = 1.0,
    M: int = 100,
    m: int = 5,
    n_sims: int = 20000,
    batch_size: int = 5000,
    seed: int = 2026,
    allow_headcount_adjustment: bool = False,
) -> dict:
    """
    Simulates multi-cohort dynamics t = 0..T_cohorts under:
      (a) Pure Entrepreneurial Spawning (Proposition D3): tracks pi_{y,t} -> pi_y*,
          endogenous correlation drift rho_t, market precision Pi_t, and true winner-funded rate.
      (b) Self-Fulfilling Feedback ("When money makes winners"): funded labs receive
          +funding_boost_sigma * sigma_q ex-post capability boost.

    Preserves the exact requested headcount ``n`` by default (``allow_headcount_adjustment=False``):
      - When ``eta_spawn * n > delta_y * (1 - r)`` (with ``eta_spawn < delta_y``), the unique
        positive interior fixed point ``pi_y* > 0`` (Eq. 19) is globally attracting.
      - When ``eta_spawn * n <= delta_y * (1 - r)``, the requested parameterization lies in the
        boundary-decay regime (``equilibrium_regime = "boundary_zero"``) where ``pi_{y,t} -> 0``
        and ``rho_t -> 0`` without inflating ``n``.
      - If ``allow_headcount_adjustment=True`` is explicitly requested and ``n <= n_crit``,
        an opt-in interior illustration at ``1.15 * n_crit`` is simulated instead.
    """
    require(1 <= m < M and M >= 2, f"Require 1 <= m < M, got m={m}, M={M}.")
    require(n_sims >= 1 and batch_size >= 1, "n_sims and batch_size must be >= 1.")
    n_req = float(n)
    require(math.isfinite(n_req) and n_req > 0.0, f"n must be finite and > 0, got {n}.")
    require(0.0 < float(eta_spawn) < float(delta_y) < 1.0, "Require 0 < eta_spawn < delta_y < 1.")
    u = 1.0 - float(r)
    require(u > 0.0, f"Require r < 1 so u = 1 - r > 0, got r={r}.")

    n_crit = (float(delta_y) * u) / float(eta_spawn)
    has_requested_interior = bool(float(eta_spawn) * n_req > float(delta_y) * u)

    if has_requested_interior:
        n_spawn = n_req
        equilibrium_regime = "interior_positive"
        pi_y_star = dynamic_spawning_steady_state_pi_y(
            n=n_spawn, pi_p=pi_p, r=r, delta_y=delta_y, eta_spawn=eta_spawn
        )
        rho_star = float(equilibrium_rho(pi_y_star, pi_p, r))
    elif allow_headcount_adjustment:
        n_spawn = n_crit * 1.15
        equilibrium_regime = "adjusted_interior_opt_in"
        pi_y_star = dynamic_spawning_steady_state_pi_y(
            n=n_spawn, pi_p=pi_p, r=r, delta_y=delta_y, eta_spawn=eta_spawn
        )
        rho_star = float(equilibrium_rho(pi_y_star, pi_p, r))
    else:
        n_spawn = n_req
        equilibrium_regime = "boundary_zero"
        pi_y_star = 0.0
        rho_star = 0.0

    cohorts = list(range(T_cohorts + 1))
    pi_y_path = [float(pi_y_0)]
    for _ in range(T_cohorts):
        cur = pi_y_path[-1]
        om = float(beauty_contest_weight(cur, pi_p, r)) if cur > 0.0 else 0.0
        Pi_cur = float(precision_valuation(n_spawn, cur, pi_p, r)) if cur > 0.0 else float(n_spawn * pi_p)
        nxt = (1.0 - delta_y) * cur + eta_spawn * om * Pi_cur
        pi_y_path.append(float(max(0.0, nxt)))

    rho_path = [float(equilibrium_rho(py, pi_p, r)) if py > 0.0 else 0.0 for py in pi_y_path]
    Pi_path = [float(precision_valuation(n_spawn, py, pi_p, r)) if py > 0.0 else float(n_spawn * pi_p) for py in pi_y_path]
    true_win_path = [float(exact_prob_winner_funded(P_val, m=m, M=M) * 100.0) for P_val in Pi_path]
    apparent_win_exact_path = [
        float(exact_prob_apparent_ex_post_winner(P_val, boost_sigma=funding_boost_sigma, m=m, M=M) * 100.0)
        for P_val in Pi_path
    ]

    rng = np.random.default_rng(seed)
    apparent_hits = np.zeros(len(Pi_path), dtype=np.int64)
    done = 0
    while done < n_sims:
        cur_b = min(int(batch_size), int(n_sims) - done)
        q_base = rng.normal(0.0, 1.0, size=(cur_b, M))
        z_err = rng.normal(0.0, 1.0, size=(cur_b, M))
        for t_idx, P_val in enumerate(Pi_path):
            s_bar = q_base + z_err / np.sqrt(max(P_val, 1e-12))
            top_m = np.argpartition(s_bar, -m, axis=1)[:, -m:]
            funded_mask = np.zeros((cur_b, M), dtype=bool)
            np.put_along_axis(funded_mask, top_m, True, axis=1)
            ex_post = q_base + funding_boost_sigma * funded_mask
            ex_post_winner = np.argmax(ex_post, axis=1)[:, None]
            apparent_hits[t_idx] += int(np.sum(np.any(top_m == ex_post_winner, axis=1)))
        done += cur_b

    require(done == n_sims, f"Processed {done} != requested {n_sims} samples.")
    apparent_win_path = ((apparent_hits / float(n_sims)) * 100.0).tolist()

    return {
        "cohorts": cohorts,
        "requested_n": n_req,
        "critical_headcount_n_crit": float(n_crit),
        "n_spawning_headcount": float(n_spawn),
        "equilibrium_regime": equilibrium_regime,
        "has_requested_interior_steady_state": has_requested_interior,
        "interior_regime_adjusted": bool(abs(float(n_spawn) - n_req) > 1e-12),
        "delta_y": float(delta_y),
        "eta_spawn": float(eta_spawn),
        "pi_y_0": float(pi_y_0),
        "funding_boost_sigma": float(funding_boost_sigma),
        "pi_y_star": float(pi_y_star),
        "rho_star": float(rho_star),
        "pi_y_path": pi_y_path,
        "rho_path": rho_path,
        "Pi_path": Pi_path,
        "true_winner_funded_pct": true_win_path,
        "apparent_expost_winner_exact_pct": apparent_win_exact_path,
        "apparent_expost_winner_pct": apparent_win_path,
    }


# =============================================================================
# Extension 4 (Proposition D4): Staged Real Options (After the First Experiment)
# =============================================================================

def bachelier_abandonment_put(mu: float, s: float, strike_K: float) -> float:
    """
    Proposition D4: Exact Gaussian (Bachelier) abandonment put option value
    E[max(0, K - V_hat)] for V_hat ~ N(mu, s^2):
        (K - mu) * Phi((K - mu) / s) + s * phi((K - mu) / s).
    """
    require(
        math.isfinite(float(mu)) and math.isfinite(float(s)) and math.isfinite(float(strike_K)),
        "mu, s, and strike_K must be finite.",
    )
    require(float(s) >= 0.0, f"Volatility s must be >= 0, got {s}.")
    if s <= 1e-14:
        return float(max(0.0, strike_K - mu))
    z = (strike_K - mu) / s
    return float((strike_K - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z))


def evaluate_staged_real_options_across_F(
    F_grid: np.ndarray,
    psi_pilot_share: float = 0.12,
    delta_pi_p: float = 0.50,
    pi_exec_signal: float = 2.0,
    mu_V: float = 0.0,
    sigma_V: float = 650.0,
    sigma_arch: float = 600.0,
    alpha: float = 1.25,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    r: float = 0.0,
    M: int = 100,
    m: int = 5,
) -> dict:
    """
    Proposition D4: Compares Upfront Kingmaking (commit F upfront to top m teams)
    against Staged Pilot-to-Scale Financing (spend psi*F on pilots for top m teams
    selected by the expanded pilot allocator pool n(psi*F) with evidence gain +delta_pi_p,
    then observe pilot architectural/scaling signal of precision pi_exec_signal and
    abandon before spending (1 - psi)*F if posterior expected value < (1 - psi)*F).
    """
    require(0.0 < psi_pilot_share < 1.0, f"psi_pilot_share must lie in (0, 1), got {psi_pilot_share}.")
    require(delta_pi_p > 0.0 and pi_exec_signal > 0.0, "delta_pi_p and pi_exec_signal must be > 0.")
    lam_mM = exact_lambda_mM(m, M)
    w_up_list = []
    w_staged_list = []
    select_gain_list = []
    option_gain_list = []
    abandon_prob_list = []

    def _eval_single_F(F_f: float) -> tuple[float, float, float, float, float]:
        n_up = max(1.0, float(kingmakers_n(F_f, alpha=alpha, n_ref=n_ref, F_ref=F_ref)))
        n_pilot_pool = max(1.0, float(kingmakers_n(psi_pilot_share * F_f, alpha=alpha, n_ref=n_ref, F_ref=F_ref)))

        Pi_up = float(precision_valuation(n_up, pi_y, pi_p, r))
        Pi_stage = float(precision_valuation(n_pilot_pool, pi_y, pi_p + delta_pi_p, r))

        r_up = float(correlation_r_Pi(Pi_up, sigma_q=1.0))
        r_stage = float(correlation_r_Pi(Pi_stage, sigma_q=1.0))

        mu_sel_up = mu_V + sigma_V * r_up * lam_mM
        mu_sel_stage = mu_V + sigma_V * r_stage * lam_mM

        w_up = mu_sel_up - F_f
        delta_w_select = mu_sel_stage - mu_sel_up

        var_rem_q = 1.0 / (1.0 + Pi_stage)
        var_rev_q = (sigma_V ** 2) * ((var_rem_q ** 2) / (var_rem_q + 1.0 / pi_exec_signal))
        var_rev_arch = (sigma_arch ** 2) * (pi_exec_signal / (1.0 + pi_exec_signal))
        s_rev_dollars = float(np.sqrt(var_rev_q + var_rev_arch))

        K_scale = (1.0 - psi_pilot_share) * F_f
        delta_w_option = bachelier_abandonment_put(mu_sel_stage, s_rev_dollars, K_scale)
        p_abandon = float(stats.norm.cdf((K_scale - mu_sel_stage) / max(s_rev_dollars, 1e-12)))
        w_staged = w_up + delta_w_select + delta_w_option
        return float(w_up), float(w_staged), float(delta_w_select), float(delta_w_option), float(p_abandon * 100.0)

    for F_val in F_grid:
        w_up, w_staged, d_sel, d_opt, p_ab = _eval_single_F(float(F_val))
        w_up_list.append(w_up)
        w_staged_list.append(w_staged)
        select_gain_list.append(d_sel)
        option_gain_list.append(d_opt)
        abandon_prob_list.append(p_ab)

    _, _, sel_1bn, opt_1bn, ab_1bn = _eval_single_F(1000.0)

    return {
        "F_grid": np.asarray(F_grid, dtype=float).tolist(),
        "psi_pilot_share": psi_pilot_share,
        "delta_pi_p": float(delta_pi_p),
        "pilot_boost_fraction": float(delta_pi_p) / float(pi_p),
        "r_risk": float(r),
        "w_upfront_millions": w_up_list,
        "w_staged_millions": w_staged_list,
        "selection_gain_millions": select_gain_list,
        "abandonment_option_millions": option_gain_list,
        "abandonment_prob_pct": abandon_prob_list,
        "at_F1bn": {
            "selection_gain_millions": sel_1bn,
            "abandonment_option_millions": opt_1bn,
            "total_gain_millions": float(sel_1bn + opt_1bn),
            "abandonment_prob_pct": ab_1bn,
        },
    }
