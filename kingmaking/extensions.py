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

import numpy as np
from scipy import integrate, stats

from kingmaking.core import (
    beauty_contest_weight,
    correlation_r_Pi,
    equilibrium_rho,
    expected_funded_quality,
    kingmakers_n,
    precision_valuation,
)
from kingmaking.quadrature import exact_lambda_mM, exact_prob_winner_funded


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
    Proposition D1: Symmetric equilibrium bid in an n-bidder second-price / English
    common-value auction with public background y_j = q_j + zeta_j and private
    diligence d_ij = q_j + xi_ij:
        b*(y_j, x; n) = E[q_j | y_j, d_1 = x, max_{k>=2} d_k = x].

    Also computes the unshaded two-signal expectation E[q_j | y_j, d_1=x, d_2=x]
    (which equals b* at n=2) and naive single-bidder posterior E[q_j | y_j, d_1=x],
    quantifying exact Winner's Curse shading WC(y_j, x; n).
    """
    n_eff_bidders = max(2.0, float(n_bidders))
    pi_q = 1.0 / (sigma_q ** 2)

    # Naive 1-signal posterior E[q | y, d_1 = x]
    naive_post = (pi_q * q_bar + pi_y * y_j + pi_p * x_signal) / (pi_q + pi_y + pi_p)

    # Base Gaussian density matching (prior * y_j * d_1=x * d_2=x):
    # q | (y_j, d_1=x, d_2=x) ~ N(mu_2, 1 / Pi_2)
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

    # Gauss-Hermite integration over q ~ N(mu_2, sd_2^2) weighted by Phi(sqrt(pi_p)*(x - q))^(n - 2)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    q_nodes = mu_2 + np.sqrt(2.0) * sd_2 * gh_x
    cdf_factor = stats.norm.cdf(np.sqrt(pi_p) * (x_signal - q_nodes)) ** (n_eff_bidders - 2.0)
    weights = gh_w * cdf_factor
    denom = float(np.sum(weights))
    pivotal_bid = float(np.sum(weights * q_nodes) / max(denom, 1e-300))

    return {
        "pivotal_bid": pivotal_bid,
        "two_bidder_linear_bid": float(mu_2),
        "naive_posterior": float(naive_post),
        "winners_curse_shading_vs_naive": float(naive_post - pivotal_bid),
        "winners_curse_shading_vs_n2": float(mu_2 - pivotal_bid),
    }


def second_order_stat_standard_normal_moments(n: float, n_quad: int = 96) -> tuple[float, float]:
    """
    Exact mean and variance of the second-largest order statistic Z_{(n-1:n)}
    under the continuous Beta-Gaussian density for any real n >= 2:
        f(z; n) = n * (n - 1) * Phi(z)^(n - 2) * (1 - Phi(z)) * phi(z).
    Evaluated to 1e-13 precision via 96-point Gauss-Hermite quadrature against phi(z).
    At n = 2: mean = -1/sqrt(pi), var = 1 - 1/pi.
    """
    nc = float(n)
    if nc < 2.0 - 1e-12:
        raise ValueError("Require n >= 2 for second-price auction.")
    nc = max(2.0, nc)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * gh_x
    prob_w = gh_w / np.sqrt(np.pi)
    c = stats.norm.cdf(z)
    s = stats.norm.sf(z)
    factor = nc * (nc - 1.0) * (c ** (nc - 2.0)) * s * prob_w
    norm_c = float(np.sum(factor))
    m1 = float(np.sum(z * factor) / norm_c)
    m2 = float(np.sum((z ** 2) * factor) / norm_c)
    return m1, float(m2 - m1 ** 2)


def simulate_common_value_auction_across_F(
    F_grid: np.ndarray,
    alpha: float = 1.25,
    n_ref: float = 100.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    r_values: tuple[float, ...] = (0.0, 0.5),
    sigma_q: float = 1.0,
    n_sims: int = 20000,
    seed: int = 2026,
) -> dict:
    """
    Evaluates common-value auction pricing across experiment costs F (for active
    bidders n(F) >= 2):
      1. Exact multi-bidder pivotal Winner's-Curse Shading WC_piv(F) = b*(0, x; 2) - b*(0, x; n(F)) >= 0
         at high diligence signal (x = +1.5 sigma_q, y = 0).
      2. Exact Milgrom-Weber marginal public-background pass-through share
         (db*/dy) / (db*/dy + db*/dx) at typical pivotal signal E[Z_{(n-1:n)}],
         demonstrating Milgrom (1981) information-aggregation collapse as F rises.
      3. Smooth resale-coupled clearing-price background variance share S_bg(n(F), r)
         from Proposition D1 (Equation 17) for r in r_values, plus exact F = $1bn benchmarks.
    """
    rng = np.random.default_rng(seed)
    wc_shading_curve = []
    mw_passthrough_share_pct = []
    mw_bg_share_mc = []
    resale_bg_shares = {f"r={rv:.1f}": [] for rv in r_values}

    def eval_at_F(F_scalar: float) -> tuple[float, float, dict]:
        n_cont = max(2.0, kingmakers_n(float(F_scalar), alpha=alpha, n_ref=n_ref))
        mw_info = milgrom_weber_pivotal_bid(
            y_j=0.0, x_signal=1.5 * sigma_q, n_bidders=n_cont,
            pi_y=pi_y, pi_p=pi_p, q_bar=0.0, sigma_q=sigma_q,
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
        for rv in r_values:
            rho_r = equilibrium_rho(pi_y, pi_p, rv)
            s_bg = rho_r / (rho_r + var_2nd * (1.0 - rho_r))
            s_dict[f"r={rv:.1f}"] = float(s_bg * 100.0)
        return float(mw_info["winners_curse_shading_vs_n2"]), rel_bg_pct, s_dict

    for F_val in F_grid:
        wc_val, rel_bg, s_dict = eval_at_F(float(F_val))
        wc_shading_curve.append(wc_val)
        mw_passthrough_share_pct.append(rel_bg)
        for k_r, val_r in s_dict.items():
            resale_bg_shares[k_r].append(val_r)

    wc_1bn, rel_bg_1bn, s_1bn = eval_at_F(1000.0)

    # Also run direct Monte Carlo check at representative bidder counts n in {2, 5, 10, 25}
    for n_b in (2, 5, 10, 25):
        zeta = rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=n_sims)
        xi = rng.normal(0.0, 1.0 / np.sqrt(pi_p), size=(n_sims, n_b))
        xi_2nd = np.partition(xi, -2, axis=1)[:, -2]
        om05 = beauty_contest_weight(pi_y, pi_p, 0.5)
        bg_comp = om05 * zeta
        priv_comp = (1.0 - om05) * xi_2nd
        tot_err = bg_comp + priv_comp
        mc_share_05 = float(np.var(bg_comp) / np.var(tot_err)) * 100.0
        rho05 = equilibrium_rho(pi_y, pi_p, 0.5)
        _, v2 = second_order_stat_standard_normal_moments(n_b)
        ana_share_05 = float(rho05 / (rho05 + v2 * (1.0 - rho05))) * 100.0
        mw_bg_share_mc.append({
            "n_bidders": n_b,
            "mc_bg_price_var_share_r05_pct": mc_share_05,
            "exact_bg_price_var_share_r05_pct": ana_share_05,
            "wc_shading_vs_n2_at_1p5sigma": milgrom_weber_pivotal_bid(0.0, 1.5, n_b, pi_y, pi_p)["winners_curse_shading_vs_n2"],
        })

    return {
        "F_grid": F_grid.tolist(),
        "winners_curse_shading": wc_shading_curve,
        "mw_bg_passthrough_share_pct": mw_passthrough_share_pct,
        "bg_price_variance_share_pct": resale_bg_shares,
        "at_F1bn": {
            "winners_curse_shading_vs_n2": wc_1bn,
            "mw_bg_passthrough_share_r0_pct": rel_bg_1bn,
            "bg_price_variance_share_pct": s_1bn,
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
    lambda_race is annual preemption arrival rate) below which running a pilot
    strictly increases expected discounted/unpreempted frontier surplus:
        tau* = (1 / lambda_race) * ln( r(Pi(n; pi_p + Delta, r)) / r(Pi(n; pi_p, r)) ).
    """
    Pi_0 = precision_valuation(n, pi_y, pi_p, r)
    Pi_1 = precision_valuation(n, pi_y, pi_p + np.asarray(delta_pi_p, dtype=float), r)
    r_0 = correlation_r_Pi(Pi_0, sigma_q=sigma_q)
    r_1 = correlation_r_Pi(Pi_1, sigma_q=sigma_q)
    res = np.log(r_1 / np.maximum(r_0, 1e-300)) / lambda_race
    return float(res) if (np.ndim(delta_pi_p) == 0 and np.ndim(r) == 0) else res


def analyze_speed_vs_evidence_race(
    n: float = 10.0,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    lambda_race: float = 0.25,
) -> dict:
    """Computes critical pilot duration curves across (Delta, r) for Figure 6(b) and Table DI."""
    delta_grid = np.linspace(0.05, 1.50, 120)
    r_grid = np.linspace(0.0, 0.95, 120)

    tau_by_r = {
        "r=0.0": (critical_pilot_duration_tau_star(delta_grid, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
        "r=0.5": (critical_pilot_duration_tau_star(delta_grid, r=0.5, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
        "r=0.8": (critical_pilot_duration_tau_star(delta_grid, r=0.8, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0).tolist(),
    }

    tau_50pct_r0_months = critical_pilot_duration_tau_star(0.50, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0
    tau_50pct_r05_months = critical_pilot_duration_tau_star(0.50, r=0.5, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0
    tau_100pct_r0_months = critical_pilot_duration_tau_star(1.00, r=0.0, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0

    # Verify limit r -> 1 collapses tau* -> 0 (O(1 - r) first-order convergence)
    tau_near1_months = critical_pilot_duration_tau_star(0.50, r=1.0 - 1e-6, n=n, pi_y=pi_y, pi_p=pi_p, lambda_race=lambda_race) * 12.0
    assert tau_near1_months < 1e-3

    return {
        "lambda_race_annual": lambda_race,
        "delta_grid": delta_grid.tolist(),
        "r_grid": r_grid.tolist(),
        "tau_star_months_by_r": tau_by_r,
        "tau_star_delta50_r0_months": float(tau_50pct_r0_months),
        "tau_star_delta50_r05_months": float(tau_50pct_r05_months),
        "tau_star_delta100_r0_months": float(tau_100pct_r0_months),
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
        pi_{y,t+1} = (1 - delta_y)*pi_{y,t} + eta_spawn * omega(pi_{y,t}, r) * Pi(n; pi_{y,t}, pi_p, r),
    where omega * Pi simplifies to n * pi_y * (pi_y + u*pi_p) / (n*pi_y + u^2*pi_p), u = 1 - r.
    Unique positive fixed point exists iff (1 - r)/n < eta_spawn / delta_y < 1:
        pi_y* = u * pi_p * (eta_spawn * n - delta_y * u) / [n * (delta_y - eta_spawn)].
    """
    u = 1.0 - r
    if not (delta_y > eta_spawn and eta_spawn * n > delta_y * u):
        raise ValueError("Require (1-r)/n < eta_spawn / delta_y < 1 for interior steady state.")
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
    seed: int = 2026,
) -> dict:
    """
    Simulates multi-cohort dynamics t = 0..T_cohorts under:
      (a) Pure Entrepreneurial Spawning (Proposition D3): tracks pi_{y,t} -> pi_y*,
          endogenous correlation drift rho_t, market precision Pi_t (which falls once
          pi_{y,t} < Proposition 5 threshold!), and true winner-funded rate.
      (b) Self-Fulfilling Feedback ("When money makes winners"): funded labs receive
          +funding_boost_sigma * sigma_q ex-post capability boost, causing apparent
          ex-post winner hit rate to diverge starkly from true pre-funding discovery.
    """
    rng = np.random.default_rng(seed)
    pi_y_star = dynamic_spawning_steady_state_pi_y(n=n, pi_p=pi_p, r=r, delta_y=delta_y, eta_spawn=eta_spawn)
    rho_star = equilibrium_rho(pi_y_star, pi_p, r)

    cohorts = list(range(T_cohorts + 1))
    pi_y_path = [float(pi_y_0)]
    for _ in range(T_cohorts):
        cur = pi_y_path[-1]
        om = beauty_contest_weight(cur, pi_p, r)
        Pi_cur = precision_valuation(n, cur, pi_p, r)
        nxt = (1.0 - delta_y) * cur + eta_spawn * om * Pi_cur
        pi_y_path.append(float(nxt))

    rho_path = [float(equilibrium_rho(py, pi_p, r)) for py in pi_y_path]
    Pi_path = [float(precision_valuation(n, py, pi_p, r)) for py in pi_y_path]
    true_win_path = [float(exact_prob_winner_funded(P_val, m=m, M=M) * 100.0) for P_val in Pi_path]

    # Monte Carlo apparent ex-post winner hit rate under treatment boost +funding_boost_sigma
    q_base = rng.normal(0.0, 1.0, size=(n_sims, M))
    z_err = rng.normal(0.0, 1.0, size=(n_sims, M))
    apparent_win_path = []
    for P_val in Pi_path:
        s_bar = q_base + z_err / np.sqrt(P_val)
        top_m = np.argpartition(s_bar, -m, axis=1)[:, -m:]
        funded_mask = np.zeros_like(q_base, dtype=bool)
        np.put_along_axis(funded_mask, top_m, True, axis=1)
        ex_post = q_base + funding_boost_sigma * funded_mask
        ex_post_winner = np.argmax(ex_post, axis=1)[:, None]
        apparent_hit = float(np.mean(np.any(top_m == ex_post_winner, axis=1)) * 100.0)
        apparent_win_path.append(apparent_hit)

    return {
        "cohorts": cohorts,
        "pi_y_star": pi_y_star,
        "rho_star": rho_star,
        "pi_y_path": pi_y_path,
        "rho_path": rho_path,
        "Pi_path": Pi_path,
        "true_winner_funded_pct": true_win_path,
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
    if s <= 1e-14:
        return float(max(0.0, strike_K - mu))
    z = (strike_K - mu) / s
    return float((strike_K - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z))


def evaluate_staged_real_options_across_F(
    F_grid: np.ndarray,
    psi_pilot_share: float = 0.12,
    delta_pi_p: float = 0.75,
    pi_exec_signal: float = 2.0,
    mu_V: float = 0.0,
    sigma_V: float = 650.0,
    sigma_arch: float = 600.0,
    alpha: float = 1.25,
    n_ref: float = 100.0,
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

    Total project value is V_j = mu_V + sigma_V * q_j + sigma_arch * eps_arch_j, where
    team quality q_j is screened ex ante and architectural viability eps_arch_j ~ N(0,1)
    is learnable only by running code during the pilot (Gompers, 1995; Manso, 2011).

    Decomposes total expected welfare gain per funded slot (in $ millions) into:
      1. Ex-ante Selection Gain: Delta w_select = sigma_V * [r(Pi_stage) - r(Pi_up)] * Lambda_{m,M}
      2. Ex-post Abandonment Real-Option Value: Delta w_option = E[max(0, (1 - psi)*F - V_hat_j)]
    """
    lam_mM = exact_lambda_mM(m, M)
    w_up_list = []
    w_staged_list = []
    select_gain_list = []
    option_gain_list = []
    abandon_prob_list = []

    def _eval_single_F(F_f: float) -> tuple[float, float, float, float, float]:
        n_up = max(1.0, kingmakers_n(F_f, alpha=alpha, n_ref=n_ref))
        n_pilot_pool = max(1.0, kingmakers_n(psi_pilot_share * F_f, alpha=alpha, n_ref=n_ref))

        Pi_up = precision_valuation(n_up, pi_y, pi_p, r)
        Pi_stage = precision_valuation(n_pilot_pool, pi_y, pi_p + delta_pi_p, r)

        r_up = correlation_r_Pi(Pi_up, sigma_q=1.0)
        r_stage = correlation_r_Pi(Pi_stage, sigma_q=1.0)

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
        "F_grid": F_grid.tolist(),
        "psi_pilot_share": psi_pilot_share,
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
