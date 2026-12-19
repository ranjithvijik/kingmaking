"""
Script 0: Exact Symbolic Verification of Equations (1)-(16), All Appendix A Proofs,
          and Formalized Section VII Extension Propositions (D1-D4)
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Uses SymPy to algebraically derive and verify every numbered equation (1)-(16),
every Lemma, Proposition (1-8), Corollary (1-2), Section VI Remark, Appendix B
Lorenz curve inversion, every intermediate proof step in Appendix A, and all
four formalized Section VII theoretical extensions (Propositions D1-D4).
Persists symbolic verification certificates to outputs/replication_results.json.
"""

import os
import sympy as sp

from kingmaking.core import OUTPUT_DIR, save_results_manifest


def verify_all_symbolic_proofs():
    """
    Executes exact symbolic proofs for Equations (1)-(16), Propositions 1-8,
    Lemma 1, Corollaries 1-2, Appendix B Lorenz calibration, and Extension
    Propositions D1-D4. Raises AssertionError if any symbolic identity fails.
    """
    certs = {}

    # -------------------------------------------------------------------------
    # 1. Appendix B & Proposition 1 (Equations 1 & 3): Pareto Tail & Lorenz Curve
    # -------------------------------------------------------------------------
    k, k_min = sp.symbols("k k_min", positive=True)
    alpha = sp.symbols("alpha", real=True)
    alpha_gt1 = sp.symbols("alpha_gt1", positive=True)
    a_sub = 1 + alpha_gt1

    pdf_K = sp.diff(1 - (k_min / k) ** a_sub, k)
    mean_K = sp.integrate(k * pdf_K, (k, k_min, sp.oo))
    assert sp.simplify(mean_K - (a_sub * k_min) / (a_sub - 1)) == 0

    u, x, p = sp.symbols("u x p", positive=True)
    k_quantile = k_min * (1 - u) ** (-1 / a_sub)
    antideriv = sp.integrate(k_quantile, u)
    L_x = sp.simplify((antideriv.subs(u, x) - antideriv.subs(u, 0)) / mean_K)
    expected_L_x = 1 - (1 - x) ** (1 - 1 / a_sub)
    assert sp.simplify(L_x - expected_L_x) == 0

    top_share = sp.simplify(1 - expected_L_x.subs(x, 1 - p))
    assert sp.simplify(top_share - p ** (1 - 1 / a_sub)) == 0
    alpha_inv = sp.solve(sp.Eq(sp.Symbol("log_s"), (1 - 1 / alpha) * sp.Symbol("log_p")), alpha)[0]
    assert sp.simplify(alpha_inv - 1 / (1 - sp.Symbol("log_s") / sp.Symbol("log_p"))) == 0

    N, kappa, F, c, gamma = sp.symbols("N kappa F c gamma", positive=True)
    n_F = N * (kappa * k_min / F) ** a_sub
    n_S_F = N * (kappa * c * gamma * k_min / F) ** a_sub
    elast_n = sp.simplify(F * sp.diff(n_F, F) / n_F)
    elast_nS = sp.simplify(F * sp.diff(n_S_F, F) / n_S_F)
    assert sp.simplify(elast_n + a_sub) == 0
    assert sp.simplify(elast_nS + a_sub) == 0
    assert sp.simplify(n_S_F / n_F - (c * gamma) ** a_sub) == 0
    dlnn_dalpha = sp.simplify(sp.diff(sp.log(N * (kappa * k_min / F) ** alpha), alpha))
    assert sp.simplify(dlnn_dalpha + sp.log(F / (kappa * k_min))) == 0
    certs["prop1_and_lorenz"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 2. Proof of Lemma 1 (Equations 2 & 4): Effective Judgments & Sufficiency
    # -------------------------------------------------------------------------
    n_sym = sp.symbols("n", positive=True)
    rho = sp.symbols("rho", nonnegative=True)
    sigma_e = sp.symbols("sigma_e", positive=True)

    var_sbar = sp.simplify((n_sym * sigma_e ** 2 + n_sym * (n_sym - 1) * rho * sigma_e ** 2) / (n_sym ** 2))
    n_eff_expr = sp.simplify(sigma_e ** 2 / var_sbar)
    assert sp.simplify(n_eff_expr - n_sym / (1 + (n_sym - 1) * rho)) == 0

    rho_pos = sp.symbols("rho_pos", positive=True)
    ceil_diff = sp.factor(1 / rho_pos - n_sym / (1 + (n_sym - 1) * rho_pos))
    assert sp.simplify(ceil_diff - (1 - rho_pos) / (rho_pos * (1 + (n_sym - 1) * rho_pos))) == 0

    rho_lt1 = sp.symbols("rho_lt1", positive=True)
    Sigma_4 = (sigma_e ** 2) * (rho_lt1 * sp.eye(4) + (1 - rho_lt1) * sp.ones(4, 4))
    ones_4 = sp.ones(4, 1)
    gls_raw_4 = sp.simplify(Sigma_4.inv() * ones_4)
    for idx in range(1, 4):
        assert sp.simplify(gls_raw_4[idx] - gls_raw_4[0]) == 0
    certs["lemma1"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 3. Proof of Proposition 2 (Equation 5): Quality of the Funded Set
    # -------------------------------------------------------------------------
    q_bar = sp.symbols("q_bar", real=True)
    sigma_q, Pi_sym = sp.symbols("sigma_q Pi", positive=True)
    sigma_s = sp.sqrt(sigma_q ** 2 + 1 / Pi_sym)
    r_Pi = sp.simplify(sigma_q / sigma_s)
    r_Pi_eq5 = sp.sqrt(sigma_q ** 2 * Pi_sym / (1 + sigma_q ** 2 * Pi_sym))
    assert sp.simplify(r_Pi ** 2 - r_Pi_eq5 ** 2) == 0
    assert sp.simplify(
        sp.diff(r_Pi_eq5, Pi_sym) - sigma_q / (2 * sp.sqrt(Pi_sym) * (1 + sigma_q ** 2 * Pi_sym) ** sp.Rational(3, 2))
    ) == 0
    certs["prop2"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 4. Proof of Proposition 3 & Corollary 1 (Equations 6, 7, 8)
    # -------------------------------------------------------------------------
    dln_neff_dln_n = sp.simplify((n_sym / n_eff_expr) * sp.diff(n_eff_expr, n_sym))
    assert sp.simplify(dln_neff_dln_n - (1 - rho) / (1 + (n_sym - 1) * rho)) == 0

    neff_of_F = n_eff_expr.subs(n_sym, n_F)
    eps_F = sp.simplify(F * sp.diff(neff_of_F, F) / neff_of_F)
    eps_eq6 = -a_sub * (1 - rho) / (1 + (n_F - 1) * rho)
    assert sp.simplify(eps_F - eps_eq6) == 0

    elast_r_Pi = sp.simplify(Pi_sym * sp.diff(r_Pi_eq5, Pi_sym) / r_Pi_eq5)
    assert sp.simplify(elast_r_Pi - sp.Rational(1, 2) / (1 + sigma_q ** 2 * Pi_sym)) == 0

    abs_eps = a_sub * (1 - rho_pos) / (1 + (n_sym - 1) * rho_pos)
    d_abs_eps_drho = sp.simplify(sp.diff(abs_eps, rho_pos))
    assert sp.simplify(d_abs_eps_drho + a_sub * n_sym / (1 + (n_sym - 1) * rho_pos) ** 2) == 0

    assert sp.simplify(abs_eps.subs(n_sym, 1 / rho_pos) - a_sub * (1 - rho_pos) / (2 - rho_pos)) == 0
    F_star_sol = sp.solve(sp.Eq(N * (kappa * k_min / F) ** a_sub, 1 / rho_pos), F)[0]
    assert sp.simplify(F_star_sol - kappa * k_min * (N * rho_pos) ** (1 / a_sub)) == 0

    n_C, n_D = sp.symbols("n_C n_D", positive=True)
    cor1_ratio = sp.simplify(n_eff_expr.subs(n_sym, n_D) / n_eff_expr.subs(n_sym, n_C))
    cor1_eq8 = (n_D / n_C) * (1 + (n_C - 1) * rho) / (1 + (n_D - 1) * rho)
    assert sp.simplify(cor1_ratio - cor1_eq8) == 0
    d_cor1_drho = sp.simplify(sp.diff(cor1_eq8, rho))
    assert sp.simplify(d_cor1_drho - (n_D / n_C) * (n_C - n_D) / (1 + (n_D - 1) * rho) ** 2) == 0
    assert sp.simplify(cor1_eq8.subs(rho, 0) - n_D / n_C) == 0
    assert sp.simplify(sp.limit(cor1_eq8, rho, 1) - 1) == 0
    certs["prop3_and_cor1"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 5. Proof of Proposition 4 (Equations 9, 10, 11, 12)
    # -------------------------------------------------------------------------
    pi_q, pi_y, pi_p = sp.symbols("pi_q pi_y pi_p", positive=True)
    r_w = sp.symbols("r", nonnegative=True)
    u_w = sp.symbols("u", positive=True)

    Pi_0 = pi_q + pi_y + pi_p
    beta_y = pi_y / Pi_0
    beta_p = pi_p / Pi_0
    c_0 = pi_q * q_bar / Pi_0

    k0_s, w_s, v_s = sp.symbols("k_0 w v", real=True)
    eq_k0 = sp.Eq(k0_s, (1 - r_w) * c_0 + r_w * (k0_s + v_s * c_0))
    eq_w = sp.Eq(w_s, (1 - r_w) * beta_y + r_w * (w_s + v_s * beta_y))
    eq_v = sp.Eq(v_s, (1 - r_w) * beta_p + r_w * v_s * beta_p)
    sol_p4 = sp.solve([eq_k0, eq_w, eq_v], (k0_s, w_s, v_s), dict=True)[0]

    assert sp.simplify(sol_p4[v_s] - (1 - r_w) * beta_p / (1 - r_w * beta_p)) == 0
    assert sp.simplify(sol_p4[w_s] - beta_y / (1 - r_w * beta_p)) == 0
    assert sp.simplify(sol_p4[k0_s] - c_0 / (1 - r_w * beta_p)) == 0

    lam_s = sp.simplify(sol_p4[w_s] + sol_p4[v_s])
    omega_s = sp.simplify(sol_p4[w_s] / lam_s)
    assert sp.simplify(omega_s - pi_y / (pi_y + (1 - r_w) * pi_p)) == 0

    var_common = omega_s ** 2 / pi_y
    var_idio = (1 - omega_s) ** 2 / pi_p
    rho_r_sym = sp.simplify(var_common / (var_common + var_idio))
    pi_r_sym = sp.simplify(1 / (var_common + var_idio))

    assert sp.simplify(rho_r_sym - pi_y / (pi_y + (1 - r_w) ** 2 * pi_p)) == 0
    assert sp.simplify(pi_r_sym - (pi_y + (1 - r_w) * pi_p) ** 2 / (pi_y + (1 - r_w) ** 2 * pi_p)) == 0

    Pi_n_sym = sp.simplify(pi_r_sym * n_eff_expr.subs({n_sym: n_sym, rho: rho_r_sym}))
    Pi_n_eq12 = n_sym * (pi_y + (1 - r_w) * pi_p) ** 2 / (n_sym * pi_y + (1 - r_w) ** 2 * pi_p)
    assert sp.simplify(Pi_n_sym - Pi_n_eq12) == 0

    V_u = (pi_y + u_w ** 2 * pi_p / n_sym) / (pi_y + u_w * pi_p) ** 2
    dV_du = sp.simplify(sp.diff(V_u, u_w))
    assert sp.simplify(dV_du - 2 * pi_p * pi_y * (u_w / n_sym - 1) / (pi_y + u_w * pi_p) ** 3) == 0

    Pi_n_u = 1 / V_u
    eff_gap = sp.factor((pi_y + n_sym * pi_p) - Pi_n_u)
    expected_eff_gap = pi_y * pi_p * (n_sym - u_w) ** 2 / (n_sym * pi_y + u_w ** 2 * pi_p)
    assert sp.simplify(eff_gap - expected_eff_gap) == 0
    certs["prop4"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 6. Proof of Proposition 5 (Equation 13): When Background Hurts
    # -------------------------------------------------------------------------
    dV_dpi_y = sp.simplify(sp.diff(V_u, pi_y))
    assert sp.simplify(dV_dpi_y - (u_w * pi_p - pi_y - 2 * u_w ** 2 * pi_p / n_sym) / (pi_y + u_w * pi_p) ** 3) == 0

    Pi_bar_u = (pi_y + u_w * pi_p) ** 2 / pi_y
    dPibar_dpi_y = sp.factor(sp.diff(Pi_bar_u, pi_y))
    assert sp.simplify(dPibar_dpi_y - (pi_y + u_w * pi_p) * (pi_y - u_w * pi_p) / (pi_y ** 2)) == 0
    certs["prop5"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 7. Proof of Proposition 6 & Corollary 2 (Equation 14): Evidence vs Headcount
    # -------------------------------------------------------------------------
    D_u = pi_y + u_w * pi_p
    dPi_dn = sp.simplify(sp.diff(Pi_n_u, n_sym))
    d2Pi_dn2 = sp.simplify(sp.diff(Pi_n_u, n_sym, 2))
    assert sp.simplify(dPi_dn - D_u ** 2 * u_w ** 2 * pi_p / (n_sym * pi_y + u_w ** 2 * pi_p) ** 2) == 0
    assert sp.simplify(d2Pi_dn2 + 2 * D_u ** 2 * u_w ** 2 * pi_p * pi_y / (n_sym * pi_y + u_w ** 2 * pi_p) ** 3) == 0
    assert sp.simplify(sp.limit(Pi_n_u, n_sym, sp.oo) - Pi_bar_u) == 0

    headcount_gap = sp.simplify(Pi_bar_u - Pi_n_u)
    assert sp.simplify(headcount_gap - D_u ** 2 * u_w ** 2 * pi_p / (pi_y * (n_sym * pi_y + u_w ** 2 * pi_p))) == 0

    dV_dpi_p = sp.simplify(sp.diff(V_u, pi_p))
    assert sp.simplify(dV_dpi_p - u_w * (pi_y * (u_w / n_sym - 2) - u_w ** 2 * pi_p / n_sym) / (pi_y + u_w * pi_p) ** 3) == 0
    assert sp.simplify(sp.diff(Pi_bar_u, pi_p) - 2 * u_w * D_u / pi_y) == 0
    certs["prop6_and_cor2"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 8. Proof of Proposition 7 (Equations 15 & 16): Schur-Complement Removal Loss
    # -------------------------------------------------------------------------
    a11, a12, a13, a22, a23, a33 = sp.symbols("a11 a12 a13 a22 a23 a33", real=True)
    A_inv = sp.Matrix([
        [a11, a12, a13],
        [a12, a22, a23],
        [a13, a23, a33],
    ])
    A_11_block = A_inv[:2, :2]
    a_12_vec = A_inv[:2, 2]
    R_minus_3_inv = A_11_block - (a_12_vec * a_12_vec.T) / a33
    ones_3 = sp.ones(3, 1)
    ones_2 = sp.ones(2, 1)
    neff_full = (ones_3.T * A_inv * ones_3)[0, 0]
    neff_rem = (ones_2.T * R_minus_3_inv * ones_2)[0, 0]
    g_3 = (A_inv * ones_3)[2, 0]
    delta_3_proof = sp.simplify(neff_full - neff_rem)
    assert sp.simplify(delta_3_proof - (g_3 ** 2) / a33) == 0
    certs["prop7"] = "VERIFIED"

    # -------------------------------------------------------------------------
    # 9. Proof of Proposition 8: Core-Periphery Conditional Precision & Peeling
    # -------------------------------------------------------------------------
    nc_s, phi_s, a_s = sp.symbols("n_c phi a", positive=True)
    b_s = a_s + phi_s
    f_n = lambda m_arg: m_arg / (m_arg * phi_s + a_s)

    f_step = sp.simplify(f_n(nc_s) - f_n(nc_s - 1))
    f_step_expected = a_s / ((nc_s * phi_s + a_s) * ((nc_s - 1) * phi_s + a_s))
    assert sp.simplify(f_step - f_step_expected) == 0

    k_extra = sp.symbols("k_extra", nonnegative=True)
    periph_minus_core_P_loss = sp.factor((1 / b_s) - f_step_expected.subs(nc_s, 2 + k_extra))
    num_p8, den_p8 = sp.fraction(periph_minus_core_P_loss)
    assert all(coeff > 0 for coeff in sp.Poly(sp.expand(num_p8), a_s, phi_s, k_extra).coeffs())
    assert all(coeff > 0 for coeff in sp.Poly(sp.expand(den_p8), a_s, phi_s, k_extra).coeffs())
    assert sp.simplify(f_n(1) - f_n(0) - 1 / b_s) == 0

    rho0_s = 1 - a_s - phi_s
    R_cp_4 = sp.Matrix([
        [1, rho0_s + phi_s, rho0_s, rho0_s],
        [rho0_s + phi_s, 1, rho0_s, rho0_s],
        [rho0_s, rho0_s, 1, rho0_s],
        [rho0_s, rho0_s, rho0_s, 1],
    ])
    neff_cp_mat = sp.simplify((sp.ones(1, 4) * R_cp_4.inv() * sp.ones(4, 1))[0, 0])
    P_cp_4 = f_n(2) + 2 / b_s
    neff_cp_formula = sp.simplify(1 / (rho0_s + 1 / P_cp_4))
    assert sp.simplify(neff_cp_mat - neff_cp_formula) == 0
    certs["prop8"] = "VERIFIED"

    # =========================================================================
    # 10. Formalized Section VII Extension Proofs (Propositions D1 - D4)
    # =========================================================================

    # --- Proposition D1 (Prices: Common-Value Auction & Background Pass-Through) ---
    q_sym, y_sym, x_sym = sp.symbols("q y x", real=True)
    # At n=2, log kernel of p(q | y, d_1=x, d_2=x) is -1/2 [pi_q(q-q_bar)^2 + pi_y(y-q)^2 + 2*pi_p(x-q)^2]
    quad_exp_n2 = pi_q * (q_sym - q_bar) ** 2 + pi_y * (y_sym - q_sym) ** 2 + 2 * pi_p * (x_sym - q_sym) ** 2
    # Posterior mean maximizes the quadratic exponent (first derivative = 0)
    mu_n2 = sp.solve(sp.Eq(sp.diff(quad_exp_n2, q_sym), 0), q_sym)[0]
    assert sp.simplify(mu_n2 - (pi_q * q_bar + pi_y * y_sym + 2 * pi_p * x_sym) / (pi_q + pi_y + 2 * pi_p)) == 0
    # Background share S_bg(n, r) = (omega^2 / pi_y) / (omega^2 / pi_y + sig2_ord * (1 - omega)^2 / pi_p)
    sig2_ord = sp.symbols("sig2_ord", positive=True)
    S_bg_sym = sp.simplify(var_common / (var_common + sig2_ord * var_idio))
    S_bg_rho_form = rho_r_sym / (rho_r_sym + sig2_ord * (1 - rho_r_sym))
    assert sp.simplify(S_bg_sym - S_bg_rho_form) == 0
    dS_bg_drho = sp.simplify(sp.diff(rho_pos / (rho_pos + sig2_ord * (1 - rho_pos)), rho_pos))
    assert sp.simplify(dS_bg_drho - sig2_ord / (rho_pos + sig2_ord * (1 - rho_pos)) ** 2) == 0
    certs["prop_D1_auction_prices"] = "VERIFIED"

    # --- Proposition D2 (Speed vs. Evidence Preemption Race: tau*(Delta, r, n)) ---
    Delta_s, lam_race = sp.symbols("Delta lam_race", positive=True)
    Pi_base_u = n_sym * (pi_y + u_w * pi_p) ** 2 / (n_sym * pi_y + u_w ** 2 * pi_p)
    Pi_pilot_u = n_sym * (pi_y + u_w * (pi_p + Delta_s)) ** 2 / (n_sym * pi_y + u_w ** 2 * (pi_p + Delta_s))
    r_base_sq = sigma_q ** 2 * Pi_base_u / (1 + sigma_q ** 2 * Pi_base_u)
    r_pilot_sq = sigma_q ** 2 * Pi_pilot_u / (1 + sigma_q ** 2 * Pi_pilot_u)
    tau_star_sym = sp.Rational(1, 2) * sp.log(r_pilot_sq / r_base_sq) / lam_race
    # Limit r -> 1 corresponds to u -> 0+: both Pi_base_u and Pi_pilot_u -> pi_y, so tau* -> 0
    assert sp.simplify(sp.limit(tau_star_sym, u_w, 0)) == 0
    assert sp.simplify(sp.diff(tau_star_sym, lam_race) + tau_star_sym / lam_race) == 0
    # Verify d(Pi_pilot_u)/d(Delta) > 0 for all n >= 1 >= 1 - r = u (write n = u + gap_nu, gap_nu >= 0)
    gap_nu = sp.symbols("gap_nu", nonnegative=True)
    dPi_pilot_dDelta = sp.factor(sp.diff(Pi_pilot_u, Delta_s).subs(n_sym, u_w + gap_nu))
    num_d2, den_d2 = sp.fraction(dPi_pilot_dDelta)
    assert all(c_val > 0 for c_val in sp.Poly(sp.expand(num_d2), gap_nu, pi_y, pi_p, Delta_s, u_w).coeffs())
    assert all(c_val > 0 for c_val in sp.Poly(sp.expand(den_d2), gap_nu, pi_y, pi_p, Delta_s, u_w).coeffs())
    certs["prop_D2_speed_race"] = "VERIFIED"

    # --- Proposition D3 (Dynamic Entrepreneurial Spawning Steady State pi_y*) ---
    delta_y_s, eta_s = sp.symbols("delta_y eta_s", positive=True)
    omega_u = pi_y / (pi_y + u_w * pi_p)
    H_spawn = sp.simplify(omega_u * Pi_base_u)
    # Exact algebraic cancellation of (pi_y + u*pi_p):
    assert sp.simplify(H_spawn - n_sym * pi_y * (pi_y + u_w * pi_p) / (n_sym * pi_y + u_w ** 2 * pi_p)) == 0
    # Interior fixed point delta_y * pi_y* = eta_s * H_spawn(pi_y*) for pi_y* > 0:
    pi_y_star_formula = u_w * pi_p * (eta_s * n_sym - delta_y_s * u_w) / (n_sym * (delta_y_s - eta_s))
    fixed_pt_residual = sp.simplify(
        delta_y_s * pi_y_star_formula - eta_s * H_spawn.subs(pi_y, pi_y_star_formula)
    )
    assert fixed_pt_residual == 0
    certs["prop_D3_dynamic_spawning"] = "VERIFIED"

    # --- Proposition D4 (Staged Real Options: Bachelier Put Abandonment Identity) ---
    mu_s, K_strike = sp.symbols("mu K_strike", real=True)
    s_vol = sp.symbols("s_vol", positive=True)
    z_put = (K_strike - mu_s) / s_vol
    phi_z = sp.exp(-z_put ** 2 / 2) / sp.sqrt(2 * sp.pi)
    Phi_z = sp.Rational(1, 2) * (1 + sp.erf(z_put / sp.sqrt(2)))
    put_val = (K_strike - mu_s) * Phi_z + s_vol * phi_z
    # Exact comparative statics: dP/dK = Phi((K - mu)/s) and dP/ds = phi((K - mu)/s) > 0
    assert sp.simplify(sp.diff(put_val, K_strike) - Phi_z) == 0
    assert sp.simplify(sp.diff(put_val, s_vol) - phi_z) == 0
    certs["prop_D4_real_options"] = "VERIFIED"

    return {
        "status": "ALL_16_EQUATIONS_12_PROOFS_AND_4_EXTENSIONS_SYMBOLICALLY_VERIFIED",
        "sympy_version": sp.__version__,
        "certificates": certs,
        "eff_pooling_gap_closed_form": str(expected_eff_gap),
        "spawning_steady_state_closed_form": str(pi_y_star_formula),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 78)
    print("SYMBOLIC PROOF VERIFICATION (SymPy): EQUATIONS (1)-(16), PROOFS & D1-D4")
    print("=" * 78)
    res = verify_all_symbolic_proofs()
    for section_key, status in res["certificates"].items():
        print(f"  [PASS] {section_key:<28} -> {status}")
    print(f"  Symbolic identity Pi_eff - Pi(n) = {res['eff_pooling_gap_closed_form']} > 0 (n >= 2)")
    print(f"  Symbolic dynamic spawning pi_y*  = {res['spawning_steady_state_closed_form']}")
    save_results_manifest({"symbolic_proofs": res})
    print("All symbolic proofs verified and persisted to outputs/replication_results.json!")


if __name__ == "__main__":
    main()
