"""
Fast-Triage Computational Probe for SolveAll:
Adaptive Minimax Nonparametric Hypothesis Testing (Noncompact / Anisotropic Smoothness)

Verifies analytically and numerically:
1. Baseline f_0 subtlety: non-constant f_0 exits W_2^s(L) for large s.
2. Exact non-adaptive minimax radius matching across ALL s in (0, inf) (1e-3 to 1e3)
   without any s-dependent constants.
3. Noncompact S = (0, inf) isotropic adaptation:
   - Weighted infinite-horizon dyadic test vs uniform Bonferroni.
   - Uniformly bounded ratio over all s in (0, inf), peaking at O((log log n)^{1/4})
     and collapsing to O(1) as s -> 0+ and as s >= log n.
4. Exact Kraft-type duality between Bonferroni upper bound and disjoint-shell
   Ingster chi-square lower bound in both sub-Gaussian and sub-exponential regimes,
   plus empirical Monte Carlo check of Type I / Type II errors.
5. Anisotropic Sobolev W_2^s(L) on T^d:
   - Exact bijection of disjoint dyadic rectangles R_m (sum m_r < 2 log2(n L^2))
     to smoothness vectors s_m in (0, inf)^d.
   - Sharp log N_blocks ~ d log log n multiplier and growing-d transition.
"""

import math
import time
import numpy as np


def sorted_lattice_a(d: int, max_count: int) -> np.ndarray:
    """Return first max_count sorted values of a_k = 1 + ||k||_2^2 for k in Z^d."""
    if d == 1:
        vals = [1]
        k = 1
        while len(vals) < max_count:
            v = 1 + k * k
            vals.append(v)
            vals.append(v)
            k += 1
        return np.array(vals[:max_count], dtype=np.float64)
    # For d >= 2, enumerate integer lattice points in ball of radius R
    # Vol(B_R) = pi^(d/2)/Gamma(d/2+1) * R^d
    vol_unit = (math.pi ** (d / 2.0)) / math.gamma(d / 2.0 + 1.0)
    R = int(math.ceil((max_count / vol_unit) ** (1.0 / d))) + 3
    grids = [np.arange(-R, R + 1, dtype=np.int64) for _ in range(d)]
    if d == 2:
        x, y = np.meshgrid(grids[0], grids[1], indexing="ij")
        r2 = (x * x + y * y).ravel()
    elif d == 3:
        x, y, z = np.meshgrid(grids[0], grids[1], grids[2], indexing="ij")
        r2 = (x * x + y * y + z * z).ravel()
    else:
        raise ValueError("d > 3 not needed for explicit lattice enumeration")
    r2.sort()
    return 1.0 + r2[:max_count].astype(np.float64)


def check_f0_exit():
    print("=" * 72)
    print("1. BASELINE f_0 SUBTLETY CHECK (f in W_2^s(L) vs f - f_0 in W_2^s(L))")
    print("=" * 72)
    # Suppose d=1, L=2, f_0(x) = sqrt(2)*cos(2*pi*x) => theta_{k=1} = 1, a_k = 1 + 1^2 = 2
    L = 2.0
    theta_1 = 1.0
    a_k = 2.0
    s_crit = math.log(L * L / (theta_1 * theta_1)) / math.log(a_k)
    print(f"Example: d=1, L={L}, f_0 has single mode k=1 with |theta_1|={theta_1}, a_1={a_k}.")
    print(f"f_0 in W_2^s(L) iff a_1^s * |theta_1|^2 <= L^2 iff s <= s_crit = {s_crit:.4f}.")
    for s in [1.0, 2.0, 3.0, 5.0, 10.0]:
        # Nearest f in W_2^s(L) to f_0 minimizes (t - theta_1)^2 s.t. a_k^s * t^2 <= L^2
        max_t = L / (a_k ** (s / 2.0))
        dist = max(0.0, theta_1 - max_t)
        print(f"  s = {s:5.1f}: max admissible |theta_1| = {max_t:.6f}, dist_L2(f_0, W_2^s(L)) = {dist:.6f}")
    print("Conclusion: For ANY non-constant f_0, f_0 exits W_2^s(L) for s > s_crit,")
    print("giving dist_L2(f_0, W_2^s(L)) > 0 and rho_n^*(s) = 0 for large n.")
    print("Thus noncompact S=(0,inf) requires f_0 constant with |f_0| < L (e.g. f_0=0)")
    print("or the shifted constraint f - f_0 in W_2^s(L).\n")


def check_nonadaptive_uniformity():
    print("=" * 72)
    print("2. EXACT NON-ADAPTIVE UPPER/LOWER RATIO ACROSS ALL s in [1e-3, 1e3]")
    print("=" * 72)
    L = 1.0
    n = 200.0  # (n L^2)^2 = 40000 < D_max = 50000 so NO cutoff truncation!
    for d in [1, 2]:
        D_max = 50000
        a = sorted_lattice_a(d, D_max + 2)  # 0-indexed: a[j-1] = a_j
        Ds = np.arange(1, D_max + 1, dtype=np.float64)
        s_grid = [1e-3, 1e-2, 5e-2, 0.2, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0, 200.0, 1000.0]
        max_ratio = 0.0
        max_dyadic_ratio = 0.0
        dyadic_Ds = np.array([2 ** m for m in range(0, int(math.floor(math.log2(D_max))) + 1)], dtype=np.int64)
        print(f"Dimension d={d}, n={n:.0f}, L={L}, D_max={D_max} > (n L^2)^2={int((n*L*L)**2)}:")
        print(f"  {'s':>8} | {'D_opt':>7} | {'UB_sq':>11} | {'LB_sq':>11} | {'UB/LB':>7} | {'DyadUB/LB':>9}")
        for s in s_grid:
            log_a_D = s * np.log(a[:D_max])
            log_a_D1 = s * np.log(a[1:D_max + 1])
            bias_D = np.where(log_a_D > 700, 0.0, L * L * np.exp(-log_a_D))
            bias_D1 = np.where(log_a_D1 > 700, 0.0, L * L * np.exp(-log_a_D1))
            var_D = np.sqrt(Ds) / n
            ub_arr = np.minimum(bias_D1 + var_D, L * L)
            lb_arr = np.minimum(bias_D, var_D)
            idx_ub = int(np.argmin(ub_arr))
            ub_sq = float(ub_arr[idx_ub])
            lb_sq = float(np.max(lb_arr))
            dyad_ub_sq = float(np.min(ub_arr[dyadic_Ds - 1]))
            ratio = ub_sq / lb_sq
            dratio = dyad_ub_sq / lb_sq
            max_ratio = max(max_ratio, ratio)
            max_dyadic_ratio = max(max_dyadic_ratio, dratio)
            print(f"  {s:8.3g} | {idx_ub + 1:7d} | {ub_sq:11.3e} | {lb_sq:11.3e} | {ratio:7.4f} | {dratio:9.4f}")
        print(f"  => Max UB_sq/LB_sq = {max_ratio:.4f} (bound <= 1+sqrt(2)={1+math.sqrt(2):.4f}); Max Dyadic UB_sq/LB_sq = {max_dyadic_ratio:.4f}\n")


def check_noncompact_adaptation():
    print("=" * 72)
    print("3. NONCOMPACT S = (0, inf): WEIGHTED DYADIC vs UNIFORM BONFERRONI")
    print("=" * 72)
    # Use analytic continuum proxy a_j = (1 + j^(2/d)) for large n up to 1e12
    alpha = 0.05
    L = 1.0
    d = 1
    for n in [1e4, 1e8, 1e16]:
        M_max = int(math.ceil(2.0 * math.log2(n * L * L))) + 2
        ms = np.arange(0, M_max + 1)
        Ds = 2.0 ** ms
        # Lattice a_{D+1} for d=1: a_{2k} = a_{2k+1} = 1 + k^2, so a_{D+1} = 1 + ((D+1)//2)^2
        a_D1 = 1.0 + np.floor((Ds + 1.0) / 2.0) ** 2
        a_D = 1.0 + np.floor(Ds / 2.0) ** 2

        # Weights:
        # 1) Weighted infinite-horizon: alpha_m = 6*alpha / (pi^2 * (m+1)^2)
        t_weighted = np.log((math.pi ** 2 / (6.0 * alpha)) * ((ms + 1.0) ** 2))
        # 2) Uniform Bonferroni over 0..M_max: alpha_m = alpha / (M_max + 1)
        t_uniform = np.full_like(t_weighted, math.log((M_max + 1.0) / alpha))
        # 3) Oracle (non-adaptive): t = log(1/alpha)
        t_oracle = math.log(1.0 / alpha)

        lln = math.log(math.log(n))
        print(f"n = {n:.0e}, log(log(n)) = {lln:.4f}, (log log n)^(1/4) = {lln**0.25:.4f}, sqrt(log log n) = {lln**0.5:.4f}")
        print(f"  {'s':>8} | {'m*_ad':>5} | {'c_weighted':>10} | {'c_uniform':>10} | {'(lln)^(s/(4s+1))':>16}")
        s_list = [0.02, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]
        max_cw = 0.0
        max_cu = 0.0
        for s in s_list:
            log_a1 = s * np.log(a_D1)
            bias = np.where(log_a1 > 700, 0.0, L * L * np.exp(-log_a1))
            # Laurent-Massart threshold term: (2/n)*(sqrt(D*t) + t)
            pen_w = (2.0 / n) * (np.sqrt(Ds * t_weighted) + t_weighted)
            pen_u = (2.0 / n) * (np.sqrt(Ds * t_uniform) + t_uniform)
            pen_o = (2.0 / n) * (np.sqrt(Ds * t_oracle) + t_oracle)

            rad_w = math.sqrt(min(L * L, float(np.min(bias + pen_w))))
            rad_u = math.sqrt(min(L * L, float(np.min(bias + pen_u))))
            rad_o = math.sqrt(min(L * L, float(np.min(bias + pen_o))))
            m_star = int(np.argmin(bias + pen_w))
            cw = rad_w / rad_o
            cu = rad_u / rad_o
            max_cw = max(max_cw, cw)
            max_cu = max(max_cu, cu)
            theory = lln ** (s / (4.0 * s + d))
            print(f"  {s:8.2f} | {m_star:5d} | {cw:10.4f} | {cu:10.4f} | {theory:16.4f}")
        print(f"  => Peak ratio over s: weighted={max_cw:.4f}, uniform={max_cu:.4f} (note uniform degrades at large s!)\n")


def check_kraft_duality_and_mc():
    print("=" * 72)
    print("4. KRAFT DUALITY CHECK & EMPIRICAL MONTE CARLO TEST VERIFICATION")
    print("=" * 72)
    # (a) Exact vs upper-bound chi^2 divergence on disjoint dyadic shells B_m
    # B_0 = {1} (K_0=1), B_m = {2^{m-1}+1..2^m} (K_m = 2^{m-1} for m>=1)
    n = 1e4
    print("Exact cosh(n*rho^2/K)^K - 1 vs exp(min(n^2*rho^4/(2K), n*rho^2)) - 1:")
    for m, t_target in [(0, 2.0), (0, 8.0), (1, 3.0), (5, 3.0), (10, 4.0), (14, 5.0)]:
        K = 1 if m == 0 else (2 ** (m - 1))
        # Choose rho^2 solving min(n^2 rho^4/(2K), n rho^2) = t_target
        # If t_target <= 2K, first branch gives rho^2 = sqrt(2K t_target)/n
        # If t_target > 2K, second branch gives rho^2 = t_target/n
        if t_target <= 2.0 * K:
            rho2 = math.sqrt(2.0 * K * t_target) / n
            regime = "sub-Gaussian"
        else:
            rho2 = t_target / n
            regime = "sub-Exponential"
        x = n * rho2 / K
        # log(cosh(x)) = |x| + log(1 + exp(-2|x|)) - log(2)
        log_cosh = abs(x) + math.log1p(math.exp(-2.0 * abs(x))) - math.log(2.0)
        exact_log_E = K * log_cosh
        ub_log_E = min((n * n * rho2 * rho2) / (2.0 * K), n * rho2)
        print(f"  m={m:2d}, K={K:5d} ({regime:15s}): K*log cosh(x) = {exact_log_E:7.4f} <= {ub_log_E:7.4f} (ratio={exact_log_E/ub_log_E:.4f})")

    # (b) Empirical Monte Carlo of the weighted infinite-horizon dyadic chi^2 test
    rng = np.random.default_rng(2026)
    n_mc = 2000
    n_sample = 1000.0
    alpha = 0.05
    L = 1.0
    M = 12  # D up to 2^12 = 4096 (enough for n=1000, L=1 where D_max ~ 2^12 for s>=0.25)
    ms = np.arange(0, M + 1)
    Ds = (2 ** ms).astype(int)
    D_tot = int(Ds[-1])
    t_m = np.log((math.pi ** 2 / (6.0 * alpha)) * ((ms + 1.0) ** 2))
    taus = (2.0 / n_sample) * (np.sqrt(Ds * t_m) + t_m)
    a = sorted_lattice_a(1, D_tot + 2)

    # Simulate H_0
    Z = rng.standard_normal((n_mc, D_tot))
    Y0_sq = (Z ** 2) / n_sample
    cumsum0 = np.cumsum(Y0_sq, axis=1)
    T0 = cumsum0[:, Ds - 1] - Ds / n_sample
    type1 = float(np.mean(np.any(T0 > taus[None, :], axis=1)))
    print(f"\nMonte Carlo (d=1, n={int(n_sample)}, L={L}, alpha={alpha}, trials={n_mc}):")
    print(f"  Empirical Type I error under H_0: {type1:.4f} (nominal <= {alpha})")

    # Simulate adversarial H_1 (signal concentrated at the worst frequency block for each s)
    for s in [0.25, 0.5, 1.0, 2.0, 5.0, 25.0]:
        # Compute theoretical adaptive upper radius
        bias = L * L * (a[Ds] ** (-s))
        # Using C=2.2 safety factor for beta<=0.05
        idx = int(np.argmin(bias + 2.2 * taus))
        rho_sq = min(L * L, float(bias[idx] + 2.5 * taus[idx]))
        # Place Rademacher alternative on worst block D_alt where a_{D_alt}^s * rho_sq <= L^2
        valid = np.where((a[:D_tot] ** s) * rho_sq <= L * L)[0]
        D_alt = int(valid[-1]) + 1 if len(valid) > 0 else 1
        theta = np.zeros(D_tot)
        theta[:D_alt] = math.sqrt(rho_sq / D_alt)
        # Verify membership in W_2^s(L)
        sob_norm2 = float(np.sum((a[:D_tot] ** s) * (theta ** 2)))
        Y1 = theta[None, :] + Z / math.sqrt(n_sample)
        cumsum1 = np.cumsum(Y1 ** 2, axis=1)
        T1 = cumsum1[:, Ds - 1] - Ds / n_sample
        type2 = float(np.mean(~np.any(T1 > taus[None, :], axis=1)))
        print(f"  s={s:5.2f}: D_alt={D_alt:4d}, ||theta||_W2s^2={sob_norm2:.4f}<=1, rho={math.sqrt(rho_sq):.4f}, Type II={type2:.4f}")
    print()


def check_anisotropic_packing():
    print("=" * 72)
    print("5. ANISOTROPIC SOBOLEV W_2^s(L) ON T^d: DISJOINT BLOCK PACKING & SCALING")
    print("=" * 72)
    L = 1.0
    # Verify exact bijection: for any m = (m_1, ..., m_d) in N_{>=1}^d with S = sum m_r < 2 log2(n L^2),
    # s_r = (log2(n L^2) - S/2) / (2 m_r) has exact D*(s) = 2^S and N_r*(s) = 2^{m_r}.
    n_test = 1e6
    log2_nL2 = math.log2(n_test * L * L)
    max_err = 0.0
    count_checked = 0
    for d in [2, 3]:
        M = int(math.floor(2.0 * log2_nL2)) - 1
        # Sample tuples (m_1, ..., m_d) >= 1 with sum <= M
        if d == 2:
            tuples = [(m1, m2) for m1 in range(1, M) for m2 in range(1, M - m1 + 1)]
        else:
            tuples = [(m1, m2, m3) for m1 in range(1, M) for m2 in range(1, M - m1) for m3 in range(1, M - m1 - m2 + 1)]
        for tup in tuples[:500]:
            S = sum(tup)
            log2_Lam = log2_nL2 - 0.5 * S
            s_vec = [log2_Lam / (2.0 * mr) for mr in tup]
            inv_sbar = sum(1.0 / sr for sr in s_vec) / d
            sbar = 1.0 / inv_sbar
            log2_Dstar = (2.0 * d / (4.0 * sbar + d)) * log2_nL2
            log2_Nstars = [((2.0 * sbar / sr) / (4.0 * sbar + d)) * log2_nL2 for sr in s_vec]
            err = abs(log2_Dstar - S) + max(abs(a - b) for a, b in zip(log2_Nstars, tup))
            max_err = max(max_err, err)
            count_checked += 1
        comb_exact = math.comb(M, d)
        assert len(tuples) == comb_exact
        print(f"  d={d}, n=1e6: exact disjoint block count = C({M},{d}) = {comb_exact}, bijection max_err = {max_err:.2e}")

    print("\nScaling of log(N_blocks) / log(log(n)) for fixed d as n -> inf:")
    print(f"  {'n':>8} | {'d=1':>8} | {'d=2':>8} | {'d=3':>8} | {'d=5':>8}")
    for exp_n in [6, 12, 24, 50, 100, 300]:
        # log2(n) = exp_n * log2(10), log(n) = exp_n * log(10)
        log2_n = exp_n * math.log2(10.0)
        M = int(math.floor(2.0 * log2_n)) - 1
        lln = math.log(exp_n * math.log(10.0))
        ratios = []
        for d in [1, 2, 3, 5]:
            log_C = math.lgamma(M + 1) - math.lgamma(d + 1) - math.lgamma(M - d + 1)
            ratios.append(log_C / lln)
        print(f"  1e{exp_n:<6d} | {ratios[0]:8.4f} | {ratios[1]:8.4f} | {ratios[2]:8.4f} | {ratios[3]:8.4f}")

    print("\nGrowing-dimension phase transition (d = d_n vs M = floor(2 log2 n)):")
    log2_n = 1000.0  # n = 2^1000
    M = 1999
    lln = math.log(log2_n * math.log(2.0))
    print(f"  Fix n = 2^1000 (M={M}, log log n = {lln:.4f}):")
    for d in [1, 2, 5, 20, 100, 500, 1000]:
        log_C = math.lgamma(M + 1) - math.lgamma(d + 1) - math.lgamma(M - d + 1)
        approx = d * math.log(math.e * M / d) if d < M else 0.0
        print(f"    d={d:4d}: log C(M,d) = {log_C:9.3f} | d*log(eM/d) = {approx:9.3f} | ratio to log log n = {log_C/lln:7.2f}")


if __name__ == "__main__":
    t0 = time.time()
    check_f0_exit()
    check_nonadaptive_uniformity()
    check_noncompact_adaptation()
    check_kraft_duality_and_mc()
    check_anisotropic_packing()
    print(f"\nTotal runtime: {time.time() - t0:.2f}s")
