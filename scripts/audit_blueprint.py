"""
Adversarial numerical verification of EVERY exact inequality, constant, edge case,
and witness construction in PROOF_BLUEPRINT.md for
solveall:adaptive-minimax-nonparametric-testing.
"""

import math
import numpy as np
from scipy import stats


def sorted_lattice_a(d: int, max_count: int) -> np.ndarray:
    if d == 1:
        vals = [1]
        k = 1
        while len(vals) < max_count:
            v = 1 + k * k
            vals.extend([v, v])
            k += 1
        return np.array(vals[:max_count], dtype=np.float64)
    vol_unit = (math.pi ** (d / 2.0)) / math.gamma(d / 2.0 + 1.0)
    R = int(math.ceil((max_count / vol_unit) ** (1.0 / d))) + 3
    g = np.arange(-R, R + 1, dtype=np.int64)
    if d == 2:
        x, y = np.meshgrid(g, g, indexing="ij")
        r2 = (x * x + y * y).ravel()
    elif d == 3:
        x, y, z = np.meshgrid(g, g, g, indexing="ij")
        r2 = (x * x + y * y + z * z).ravel()
    else:
        raise ValueError("d <= 3 only")
    r2.sort()
    return 1.0 + r2[:max_count].astype(np.float64)


def audit_1_elementary():
    print("[Audit 1] Elementary inequalities (L1, Birge, Binomial sandwich)")
    # L1(a): cosh(x) <= min(exp(x^2/2), exp(|x|))
    xs = np.linspace(-10.0, 10.0, 20001)
    assert np.all(np.cosh(xs) <= np.minimum(np.exp(0.5 * xs * xs), np.exp(np.abs(xs))) + 1e-12)

    # L1(b): -0.5*log(1-2t) - t <= t^2/(1-2t) on [0, 0.5)
    ts = np.linspace(0.0, 0.4999, 20000)
    lhs = -0.5 * np.log(1.0 - 2.0 * ts) - ts
    rhs = (ts * ts) / (1.0 - 2.0 * ts)
    assert np.all(lhs <= rhs + 1e-12)

    # L1(c): exact LM optimizer identity
    for D in [1, 2, 7, 100, 10000]:
        for x in [0.0, 1e-4, 0.5, 3.0, 50.0, 1000.0]:
            r = math.sqrt(x / D)
            t = r / (1.0 + 2.0 * r)
            assert 0.0 <= t < 0.5
            val = t * (2.0 * math.sqrt(D * x) + 2.0 * x) - D * t * t / (1.0 - 2.0 * t)
            assert abs(val - x) <= 1e-10 * max(1.0, x), f"LM mismatch: {val} vs {x}"

    # Birge inequality: -0.5*log(1+u) + u/2 <= u^2/4 for u >= 0
    us = np.concatenate([np.linspace(0, 10, 10000), np.logspace(1, 5, 1000)])
    assert np.all(-0.5 * np.log1p(us) + 0.5 * us <= 0.25 * us * us + 1e-12)

    # L1(e): Binomial sandwich (M/d)^d <= C(M,d) <= (eM/d)^d and symmetric C(M+d, d)
    for M in [1, 2, 5, 20, 100]:
        for d in range(1, M + 1):
            lc = math.lgamma(M + 1) - math.lgamma(d + 1) - math.lgamma(M - d + 1)
            lb = d * math.log(M / d)
            ub = d * math.log(math.e * M / d)
            assert lb - 1e-11 <= lc <= ub + 1e-11, f"Binomial failed M={M}, d={d}"
    for M in [1, 5, 50]:
        for d in [1, 5, 50, 500]:
            lc = math.lgamma(M + d + 1) - math.lgamma(d + 1) - math.lgamma(M + 1)
            assert d * math.log((M + d) / d) - 1e-11 <= lc <= d * math.log(math.e * (M + d) / d) + 1e-11
            assert M * math.log((M + d) / M) - 1e-11 <= lc <= M * math.log(math.e * (M + d) / M) + 1e-11
    print("  ALL PASSED.")


def audit_2_kraft_Btail_d():
    print("[Audit 2] L5 tighter constants: Def(B) B_tail = d (not d+1) and kappa = 4^d")
    alpha, beta = 0.05, 0.05
    delta = math.log(1.0 + 4.0 * (1.0 - alpha - beta) ** 2)
    C0 = 1.0 / (4.0 * (1.0 - alpha - beta) ** 2)
    gamma = 1.0 + max(0.0, math.log(C0 / alpha)) / delta
    for d in [1, 2, 3, 4]:
        kappa = 4.0 ** d
        for name, B_tail in [("Def(Max)", 1.0), ("Def(B)", float(d))]:
            K_sq = (B_tail + 4.0 * (math.sqrt(kappa * gamma / 2.0) + gamma)
                    + math.sqrt(8.0 * kappa / (beta * delta)) + 32.0 / (beta * delta))
            # Check worst-case Chebyshev bound directly:
            # mu >= (K^2 - B_tail)*rho^2
            # 2*tau <= 4*(sqrt(kappa*gamma/2) + gamma)*rho^2
            # 4*sqrt(|Q|)/(sqrt(beta)*n) <= sqrt(8*kappa/(beta*delta))*rho^2
            # 32/(beta*n) <= (32/(beta*delta))*rho^2
            # Since mu >= 2*tau + 4*sqrt(|Q|)/(sqrt(beta)*n) + 32/(beta*n):
            # Chebyshev <= (4*mu/n + 2*|Q|/n^2) / (mu - tau)^2 <= 16/(n*mu) + 8*|Q|/(n^2*mu^2) <= beta/2 + beta/2 = beta
            tau_coef = 2.0 * (math.sqrt(kappa * gamma / 2.0) + gamma)
            mu_coef = K_sq - B_tail
            assert mu_coef >= 2.0 * tau_coef
            # Worst case 1/(n*rho^2) <= 1/delta, |Q|/(n^2*rho^4) <= kappa/(2*delta)
            cheb_ub = (4.0 * mu_coef / delta + 2.0 * kappa / (2.0 * delta)) / ((mu_coef - tau_coef) ** 2)
            assert cheb_ub <= beta + 1e-12, f"Cheb failed: {cheb_ub} > {beta}"
            # Also check Def(B) inner admissibility: 1 + sum_r ((1+k_r^2)^{s_r} - 1) <= 1 + d*(L^2/(d*rho^2) - 1) <= L^2/rho^2
            for ratio in [1.0, 2.5, 100.0]:  # L^2 / (d * rho^2) >= 1
                assert 1.0 + d * (ratio - 1.0) <= d * ratio + 1e-12
    print("  ALL PASSED (B_tail = d for Def(B), B_tail = 1 for Def(Max), exact sqrt(kappa*gamma/2)).")


def audit_3_lattice_and_3case_bootstrap():
    print("[Audit 3] Lattice bounds (a_D in [D^{2/d}/9, 5d D^{2/d}], doubling, 3-case bootstrap)")
    for d in [1, 2, 3]:
        D_max = 50000
        a = sorted_lattice_a(d, D_max)
        Ds = np.arange(1, D_max + 1, dtype=np.float64)
        lb = (Ds ** (2.0 / d)) / 9.0
        ub = 5.0 * d * (Ds ** (2.0 / d))
        assert np.all(a >= lb - 1e-12), f"a_D lower bound failed for d={d}"
        assert np.all(a <= ub + 1e-12), f"a_D upper bound failed for d={d}"

        # Check a_{2D} > (1 + log(2)/(2d)) * a_D whenever R_1 >= 4*d*sqrt(d)/log(2)
        R0 = 4.0 * d * math.sqrt(d) / math.log(2.0)
        checked_double = 0
        for D in range(1, D_max // 2):
            R1 = math.sqrt(a[D - 1] - 1.0)
            if R1 >= R0:
                assert a[2 * D - 1] > (1.0 + math.log(2.0) / (2.0 * d)) * a[D - 1], (
                    f"Doubling failed d={d}, D={D}: {a[2*D-1]} vs {a[D-1]}"
                )
                checked_double += 1
        print(f"  d={d}: a_D sandwich verified on D=1..{D_max}; doubling verified on {checked_double} points (R0={R0:.2f}).")

        # Check 3-case split for Case 3 ratio (a_{D0+1}/a_{D1+1})^s <= e^4 * (D0/D1)^{2s/d}
        vol_unit = (math.pi ** (d / 2.0)) / math.gamma(d / 2.0 + 1.0)
        C_d_prime = math.ceil(vol_unit * (math.sqrt(d) ** d)) + 1
        max_excess = 0.0
        case3_count = 0
        for s in [0.001, 0.05, 0.25, 0.5, 1.0, 2.0, 5.0]:
            for D0 in [100, 1000, 10000, 40000]:
                for t in [3.0, 10.0, 50.0]:
                    if not (s < d * math.log(t)):
                        continue
                    D1 = int(math.ceil(D0 * (t ** (-d / (4.0 * s + d)))))
                    if D1 >= C_d_prime * (max(1.0, s) ** d) and D1 <= D0:
                        lhs_ratio = ((a[D0] / a[D1]) ** s) / ((D0 / D1) ** (2.0 * s / d))
                        max_excess = max(max_excess, lhs_ratio)
                        assert lhs_ratio <= math.exp(4.0) + 1e-9, f"Case 3 exceeded e^4: {lhs_ratio}"
                        case3_count += 1
        print(f"  d={d}: Case 3 bound (a_{{D0+1}}/a_{{D1+1}})^s / (D0/D1)^{{2s/d}} <= e^4={math.exp(4):.2f}: "
              f"max observed = {max_excess:.4f} over {case3_count} checks.")

    # Verify Case 2 bootstrap inequality:
    # t <= log(1/a) + 2*log(3 + log2(C_d'*d^d) + (d+1)*log2(t)) => t <= T_boot
    for alpha in [0.001, 0.05, 0.2]:
        for d in [1, 2, 5, 10]:
            vol_unit = (math.pi ** (d / 2.0)) / math.gamma(d / 2.0 + 1.0)
            C_d_prime = math.ceil(vol_unit * (math.sqrt(d) ** d)) + 1
            U_d = 3.0 + math.log2(C_d_prime * (d ** d))
            T_boot = 2.0 * math.log(1.0 / alpha) + 4.0 * math.log(U_d + 2.0 * d + 2.0) + 8.0 * math.log(2.0)
            for t in np.linspace(math.e, 1e4, 5000):
                rhs = math.log(1.0 / alpha) + 2.0 * math.log(U_d + (d + 1.0) * math.log2(t))
                if t <= rhs:
                    assert t <= T_boot + 1e-10, f"Bootstrap failed: t={t} > T_boot={T_boot}"
    print("  Case 2 bootstrap verified across all (alpha, d, t).")


def audit_4_anisotropic_Ns_and_packing():
    print("[Audit 4] Anisotropic N_s(Lambda) sandwich, t_m <= (log(1/a)+d+4)*2^S, and exact packing")
    rng = np.random.default_rng(2026)

    # 4A: 2^{-d/2} Lambda^{d/(2 s_bar)} <= N_s(Lambda) <= 3^d Lambda^{d/(2 s_bar)}
    # Test 10,000 random (d, Lambda, s) including extreme anisotropy & Lambda < 2^{s_r}!
    for d in [1, 2, 3, 5, 10]:
        for _ in range(2000):
            log_Lam = rng.uniform(0.0, 20.0)
            Lam = math.exp(log_Lam)
            s = np.exp(rng.uniform(-4.0, 8.0, size=d))  # from 0.018 to 2981!
            # Compute log N_s(Lambda) exactly without overflow:
            log_N = 0.0
            for sr in s:
                log_u = log_Lam / sr
                if log_u < math.log(2.0) - 1e-12:
                    F = 1.0
                elif log_u > 60.0:
                    # 2*floor(sqrt(exp(log_u)-1)) + 1 ~ 2*exp(log_u/2)
                    log_N += math.log(2.0) + 0.5 * log_u
                    continue
                else:
                    u = math.exp(log_u)
                    F = 2.0 * math.floor(math.sqrt(max(0.0, u - 1.0))) + 1.0
                log_N += math.log(F)
            inv_sbar = float(np.mean(1.0 / s))  # 1/s_bar
            target = 0.5 * d * inv_sbar * log_Lam
            assert log_N >= target - 0.5 * d * math.log(2.0) - 1e-9, f"N_s LB failed d={d}"
            assert log_N <= target + d * math.log(3.0) + 1e-9, f"N_s UB failed d={d}"
    print("  N_s(Lambda) exact product sandwich verified across 10,000 extreme anisotropic instances.")

    # 4B: Shell-stratified t_m <= (log(1/alpha) + d + 4) * 2^S
    for alpha in [1e-6, 0.01, 0.05, 0.5]:
        for d in [1, 2, 5, 20, 100]:
            for S in range(0, 100):
                log_binom = math.lgamma(S + d) - math.lgamma(d) - math.lgamma(S + 1)
                t_m = math.log(1.0 / alpha) + math.log((S + 1.0) * (S + 2.0)) + log_binom
                rhs = (math.log(1.0 / alpha) + d + 4.0) * (2.0 ** min(S, 80))
                assert t_m <= rhs + 1e-9, f"Sub-Gaussian shell bound failed: d={d}, S={S}"
    print("  Sub-Gaussian shell-stratified bound t_m <= (log(1/alpha)+d+4)*2^S verified.")

    # 4C: Exact anisotropic algebraic packing (Theorem 8D-1) & compact-box packing!
    alpha, beta = 0.05, 0.05
    delta = math.log(1.0 + 4.0 * (1.0 - alpha - beta) ** 2)
    C_up = 4.0 * math.sqrt(math.log(1.0 / alpha)) + 4.0 * math.log(1.0 / alpha) + 4.0 / math.sqrt(beta) + 32.0 / beta
    d = 3
    U_d = C_up * (1.0 + 3.0 ** (d / 2.0))
    for norm_name, mult in [("Def(Max)", 1.0), ("Def(B)", float(d))]:
        U_tilde = mult * U_d
        tau = 10.0
        B = (U_tilde ** 1.5) * math.sqrt(tau)
        n = 1e30  # huge n so log2(n/B) is large
        L = 1.0
        M = int(math.floor((2.0 / 3.0) * math.log2(n * L * L / B)))
        assert M >= 2 * d
        # Test random m in N_{>=1}^d with sum m <= M
        checked = 0
        for _ in range(500):
            S = int(rng.integers(d, M + 1))
            cuts = sorted(rng.choice(range(1, S), size=d - 1, replace=False))
            m_vec = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, d - 1)] + [S - cuts[-1]]
            assert sum(m_vec) == S and all(x >= 1 for x in m_vec)
            # log b_m
            log_b = [math.log1p(((1 << mr) - 1) ** 2) if mr < 25 else 2.0 * mr * math.log(2.0) for mr in m_vec]
            log_P = 0.5 * sum(log_b)
            log_Lam = math.log(n * L * L / B) - 0.5 * log_P
            assert log_Lam > 0.0
            s_vec = [log_Lam / lb for lb in log_b]
            s_bar = d / sum(1.0 / sr for sr in s_vec)
            assert s_bar >= 0.5 * d - 1e-10, f"s_bar={s_bar} < d/2"
            # Check exact identity (d / (2 s_bar)) * log_Lam == log_P
            assert abs((d / (2.0 * s_bar)) * log_Lam - log_P) <= 1e-10 * max(1.0, log_P)
            # Check rho^2 * max w <= L^2 (log-space)
            log_rho2 = (math.log(U_d) + (2.0 * s_bar / (4.0 * s_bar + d)) * math.log(tau)
                        + (2.0 * d / (4.0 * s_bar + d)) * math.log(L)
                        - (4.0 * s_bar / (4.0 * s_bar + d)) * math.log(n))
            log_max_w = log_Lam + (0.0 if norm_name == "Def(Max)" else math.log(d))
            assert log_rho2 + log_max_w <= 2.0 * math.log(L) + 1e-9, f"Admissibility failed!"
            # Check Kraft exponent <= (U_d^2 * U_tilde / 2) * tau
            log_u = 2.0 * math.log(n) + 2.0 * log_rho2 - math.log(2.0) - S * math.log(2.0)
            log_u_ub = math.log(0.5 * U_d * U_d * U_tilde * tau)
            assert log_u <= log_u_ub + 1e-9, f"Kraft exp failed: {log_u} > {log_u_ub}"
            checked += 1
        print(f"  Anisotropic packing ({norm_name}, d={d}, M={M}): {checked}/500 exact checks PASSED.")

    # 4D: Compact-box anisotropic packing landing strictly inside prod [s_{r,-}, s_{r,+}]!
    s_lo = [0.4, 1.0, 2.5]
    s_hi = [0.8, 2.0, 5.0]
    d = len(s_lo)
    L0 = 5000.0  # log2(n L^2 / B)
    delta0 = min(0.25 * min(1.0 - s_lo[r] / s_hi[r] for r in range(d)), 1.0 / math.log(L0))
    s_tilde = [(1.0 - delta0) * s_hi[r] for r in range(d)]
    s_bar0 = d / sum(1.0 / x for x in s_tilde)
    alpha0 = 4.0 * s_bar0 / (4.0 * s_bar0 + d)
    eps0 = alpha0 * delta0 / 8.0
    mu = [(alpha0 / (2.0 * s_tilde[r])) * L0 for r in range(d)]
    intervals = [(math.ceil((1.0 - eps0) * mu[r]), math.floor((1.0 + eps0) * mu[r])) for r in range(d)]
    box_size = math.prod(max(0, hi - lo + 1) for lo, hi in intervals)
    assert box_size > 100
    for _ in range(500):
        m_vec = [int(rng.integers(lo, hi + 1)) for lo, hi in intervals]
        # log2 b_{m_r} = 2 m_r + log2(1 - 2*2^{-m_r} + 2*4^{-m_r}) in [2 m_r - 2, 2 m_r]
        log2_b = [2.0 * mr + (math.log2(1.0 - 2.0 * (2.0 ** -mr) + 2.0 * (4.0 ** -mr)) if mr < 40 else 0.0) for mr in m_vec]
        log2_P = 0.5 * sum(log2_b)
        log2_Lam = L0 - 0.5 * log2_P
        s_vec = [log2_Lam / lb for lb in log2_b]
        for r in range(d):
            assert s_lo[r] < s_vec[r] < s_hi[r], f"Compact box miss at r={r}: {s_vec[r]} not in ({s_lo[r]}, {s_hi[r]})"
    print(f"  Compact-box packing verified strictly inside prod[s_-, s_+] (box_size={box_size:,}, 500/500 checks PASSED).")

    # 4E: Growing-d unconditional lower bound across Regimes I, II, III (up to d = 10^20!)
    nL2 = 2.0 ** 200  # M_1 = 200, M_0 = 400
    M1 = 200
    M0 = 400
    C0 = 1.0 / (4.0 * (1.0 - alpha - beta) ** 2)
    cap_t = nL2 / (8.0 * M0 * M0)
    for d_g in [1, 5, 50, 200, 400, 2000, 10**6, 10**20]:
        # log C(M1 + d_g, M1) and log C(M0 + d_g - 1, M0)
        log_c_lb = math.lgamma(M1 + d_g + 1.0) - math.lgamma(d_g + 1.0) - math.lgamma(M1 + 1.0)
        log_c_ub = math.lgamma(M0 + d_g) - math.lgamma(d_g) - math.lgamma(M0 + 1.0)
        # Note for huge d_g, lgamma(M+d) - lgamma(d) loses precision in float64; compute exact sum_{j=1}^M log((d+j)/j)!
        if d_g > 10**8:
            log_c_lb = sum(math.log((d_g + j) / j) for j in range(1, M1 + 1))
            log_c_ub = sum(math.log((d_g + j - 1) / j) for j in range(1, M0 + 1))
        lb_t = min(cap_t, log_c_lb - math.log(C0))
        ub_t = math.log((M0 + 1.0) * (M0 + 2.0) / alpha) + log_c_ub
        ratio = ub_t / lb_t
        assert 1.0 <= ratio <= 4.0, f"Growing-d ratio out of [1, 4]: d={d_g}, ratio={ratio}"
    print("  Growing-d Regimes I, II, III verified (UB/LB ratio in [1, 4] up to d = 10^20!).")


if __name__ == "__main__":
    audit_1_elementary()
    audit_2_kraft_Btail_d()
    audit_3_lattice_and_3case_bootstrap()
    audit_4_anisotropic_Ns_and_packing()
    print("\nALL BLUEPRINT AUDITS PASSED WITH ZERO FAILURES.")
