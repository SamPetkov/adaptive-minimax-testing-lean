# Lean 4 formalization and scripts for adaptive minimax testing over noncompact and anisotropic Sobolev classes

Companion repository for the preprint *Two-Sided Non-Asymptotic Kraft Duality and Adaptive Minimax
Testing over Noncompact and Anisotropic Sobolev Classes* (Samuil Petkov).

## Contents

| File | What it is |
|---|---|
| `Proof.lean` | Self-contained Lean 4 formalization (18,559 lines). SHA-256 `e96393b9f3e46897aa3f9ae6a4d20599f3f004d6e13b8fbf3d27854f7860f84b`, as cited in the paper. |
| `CheckAxioms.lean` | Prints the axioms used by the main theorem. |
| `scripts/audit_blueprint.py`, `scripts/verify_ce.py`, `scripts/scout.py` | Python scripts (NumPy; SciPy for `audit_blueprint.py` and `verify_ce.py`) for the numerical checks and observations mentioned in Remarks 2.1 and 5.2 and Section 7 of the paper (not formally verified). |
| `lakefile.toml`, `lake-manifest.json`, `lean-toolchain` | Lean 4.27.0 with Mathlib `v4.27.0` (commit `a3a10db0e9d66acbebf76c5e6a135066525ac900`). |

## Main theorem

`SolveAll.AdaptiveMinimaxNonparametricTesting` is the conjunction of 18 statements, which are
Theorems 1.4–1.8 of the paper (Table 2 of the paper maps them to the constituent Lean theorems). All
are stated in the Gaussian sequence model with independent `N(θ_i, 1/n)` coordinates:

- Theorem 1.4: structural results for a baseline `θ₀` (shifted/centred equivalence, exit of
  non-constant and exterior constant baselines, tangent collapse at boundary constants, interior
  constant inclusions, trivial error levels `α + β ≥ 1`, and a lower bound for the naive anisotropic
  weight);
- Theorem 1.5: two-sided non-adaptive minimax radius bounds for monotone ellipsoids and for the two
  canonical anisotropic Sobolev weights;
- Theorem 1.6: a two-sided Kraft duality (necessity at radius `ρ`, sufficiency at radius `K ρ`);
- Theorem 1.7: adaptive upper and lower bounds on the noncompact smoothness set `(0, ∞)`
  (centred alternative);
- Theorem 1.8: anisotropic adaptive upper and lower bounds for fixed dimension `d`, and bounds on a
  Kraft-threshold budget for growing `d`.

Not formalized: the reduction from the white-noise model to the sequence model (Section 1.1), the
prose consequences listed in Section 1.3 of the paper (including the non-existence of a
pointwise-minimal penalty), Lemmas 3.1–3.4 and 5.1 as stated in the paper, and the numerical
Remarks 2.1 and 5.2.

The file builds its own elementary foundations (power-series `rexp`/`rlog`/`rpow`, Riemann
integration, a Borel σ-algebra on ℝ, σ-additive probability measures, a dyadic layer-cake integral,
a coin-flip measure and the infinite Gaussian product measure) instead of importing Mathlib's
measure-theory and probability libraries. Its conventions `rlog y = 0` for `y ≤ 0` and
`rpow a s = 0` for `a ≤ 0` differ from Mathlib's; the paper (Section 7) explains how these objects
correspond to the standard ones.

## Checking

```
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

Expected axiom output: `[propext, Classical.choice, Quot.sound]`. The file contains no `sorry`,
`admit`, `axiom`, `native_decide`, `implemented_by` or `extern`.

## AI use

The formalization, scripts and paper were produced by Google Gemini 4 Neon (via Google Antigravity
agents) under the author's direction; Anthropic Claude was used for read-only audits and for
applying the resulting corrections. See the AI-use statement in the paper.
