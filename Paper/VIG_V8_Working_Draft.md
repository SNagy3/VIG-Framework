# Verum Interior Gauge: critical interior growth and turning-family asymptotics
Stephen L. Nagy | VIG v2 Alpha.1 | internal review draft

## Abstract
We generalize the original VIG formalism to stationary spherical EF metrics with independent radial cross coefficient and areal radius, and distinguish restricted stationary tube growth from global horizon-anchored maximal volume. For a single nondegenerate maximum of W=-16π²A R⁴, the outer turning family has logarithmically divergent advanced-time and volume intervals with ratio tending to the critical rate. A degenerate maximum of order 2m instead produces a power law for m>1. The corrected Simpson–Visser geometry at u=1.5 is an explicit quartic example. The published Hayward and Bardeen comparative ordering is strengthened to an exact inequality in the stated parameter convention, with extremal rate ratio sqrt(2/3). A generalized fold argument gives square-root rate suppression for a collapsing nondegenerate trapped channel at finite nonzero areal radius. Numerical verification uses regularized quadrature, separately defined high-precision metrics and independently optimized objectives. Rotating, dynamic, thermodynamic and quantum investigations are distinguished from the classical results.

## 1. Definitions and proofs
See docs/V2_THEOREMS.md for the full derivations, hypotheses, normalization and branch distinctions. These proofs are internal candidates, not independent peer review. In particular, Ccrit is a restricted stationary tube rate and a limit of the specified radial branch, not a proof of the global physical collapse boundary problem.

## 2. Numerical methods
The v2 solver regenerates stationary objective maxima from metric definitions. A bounded optimizer checks the critical-root solution and mpmath independently replicates selected roots. The outer turning-point integral uses r=r_t+(r_+-r_t)s², and computes Q by integrating the objective derivative to avoid cancellation. The horizon is included without a fixed epsilon cutoff. Gauss-node refinement and separate high-precision adaptive quadrature are compared. No fixed sample proves uniform convergence. Legacy v1 source and all data remain unchanged.

## 3. Experiments
The full workflow generates static and refined atlases, 62 legacy comparisons, extremal exponent and series tables, near-critical turning families, precision cross-checks, rotating trial grids, thermodynamic summaries, and figure/data hashes. Insert actual results only after verifying completed reports. Model parameters are convention-dependent; compact core parameter is a matching radius and its cap is not extremality. Simpson–Visser uses the positive radial half-domain and a possible throat maximum. RN is a singular charged control.

## 4. Rotating and nonstationary extensions
See docs/V2_RESEARCH_TRACKS.md. Finite even Legendre trial profiles are optimized and compared across resolutions; no uniform stability or global maximality claim. Vaidya prescribed tubes illustrate the dependence on mass evolution, not a solution of the maximal-surface evolution problem. Area entropy and Killing temperature are distinct from thermodynamic volume. The Universal Clock is retained solely as a conjectural quantum track. Algebraic constancy of its invariant is not empirical support.

## 5. Prior work and limitations
Christodoulou and Rovelli, PRD 91 064046 (2015), define the large-interior volume; Wang, Guo and Wang, PRD 97 024039 (2018), extend regular black hole volume calculations. Maurya, Gutti and Nigam, PRD 109 124061 (2024), analyze rotating maximal hypersurfaces. Christodoulou and De Lorenzo, PRD 94 104002 (2016), study evaporating interiors. Iliesiu, Mezei and Sárosi, JHEP 07 073 (2022), derive late-time saturation in specific 2D models. A systematic prior-art review and external verification remain required. No priority claim or four-dimensional quantum saturation theorem.
