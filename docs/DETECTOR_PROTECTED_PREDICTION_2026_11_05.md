# A controlled predictive test after the support failures

The previous support diagnostics did not produce a usable detector. Even accepting new combinations of familiar parent bits left too many normal windows unresolved. Separately, the earlier Gaussian predictor could assign very large errors to legitimate values, including without any context. Adding another input alone would leave that confidence problem untouched.

The next candidate therefore changes two things in a controlled comparison: it tests two selected inputs together, and it protects each conditional probability with the same fitting-only reference distribution. The weights are fixed at one half each. A no-input model, a one-input model, a same-input bit model and the untouched reference remain separate controls. Beating only the older unprotected Gaussian would not establish a useful result.

The proposed fitting comparison rotates four original fitting captures. For each outer capture, model fitting and input selection use only the other three captures. Inner selection uses all selected target-present observations and fixed capture-wide bit denominators. The outer comparison retains the complete raw head populations, including unavailable context, cold outputs and shifted input values. No attack labels or test-selected thresholds enter this prerequisite experiment.

The implementation components have now passed bounded invented-data qualifications:

| Qualification | Elapsed seconds | CPU seconds | Peak working memory |
|---|---:|---:|---:|
| Fitting, grouping and one maximum-dimension observation | 18.61 | 15.70 | 133.46 MiB |
| Capture/class arithmetic and rounding cases | 1.23 | 1.19 | 26.18 MiB |
| Raw/context bridge, byte and both word orientations | 5.45 | 5.27 | 42.46 MiB |

The bridge checks include an independent scalar causal-history calculation, missing and stale context, odd payload lengths, 16-bit endpoints, the full 65,536-value cold-code alphabet and the largest packed two-word token. The capture arithmetic checks cover empty groups and ambiguous floating-point comparisons so a numerical boundary cannot become a favorable acceptance decision.

These checks establish component behavior only. No actual ROAD prediction result, new recall or new F1 is available for this candidate. The component timing excludes real source authentication and does not bound value-dependent optimizer convergence or full-capture processing. Saved execution metadata and source closure were independently reviewed; the runtime manifests were checked and hashed, with no claim of an independent numerical replay.

The remaining work is complete-query integration, bounded evidence storage and the real capture-disjoint predictive comparison. A candidate must beat the reference and all matched controls on the predeclared full, cold-output and shifted-input comparisons before it can justify a later detector evaluation. A failed prerequisite closes this candidate. It does not change the populations, relax the overall 70% recall/F1 targets or turn unsupported traffic into normal traffic.

[Qualified source and fixtures](../research/autonomous_detector/exp017/README.md) and [compact evidence with exact hashes](../research/evidence/protected-components-20261105/summary.json) preserve this checkpoint. Earlier experiments and their results remain intact.
