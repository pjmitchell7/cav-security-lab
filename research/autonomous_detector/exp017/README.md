# Experiment 017: reference-protected conditional prediction

These are the qualified mathematical components and invented-data fixtures for the next predictive experiment. They are not a trained replacement detector or a completed ROAD evaluation.

The candidate combines a conditional distribution with a common fitting-only bit prior at fixed equal weights. Matching controls use no parent, one parent, two parents and independent bit predictions from the same two parents. The untouched prior is also a required control. Every conditional arm uses the same available-context mask. Missing context or a failed fit uses the reference distribution for all arms and remains explicitly unavailable.

The raw/context bridge retains original head opportunities and causal flags. Cold target values, values outside a parent's fitting range and novel joint contexts are descriptive strata, not reasons to discard observations or declare them healthy. Parent ranges come from each parent's own CAN ID in the three fitting captures. All such references are built before accessing the held-out capture.

The files are copied byte-for-byte from the qualified source. Shared coordinate, fitting and native-mass dependencies live in `../exp010`. The measured environment used CPython 3.12, NumPy 2.3.0 and SciPy 1.18.1. From the repository root, the following runs the small invented-data checks without opening a recording:

```powershell
python -B -c "import sys; sys.path[:0]=['research/autonomous_detector/exp017','research/autonomous_detector/exp010']; import numpy as np; from scipy.special import log_ndtr; import fixture_protected_probability_017_v2 as p; import fixture_protected_grouping_017_v2 as g; import fixture_protected_transport_017_v2 as t; import fixture_protected_capture_017_v3 as c; import fixture_protected_provider_017_v2 as b; print(p.run(np)); print(g.run(np)); print(t.run(np,log_ndtr=log_ndtr)); print(c.run()); print(b.run(np))"
```

The optional `protected_transport_cost_017.py` is an invented maximum-dimension observation. Its supplied final policy is not claimed to be the policy selected by its earlier inner search. Its timing is not a forecast of the real experiment or a worst-case optimizer bound.

The scientific owner must separately authenticate source files, selected rows, capture roles, whole-capture denominators and complete populations. These modules do not provide that execution authority or preserve temporal alarm geometry. The complete-query integration and real predictive comparison remain unfinished. See [the checkpoint notes](../../../docs/DETECTOR_PROTECTED_PREDICTION_2026_11_05.md) and [compact evidence](../../evidence/protected-components-20261105/summary.json).
