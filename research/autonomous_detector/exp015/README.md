# Experiment 015: fixed-tree support census

This diagnostic counts active child/parent routes for every original fitting capture, frozen tree state, child byte and parent value. It checks whether sampling lost states already present in the complete fitting recordings. It computes no likelihoods or detector scores.

The scientific kernel and its parser dependency are copied byte-for-byte from the measured source; `summary.json` records their SHA256 values. NumPy is injected by the caller. The measured runtime used CPython3.12 and NumPy2.3. The ordinary invented fixture needs NumPy and no real model or dataset:

```powershell
python -B -c "import numpy as np; from fixture_parent_support_census_015 import run; print(run(np))"
```

Run that command from this directory. The fixture covers scalar-versus-vector counts, selected/global order, missing-marginal versus missing-parent causes, unknown IDs, complete window OR, and gap validity. The large ordering test is an abstract membership oracle, not a physical two-ID raw fixture. The helper includes strict NPY parsing reused by the kernel; its separate calibration verification entry point is not part of this experiment.

Real data callers must authenticate the original seven training captures, row manifest, model topology, whole-source hashes and fixed calibration/clean roles. Fit counters must be sealed before lookup. The code does not grant execution or classify traffic healthy.

[Completed result](../../../docs/DETECTOR_PARENT_SUPPORT_2026_11_05.md): only398 clean windows recover, so the fixed-tree full-count rescue is closed. No new model, attack score, or goal attainment is claimed.
