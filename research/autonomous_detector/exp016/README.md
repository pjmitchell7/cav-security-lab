# Experiment016: parent-input support resolution

This diagnostic projects sealed parent-byte histograms to individual-bit and pair-state counts, then attributes whole-capture unresolved windows. It computes no model likelihood, learns no weights and changes no alarm policy.

The kernel and fixture are copied byte-for-byte from the measured source. Their two shared dependencies live in `../exp015`. From the repository root, run the invented-data fixture with an installed NumPy:

```powershell
python -B -c "import sys; sys.path[:0]=['research/autonomous_detector/exp016','research/autonomous_detector/exp015']; import numpy as np; from fixture_parent_input_resolution_016 import run; print(run(np))"
```

The measured environment used CPython3.12 and NumPy2.3. The fixture needs no real recording or model. It checks exhaustive byte-code classification, bit/pair count conservation, physical-bit reconciliation, window geometry, nullable fixed-cause witnesses and rejected mutations.

Real-data callers must separately authenticate the original counts, topology, source hashes, roles and complete populations. Root-unused parents must remain neutral; unknown-ID witnesses cannot invent a child or parent coordinate. Positive empirical support is distinct from predictive competence.

The published files are the scientific kernel and ordinary fixture. Private execution guards and the independently run saved/raw audit are not presented as a portable dataset runner. [Results and limits](../../../docs/DETECTOR_INPUT_SUPPORT_2026_11_05.md) and the compact evidence identify the measured run.
