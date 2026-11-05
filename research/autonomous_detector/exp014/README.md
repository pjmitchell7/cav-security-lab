# Experiment 014: frozen byte mixture

These kernels implement a fixed change to the score, using the existing categorical-byte dependency tree. They do not train another network. Each active byte compares the joint conditional distribution with its projected bit marginals and a uniform alternative. The native mean-NLL and factorized controls are retained. All nine byte/DLC slots use fixed weights.

The backend returns shared unresolved reasons and three F32 frame scores. The streaming reducer keeps the original 64-frame, 32-hop source lattice, including invalid-gap positions. The capture wrapper compares every validity and positive-label bit with the canonical population. Calibration pools the two complete benign captures and freezes strict greater-than thresholds using the integer higher99 order statistic. No labels select a score or cutoff.

`WindowCounts` keeps nominal alarms, conservative operational warnings, and the resolved-evidence lower bound separate. A warning is never a healthy negative, and an unsupported-only alert earns no lower-bound attack-detection credit. Resolved window evidence does not establish causal target attribution.

These are library modules, not an unrestricted launch command. Callers must authenticate whole-capture provenance, the frozen model and sources, and allocation completion. `FrozenByteAdapter` accepts an already-loaded original byte TreeBank and qualified NumPy; no model weights or raw recordings are duplicated here.

[Measured qualification and calibration](../../evidence/frozen-mixture-20261105/summary.json) are implementation and calibration evidence, not improved detection accuracy. The complete clean gate subsequently failed; this exact candidate is rejected without attack scoring or cutoff rescue. The clean integration and its invented-data fixture are included. See the [checkpoint](../../../docs/DETECTOR_FROZEN_MIXTURE_2026_11_05.md) for the next gate and limitations.
