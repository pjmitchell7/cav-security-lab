# Frozen reverse-light and input-coverage methods

These source modules accompany Experiments 020 and 021 in the [research report](../../reports/Paul_Mitchell_Full_Report.pdf). They are copied from the completed experiments. Source identities are recorded in the [publication manifest](../../evidence/update-20261118/PUBLICATION_MANIFEST.json).

| Module | Role |
| --- | --- |
| `protected_absolute_007_v2.py` | Frozen logistic model geometry and prediction definitions. It uses 7,035 coordinates from other IDs and excludes the target ID from context. |
| `raw_a_features.py` | Payload-bit and context feature primitives. |
| `context_transport_020_v2.py` | Signed contextual-minus-marginal score, strict benign calibration, ON/OFF opportunity accounting, and component gates. |
| `fixture_context_transport_020_v2.py` | Constructed checks for the score, cutoff ties, availability, accounting, and acceptance conditions. |
| `context_observability_021.py` | Exact compact input keys and descriptive parent-age bins. |

From the repository root, run the standard-library-only score fixture.

```powershell
python -B research/autonomous_detector/field_diagnostics/fixture_context_transport_020_v2.py
```

NumPy and scikit-learn are needed for the corresponding feature and predictor functions. Actual-recording replay additionally requires the original inputs, fixed model coefficients, selection manifests, and orchestration. These files expose the mathematical and representation methods. The experiment results are supplied as saved evidence under `research/evidence/update-20261118/results`.

The [coolant component](../exp019/README.md) remains available with its existing frozen lookup model and fixtures.
