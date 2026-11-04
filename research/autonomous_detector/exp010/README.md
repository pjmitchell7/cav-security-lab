# Experimental EXP010 component snapshot

These are research components, not a standalone detector or production package. The fixed BYTE/WORD_LE/WORD_BE coordinates are unsigned wire encodings, not decoded physical signals.

Current component modules are `joint_field_residual_010_v3.py`, `wire_coordinate_context_010.py`, `wire_partition_selection_010_v2.py`, `fit_coordinate_density_010.py`, and `exact_benign_reference_010.py`; their correspondingly named fixtures use invented inputs. Earlier math/selection revisions are retained as history. NumPy is an explicit injected dependency for numerical fitting/reference fixtures. Root execution receipts record NumPy2.3.0.

The evidence snapshot is in `../../evidence/update-20261103/`. Its experiment brief defines capture-disjoint fitting, reference, cut and validation roles. Component fixtures passed, but actual-recording input qualification, model search, domain certification and the complete nested pipeline are not established by this snapshot. Do not treat fit_valid or a finite score as evidence qualification. Role provenance, raw-data authentication, bounded execution and all-population coverage remain owner obligations.

All sibling Python imports are included. Run fixture functions only in an explicitly owned numerical process after checking their exact source pins. No raw data, weights, frozen numerical caches or pipeline launchers are distributed here. Original artifacts remain local or in separately verified archives; receipt paths refer to that workspace.

## Numerical fitting and scoring checkpoint

See the [technical checkpoint](../../../docs/DETECTOR_NUMERICS_CHECKPOINT_2026_11_03.md) and its source/check manifest. These additions do not establish a finished detector.

## Causal inputs and complete-capture streaming checkpoint

See the [technical checkpoint](../../../docs/DETECTOR_PIPELINE_CHECKPOINT_2026_11_03.md) and its source/check manifest. These additions do not establish a finished detector.

## Native selection and interrupted execution

See the [selection integration checkpoint](../../../docs/DETECTOR_SELECTION_INTEGRATION_CHECKPOINT_2026_11_03.md). This remains a prototype with synthetic integration evidence; actual detector evaluation is pending.

## Structural feasibility outcome

The exact 010 support policy was [rejected before fitting](../../../docs/DETECTOR_STRUCTURAL_SCREEN_2026_11_04.md) by the full twelve-case necessary-condition screen. This closes the current policy; the earlier component checks remain valid software evidence and do not establish detector effectiveness.

## Matched predictive transport diagnostic

The subsequent [011 diagnostic checkpoint](../../../docs/DETECTOR_PREDICTIVE_TRANSPORT_2026_11_04.md) adds a matched numerical/bit/null comparison and resumable query checkpoints. The completed actual-recording comparison and independent saved-result arithmetic audit reject all three tested Gaussian-native classes. These components and the negative predictive result do not establish detector efficacy.

Its saved-result arithmetic/chain checker and mutation fixture are included in the same snapshot. The latter is a stdlib-only temporary-file validation with no model fitting or scoring, and can run as an ordinary isolated check. Numerical fitting/scoring fixtures retain the ownership and resource requirements above. Full actual-result acceptance is now complete within the documented saved-artifact/arithmetic scope. The complete head exporter and its stdlib formatting fixture are included; machine-readable outcomes preserve every failed gate.
