# Causal inputs and complete-capture streaming checkpoint

This checkpoint adds selected-query and raw-cache adapters, a read-only causal source index, exact observation multiplicities, vector empirical reference scoring and complete-capture reference/cut/validation streaming. Strictly prior external rows and current nonoverlapping companions are distinct; target and alias masking remain required before model use.

Synthetic checks cover source gaps, timestamp ties, stale context, changing payload lengths, unknown IDs, chunk boundaries and complete row/bit accounting. Temporal window geometry remains 64 frames with hop 32; compressed additive losses do not replace source-ordered window or alert-occupancy measurement. Unsupported conditions retain warnings.

A separate bounded real-input check matched 4,096 original raw rows with 105 selected cache rows and 5,460 latest external records across all three wire-coordinate views. This is input qualification only. Full model fitting and attack evaluation have not been completed for this candidate, and no new detection improvement is claimed.

Exact copied source hashes and saved check results: [checkpoint evidence](../research/evidence/checkpoints/2026-11-03-pipeline/SOURCE_MANIFEST.json). These are experimental research components; raw datasets and weights are not included.
