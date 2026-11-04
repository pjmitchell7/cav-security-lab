# Numerical fitting and scoring checkpoint

The numerical component checkpoint adds stable Armijo objective differences, canonical multi-RHS SVD fitting, endpoint-censored native integer log-mass evaluation and the supplied-input paired route prototype. Convergence tolerance and iteration limits remain unchanged. Log-domain evaluation retains finite extreme-tail values where the earlier probability-domain implementation underflowed. Finite probability is not a support certificate.

The four saved checks use synthetic inputs. They cover stationary solutions, high-precision objective differences, probability normalization, canonical fit ordering and paired support/fallback composition. They do not establish detector accuracy or an end-to-end model. The paired route V3 component remains a prototype; subsequent V4 model-selection integration is still under development.

Exact copied source hashes and saved check results: [checkpoint evidence](../research/evidence/checkpoints/2026-11-03-numerics/SOURCE_MANIFEST.json). These are experimental research components; raw datasets and weights are not included.
