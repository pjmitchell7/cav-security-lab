# Matched byte-prior control

This control compares a categorical distribution over all 256 byte values with the product of its eight bit marginals. Both distributions use the same complete-byte fitting rows and exactly the same bit marginals. The comparison isolates dependence between bits.

For byte count `n[y]` and total `N`, the categorical probability is `(n[y] + 1/256) / (N + 1)`. Its total Dirichlet strength is one. Each bit marginal is `(ones + 1/2) / (N + 1)`, matching the reference bit prior.

`BytePrior` accepts the byte histogram and the reference model's eight `(zeros, ones)` count pairs. It validates denominator and marginal-count agreement, exposes exact rational probabilities, and provides stable descriptive log masses. Source-row identity and split provenance belong to the experiment runner; count agreement alone cannot establish them.

Run the synthetic checks from the repository root:

```powershell
python research/autonomous_detector/exp019/fixture_matched_byte_prior_019.py
```

The fixture checks all-code probability mass, all eight marginal identities, a dependence counterexample, small and large count limits, and invalid inputs. This checkpoint contains the probability control and synthetic validation. Real-data detection performance remains to be evaluated at a prospectively frozen benign-calibration point.
