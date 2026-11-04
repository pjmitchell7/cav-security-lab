# Predictive transport diagnostic

The complete structural screen rejected EXP010's strict output-range support policy before model fitting. The next experiment asks a narrower question: can a simple numerical relationship predict a held-out benign drive better than both an unconditional numerical model and a model of individual bits?

This checkpoint contains implemented components and completed synthetic checks. It establishes no improvement in attack recall, precision, F1, or false alerts. Actual-recording diagnostic execution is underway separately; its outcome is pending.

## Matched comparison

For each fixed BYTE, WORD_LE and WORD_BE representation, leave one of four fitting captures out and fit on the other three. Select at most one causal parent using fitting data alone. Compare three arms on identical fitting rows and the complete held-out population:

- **NULL_NATIVE:** unconditional Gaussian model of the numerical wire code.
- **CONTEXT_NATIVE:** affine Gaussian model conditioned on the selected parent.
- **CONTEXT_BITS:** logistic models of the code's bits using the same parent.

These encodings are hypotheses about wire representation, not decoded physical signals. Availability depends on fitting evidence and available causal input, rather than the observed target value. Unavailable predictions use the same fitting-derived prior in all arms. Unknown identifiers remain in the population with a shared uniform bit prior. Unexpected numerical failures stop execution rather than silently changing the scored population.

The score is normalized negative log likelihood over complete native alphabets. Report every capture and representation, including the stratum rejected by the old output-range rule. A finite score does not certify that a message is healthy or supported operationally.

The predeclared advancement test requires numerical context to beat both controls on the full equal-capture mean and on the nonempty range-rejected equal-capture mean. Per-capture concentration checks and minimum available-prediction counts also apply. Passing would justify a subsequent detector experiment; it would not establish attack detection or safe vehicle response.

## Completed software evidence

Synthetic checks cover parent ranking, matched fitting, numerical scoring, complete population reduction, unknown-frame accounting and the actual provider interface. The checkpoint fixture restores complete query models and losses without refitting. The journal fixture writes exclusive, fsynced payloads and chained commits, rejects malformed chains, and exercises actual-terminal versus missing-terminal cumulative accounting.

The latest journal fixture completed normally with 12 capture reports across three representations, three complete query checkpoints, and 574 prediction-available opportunities rejected by the old range policy. These are invented examples, not CAN detection results.

Checkpointing preserves completed queries while keeping interrupted work charged to cumulative execution limits. It does not automatically retry an unfinished job. The public snapshot contains components and synthetic fixtures; local launch authority, runtime profiles, data, models, private notes and numerical caches are excluded.

Exact source hashes are in [the component manifest](../research/evidence/update-20261104/predictive-transport-source-manifest.json). Sibling component imports are included under [the research snapshot](../research/autonomous_detector/exp010/README.md).

## Saved-result verification

A separate stdlib-only checker reconstructs capture and representation summaries from saved head statistics. It uses exact rational sums of stored floating-point inputs and outward rounding for uncertainty bounds. Strict improvement is certified only when the relevant bounds separate; numerical tolerance cannot convert a tie into a pass.

The checker also authenticates checkpoint payloads, the complete commit chain, input/source bindings, retained files and cumulative invocation accounting. Its mutation fixture passed with three invented query payloads, 12 capture reports and a two-invocation history. Corrupted gates, counts, commits, source/protocol bindings, native receipts and accounting were rejected; near-equality was not certified as improvement. The fixture performs no fitting or prediction and imports no numerical packages.

This verifies the exercised synthetic mechanisms. The complete 106-ID/318-query actual audit remains pending until the diagnostic finishes. The checker does not independently replay raw membership, refit models or reproduce every likelihood. [Exact sources and fixture scope](../research/evidence/update-20261104/saved-audit-source-manifest.json) are preserved separately from detector efficacy.
