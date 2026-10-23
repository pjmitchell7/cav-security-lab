# Sequence GRU results

This page retains the detailed record for sequence seed 42 and adds the completed three-seed result. Seeds 43 and 44 finished under the frozen-source launcher on September 23, 2026. All five configurations now have three completed fits on the same Car Hacking split, for 15 total. See the [five-model comparison](MODEL_COMPARISON_RESULTS.md), [ID-only results](ID_RESULTS.md), [timing results](TIMING_RESULTS.md), and completed [ROAD evaluation and case studies](ROAD_CASE_STUDIES.md).

## Three-seed summary

The three seeds use the same prepared capture split and evaluation protocol. These are repeated fits, not independent drives. The sequence model uses the standardized numeric training-vocabulary code as one of its ten frame features; it has no timing features or categorical ID prediction loss.

| Attack family | Mean attack-window recall | Seed range |
| --- | ---: | ---: |
| DoS | 0.0107% | 0.0000–0.0233% |
| Fuzzy | 99.2430% | 99.1093–99.3652% |
| Gear | 0.3126% | 0.1059–0.7261% |
| RPM | 50.0259% | 35.2232–66.1431% |

Mean aggregate recall is 36.63%, compared with 39.48% for the dense reference; these fixed-split results do not establish a general model ranking. Mean normal-holdout FPR is 0.5826% (0.5179–0.6312%). The separate aggregate FPR uses a larger negative-window population that also includes nonattack windows inside attack captures; it must not be read as normal-holdout FPR.

The seeds recorded 31, 32, and 35 false-alert episodes over the same 101.289655 seconds of benign test exposure. Attack-episode detection was 649/1200, 811/1200, and 659/1200 (58.86% mean). The detected-only median delay ranged from 17.94 to 21.02 ms. Batch-one model-forward medians ranged from 8.13 to 8.80 ms; these exclude acquisition, preprocessing, buffering, and alert delivery. These short, reused captures do not establish long-drive or independent-vehicle behavior.

## Seed 42 detailed results

## Measured results

The table compares the same seed under the declared data split and benign calibration rule. Each configuration calibrates its own threshold. One seed does not establish a reliable ranking.

| Attack family | Dense seed 42 recall | Sequence seed 42 recall | Sequence detected / positive windows |
| --- | ---: | ---: | ---: |
| DoS | 0.0263% | 0.0000% | 0 / 34,264 |
| Fuzzy | 99.0502% | 99.1093% | 40,279 / 40,641 |
| Gear | 0.0622% | 0.1059% | 63 / 59,496 |
| RPM | 58.7689% | 35.2232% | 22,894 / 64,997 |

The sequence model produced **31 false-alert episodes in the same 101.289655 seconds** of benign holdout, compared with 23 for dense seed 42. Its normal holdout contains 32 false-positive windows out of 6,179 (0.5179%). Neither that percentage nor its hourly extrapolation describes independent long-drive behavior.

It detected 649 of 1200 labeled attack episodes and missed 551. The 20.617 ms median delay includes detected episodes only; misses have no delay value.

Recorded batch-one forward median/p95 are 8.7985/11.3004 ms. They exclude acquisition, preprocessing, window buffering and alert delivery. Recorded run wall time is 1079.804 seconds, about 18 minutes on CPU with two compute threads. The passive dense replay was also running during part of training/evaluation; this is a workstation observation, not an isolated benchmark.

## Configuration and interpretation

The model has 137,802 parameters. It uses the same ten continuous features per frame as the dense reference, with a GRU encoder/decoder over 64 frames and hop 32. No timing features or categorical ID objective are added in this variant. Adam learning rate is 0.001, batch size 256, and the final epoch is retained.

The frozen threshold is `1.0515953302383423` with the strict greater-than decision; realized benign calibration FPR is 0.9872%. Prepared inputs, protocol and software versions are recorded in the [machine-readable evidence](results/sequence42-20260923.json). See the [protocol](CAN_PROTOCOL.md) for metric definitions.

Seed 42 illustrates the broader three-seed pattern: Fuzzy recall is high while DoS and Gear remain largely undetected; RPM recall is variable. The declared five-model comparison is complete; see the [combined results](COMBINED_RESULTS.md) for its remaining family-level gaps. I have not selected a new operating threshold or changed the architecture using these held-out labels. Any later exploratory tuning will need separately declared experiments and fresh final evaluation data.

## Provenance

- Complete local run: `runs/can/gru-study-20260923/car_hacking/sequence/seed-42/`.
- Strict single-seed summary: `runs/analysis/gru-sequence42-20260923/`. Its sample standard deviations are undefined, and it explicitly warns that fewer than three seeds are available.
- Exact four-file training source snapshot: `runs/can/gru-study-20260923/source-snapshot/`. These sources were left unchanged during the entire run.
- Repeated seeds 43 and 44: `runs/can/gru-sequence-repeats-20260923/results/`; `study.json` reports both completed, and the repeated-seed summary is under `results/summaries/sequence/`. The seven-file snapshot manifest records `copy_verified: true` and `snapshot_unchanged: true`; the launcher completed with child exit code 0.
- The seed 42 source revision at startup is `4a4fa34`. Relative to the dense baseline source, the canonical import guard had been tightened; the existing prepared HCRL data and feature/model definitions used here were unchanged. Different variants are reported separately, not pooled as one seed summary.
- The repeat snapshot preserves raw source bytes including line endings. Future studies can use the [source-snapshot launcher](CAN_FROZEN_STUDY.md); seeds 43 and 44 used it.

These are completed model-training and held-out evaluation results. They do not validate live monitor fault handling or establish operational protection.
