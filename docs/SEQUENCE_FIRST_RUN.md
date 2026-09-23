# First sequence-model result

I completed the first GRU sequence configuration at 30 epochs with seed 42. This is one of the three required seeds for this configuration; it is not a completed repeated-seed comparison. Four of the fifteen principal Car Hacking fits are now complete: three dense runs and this sequence run. Eleven fits and independent dataset evaluation remain outstanding.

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

In this run, sequence processing alone did not resolve the DoS or Gear blind spots, and RPM recall was lower than dense seed 42. The declared experiment continues with the remaining sequence seeds and the ID, timing and combined configurations. I have not selected a new operating threshold or changed the architecture using these held-out labels. Any later exploratory tuning will need separately declared experiments and fresh final evaluation data.

## Provenance

- Complete local run: `runs/can/gru-study-20260923/car_hacking/sequence/seed-42/`.
- Strict single-seed summary: `runs/analysis/gru-sequence42-20260923/`. Its sample standard deviations are undefined, and it explicitly warns that fewer than three seeds are available.
- Exact four-file training source snapshot: `runs/can/gru-study-20260923/source-snapshot/`. These sources were left unchanged during the entire run.
- The source revision at startup is `4a4fa34`. Relative to the dense baseline source, the canonical import guard had been tightened; the existing prepared HCRL data and feature/model definitions used here were unchanged. Different variants are reported separately, not pooled as one seed summary.
- The snapshot preserves actual source bytes including line endings. Future studies can use the [source-snapshot launcher](CAN_FROZEN_STUDY.md); this run used the direct experiment command.

These are completed model-training and held-out evaluation results. They do not validate live monitor fault handling or establish operational protection.
