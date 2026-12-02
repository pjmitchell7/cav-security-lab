# CAN Bus Security Research

I compared five CAN intrusion detectors for my CSCI 710 research project at William & Mary. I used one dense autoencoder and four GRU configurations to test message identity, frame order, and timing. After the window-level comparison, I traced selected alarms and misses back to individual messages.

## Final report and presentation

- [Final paper (PDF)](research/reports/Paul_Mitchell_CSCI_710_Final_Paper.pdf) and [manuscript source](research/reports/Paul_Mitchell_CSCI_710_Final_Paper.md)
- [Final presentation (24 slides)](research/reports/CAN_Intrusion_Detection_Research_Presentation.pdf)
- [Experiment matrix](research/reports/Experiment_Matrix.pdf) and [result tables](research/evidence/update-20261118/README.md)
- [Field-level scoring code and test fixture](research/autonomous_detector/field_diagnostics/README.md)

## Findings

The ID configuration had the highest mean attack-window recall on both datasets. I fitted each model on benign traffic from its own dataset and fixed the cutoff on separate benign calibration traffic before testing.

![Attack-window recall versus clean-window false-positive rate for five configurations on Car Hacking and ROAD](research/reports/figures/fig01_recall_false_positives.png)

*Open markers show individual seeds. Filled markers show the three-seed mean. The dashed line marks the 1% calibration target. The horizontal axis shows the false-positive rate actually measured on clean test windows.*

| Dataset | Mean attack-window recall (ID) | Mean clean-window false-positive rate (ID) |
| --- | ---: | ---: |
| Car Hacking | 94.42% | 0.85% |
| ROAD | 31.38% | 13.73% |

Adding timing to the Sequence configuration raised fuzzing recall by 0.72 percentage points on Car Hacking and lowered it by 11.46 points on ROAD. The comparison changes both the inputs and the reconstruction loss, so it cannot isolate the effect of timing alone.

On one ROAD coolant recording, the joint-byte score flagged all 43 changed frames. A control using the same individual bit frequencies flagged zero. All 43 targets carried the same byte value. Across 44,367 matching frames from three clean recordings, the joint score raised zero alarms.

For the reverse-light score, a single cutoff had to meet recall requirements on the original ON and OFF targets and on their sustained subsets. Every cutoff that met those requirements would flag at least 76 of the 7,245 legitimate ON frames on the long clean drive. The 1% limit allowed 72. The whole-detector ROAD recall and F1 targets remained unmet.

## Reproduce the comparison

![The Combined GRU takes overlapping windows from a recorded CAN log, sums feature error and weighted ID error, and raises an alarm when the score exceeds the cutoff](docs/figures/combined-gru-architecture.png)

*The Combined configuration includes both categorical message IDs and timing. The cutoff comes from separate benign calibration traffic.*

| Configuration | Sequence processing | CAN ID representation | Bus and per-ID timing |
| --- | --- | --- | --- |
| dense | Flattened dense reference | Numeric code | No |
| sequence | GRU | Numeric code | No |
| id | GRU | Embedding and categorical prediction | No |
| timing | GRU | Numeric code | Yes |
| combined | GRU | Embedding and categorical prediction | Yes |

Install the dependencies and prepare the Car Hacking captures from the repository root. The [data format guide](docs/DATA_FORMAT.md) shows how to supply the source recordings, and the [comparison protocol](docs/CAN_PROTOCOL.md) defines the splits and metrics.

~~~powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-can.txt
& .\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples/car_hacking_manifest.json --out data/processed/car_hacking
& .\.venv\Scripts\python.exe -B -m scripts.run_frozen_can_study --data data/processed/car_hacking --out runs/can/comparison-01
~~~

The last command previews the 15-run plan. Add `--run` to start training or use `--variants` to restrict the comparison. Choose a fresh output directory for each run. The [launcher guide](docs/CAN_FROZEN_STUDY.md) explains the source snapshots and saved run records. The [capture audit](docs/CAPTURE_AUDIT.md) and [AutoHack import notes](docs/AUTOHACK_IMPORT.md) cover dataset-specific preparation.

## Earlier experiments and replay tools

- [October 23 comparison](docs/RESEARCH_PROGRESS_2026_10_23.md), [November 3 detector experiments](docs/RESEARCH_PROGRESS_2026_11_03.md), [November 4 field analysis](docs/RESEARCH_PROGRESS_2026_11_04.md), and [November 18 results](docs/RESEARCH_PROGRESS_2026_11_18.md)
- [Cross-vehicle evaluation](docs/CAN_LOSO_COMPARISON.md) and [CAN-MIRGU timing results](docs/CAN_MIRGU_TIMING_RESULTS.md)
- [Passive capture replay](docs/CAN_SUPERVISED_REPLAY.md) and [timing replay](docs/CAN_TIMING_SUPERVISED_REPLAY.md)
- [Full checkpoint history](https://github.com/pjmitchell7/cav-security-lab/blob/12194e6550970232896a1916654fe863ace19117/README.md)

## Data and baseline

- [Car Hacking dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset) and [original class-project baseline](https://github.com/pjmitchell7/can-bus-ids)
- [ROAD dataset paper](https://doi.org/10.1371/journal.pone.0296879) and [recordings](https://zenodo.org/records/10462796)
- [AutoHack dataset description](https://mose.kookmin.ac.kr/mose/AutoHackDataset.do) and [recordings](https://zenodo.org/records/20321379)
