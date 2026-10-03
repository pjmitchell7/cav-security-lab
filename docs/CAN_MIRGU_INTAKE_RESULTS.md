# CAN-MIRGU author-Drive intake results

Captured and verified 2026-09-30. Project source HEAD at intake: 6431985eb43f03727ae0ca7bfe8df2c85b8c4693, with substantial pre-existing uncommitted work. No commit was made. The author repository source snapshot was 375ad16faeab5f1cbec145e8a963a3619b1a7207.

## Decision

The author-linked source is now readable and structurally usable for an offline, exploratory CAN study. The intake verifies file sizes, local content hashes, record syntax, per-file timestamp order, binary label tokens, and consistency of positive frame labels with the published metadata intervals. It does not establish independent sessions, source-to-UCI byte identity, Drive-release usage terms, or detector performance. No model was trained or scored, and no CARLA or live-hardware test occurred.

This is a single-vehicle source: the paper describes one unnamed 2016 electric vehicle. It cannot answer the existing cross-vehicle generalization question by itself. The paper also describes benign public-road collection over six weeks and attacks on a proving ground, so a detector may learn the environment difference along with attack behavior.

## Acquisition and provenance

The author repository at the recorded commit links to a public Drive tree containing 48 capture files: 12 benign files and 36 attack files. Their advertised combined capture size is 5,903,014,187 bytes (about 5.90 GB decimal; 5.498 GiB). All 48 were acquired locally; their byte counts match the Drive listings. The frozen manifest records the initial Drive listing; the acquisition ledger records completed transfers. It contains 49 unique file IDs, including the metadata file, and no partial-download files remain. The raw directory is Git-ignored.

Drive listings did not provide independently published per-file checksums. The SHA-256 values therefore identify the exact local acquisitions and protect later replay; they do not independently prove the bytes match an author-published checksum. The separate UCI download remains a malformed ZIP. UCI's CC BY 4.0 statement applies to the deposited UCI release; equivalence and license coverage for this author-Drive copy are not verified. Do not commit or redistribute the raw traces on the strength of the UCI license alone.

- Capture manifest: data/manifests/can-mirgu-author-drive-20260930.json
- Acquisition ledger: runs/reports/can-mirgu-drive-intake-20260930/acquisition-ledger.jsonl
- Complete structural report: runs/reports/can-mirgu-drive-intake-20260930/full-audit-v2.json
- Label and interval report: runs/reports/can-mirgu-drive-intake-20260930/label-alignment-v2.json
- Source repository: https://github.com/sampathrajapaksha/CAN-MIRGU/tree/375ad16faeab5f1cbec145e8a963a3619b1a7207
- Public Drive source: https://drive.google.com/drive/folders/1uUKLEu_tFVMy9WkDnf1rqqPwuQLQFwBL
- Dataset paper: https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf
- UCI catalog record and its separate license evidence: https://archive.ics.uci.edu/dataset/1035/can-mirgu

## Structural observations

| Source group | Files | Frame rows | Label 1 rows |
| --- | ---: | ---: | ---: |
| Benign Day 1 | 6 | 46,084,700 | 0 |
| Benign Day 2 | 2 | 20,204,091 | 0 |
| Benign Day 3 | 1 | 9,807,445 | 0 |
| Benign Day 4 | 1 | 9,670,832 | 0 |
| Benign Day 5 | 1 | 10,435,392 | 0 |
| Benign Day 6 | 1 | 10,276,962 | 0 |
| Real attack | 26 | 14,990,199 | 227,735 |
| Masquerade | 5 | 2,217,542 | 25,183 |
| Suspension | 5 | 2,976,163 | 976,309 |
| Total | 48 | 126,663,326 | 1,229,227 |

Every nonblank row matched the observed candump-like format with one trailing 0/1 token; there were no malformed rows or within-file timestamp backsteps. There were 1,636,897 adjacent equal-timestamp transitions. All timestamp strings showed six digits after the decimal point; that representation is not evidence of six-digit clock accuracy, absolute epoch correctness, or hardware timing precision. The clock epoch, timestamp unit, and synchronization accuracy are not independently established. The complete-file hashes found no exact duplicate files.

The paper documents the trailing field as a frame label: 0 is benign and 1 is attack. It also explains that suspension windows can be labeled as attack even though the targeted messages are absent. In the acquired Drive files, every positive row in all 36 attack captures falls within the inclusive union of that capture's metadata intervals, using a one-microsecond tolerance in the reported timestamp coordinates. However, that union also contains 7,462,240 label-0 rows. Treat row labels and event intervals as distinct evidence; do not label every row in an attack interval malicious.

All 36 metadata record names map one-to-one to the 36 attack file stems after three explicit filename aliases: Fuzzing_valid_IDs_and_DoS_attack to Fuzzing_valid_IDs_DoS, Reverse_speedometer_and_fuzzing_attack to Reverse_speedometer_fuzzing_attack, and Steering_angle_replay_attack to Steering_angle_replay. The source metadata contains a repeated injection_interval_5 property in Multiple_attacks_2. Both occurrences were retained and used in the union consistency check; this does not resolve which interval corresponds to which subattack or justify fine-grained event attribution for that capture.

## Known relationships and split leakage

The scan found five real/masquerade pairs with record-identical first 256 and last 256 normalized record bodies (surrounding whitespace stripped; line-ending differences ignored):

- real/Steering_angle_attack and masquerade/Steering_angle_masquerade_attack
- real/Break_and_fog_light_attack and masquerade/Break_and_fog_light_masquerade_attack
- real/Wiper_warning_attack and masquerade/Wiper_warning_masquerade_attack
- real/Min_speedometer_attack_1 and masquerade/Min_speedometer_masquerade_attack_1
- real/Break_warning_attack and masquerade/Break_warning_masquerade_attack

These pairs must remain in the same evaluation group and must not be counted as independent samples. The boundary scan is a detector for known overlap, not proof of complete-file continuity: no match cannot rule out an internal overlap. The metadata schema does not establish a verified source-session ID for every file. Day-folder names are useful provisional groups, not evidence that sessions are independent.

## What the evidence supports

It supports local feature development and a carefully bounded exploratory evaluation on recorded CAN from one vehicle. It does not support cross-vehicle transfer, fleet-wide performance, untouched-data claims, physical safety, a live monitor, CARLA validation, or an under-1% false-alert claim. The data were publicly available and have now been structurally and label-inspected; future attack results should be described as an exploratory held-out score study, not a blind validation.

Clean benign-folder results and label-0 background inside attack captures should be reported separately. Real attacks, derived masquerades, and suspension cases should also be separated. The five known real/masquerade pairs stay grouped; Multiple_attacks_2 needs a capture-level outcome unless its duplicate interval semantics are resolved. Do not tune an operating threshold using attack labels.

## Next research decision

Before fitting anything, freeze an evaluation contract. Decide whether six named benign day folders are acceptable as provisional grouping units for an explicitly exploratory within-vehicle study; if so, keep whole folders together and label the result as day-folder separation, not verified independent-session generalization. Keep every attack capture on the evaluation side, preserve real versus derived populations, and keep known linked pairs together. Then freeze one existing detector candidate, simple controls, windowing, a benign-only calibration rule, and the alert metrics.

If the intended claim remains performance on independent sessions or new vehicles, first obtain stronger acquisition/lineage evidence or select a source that documents it. Resolve the Drive copy's usage terms before sharing data-derived artifacts. This is a design decision for the next research pass, not a reason to launch another broad model sweep.

## Reproduction

From the repository PowerShell environment, the safe resume command skips files already recorded in the acquisition ledger. The completed source checks can be regenerated with fresh report destinations:

.\.venv-road-gpu\Scripts\python.exe -B -m scripts.audit_can_mirgu_intake --out runs/reports/can-mirgu-drive-intake-20260930/full-audit-rerun.json
.\.venv-road-gpu\Scripts\python.exe -B -m scripts.audit_can_mirgu_label_alignment --structure-report runs/reports/can-mirgu-drive-intake-20260930/full-audit-rerun.json --out runs/reports/can-mirgu-drive-intake-20260930/label-alignment-rerun.json

Resume acquisition with: .\.venv-road-gpu\Scripts\python.exe -B -m scripts.acquire_can_mirgu_drive --all-unacquired.

The audits print counts and statuses only; they do not print CAN payload bytes. Reports and raw data are ignored by Git. The manifests, scripts, and documentation are in the working tree, uncommitted.


## Frozen evaluation follow-up (2026-09-30)

The [evaluation protocol](CAN_MIRGU_EVALUATION_PROTOCOL.md) now fixes the next bounded study. Fit uses Day 2, calibration uses Day 3, and clean evaluation uses whole Days 1/4/5/6. All attacks remain evaluation-only with separate real, masquerade, and suspension populations. The saved ranges reveal a possible Day 1/suspension recording chain, so the entire group stays together. This supersedes any provisional Day 1 fitting suggestion. The [design evidence](../data/manifests/can-mirgu-protocol-evidence-20260930.json) records all 1,128 range comparisons and metadata duration checks. The latter support reported seconds as the time scale, while absolute epoch and physical clock accuracy remain unverified. No detector was fitted or scored.
