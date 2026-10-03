# CAN-MIRGU metadata and access review

Reviewed 2026-09-29 America/New_York (public GitHub metadata captured 2026-09-30T01:38:13Z).

## Decision

Proceed with the author-linked Drive release for bounded source intake, following the [intake decision](CAN_MIRGU_INTAKE_PLAN.md). The inventory and partition checker is implemented. The UCI-hosted deposit states CC BY 4.0, but its downloaded wrapper is unusable; fresh requests reproduce its damaged prefix. Preserve UCI attribution and the distinct Drive acquisition/version record. Source inspection may precede a complete partition decision. Scoring requires validated relevant formats/labels and a fixed, defensible protocol; independent-session claims additionally need verified acquisition relationships.

## Verified source evidence

The creator paper describes one undisclosed 2016 electric vehicle with automation disabled, benign public-road collection across six weeks, and real injection collection at a proving ground. It reports 17h 8m 10s of benign recordings and 26 real injection captures. Five suspension derivatives remove benign messages; five masquerade derivatives come from real spoofing recordings. These are related observations. The paper describes candump records, binary labels, and interval-wide labels for suspension. Exact raw timestamp grammar, origin, and measurement accuracy still require verification. [Creator paper, section IV](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf).

The author repository's README documents six benign day folders and separate real, masquerade, and suspension folders. Its complete Git tree contains samples, a README, and an analysis PDF; no explicit license file was present. GitHub's license metadata was null. A citation request is visible. Separately, the author-deposited UCI record for dataset 1035 identifies a 497.1 MB archive and states CC BY 4.0. That license evidence applies to the UCI-hosted deposit; it does not establish that the author-linked Drive files are byte-equivalent or covered as a separate copy. [Repository at reviewed commit](https://github.com/sampathrajapaksha/CAN-MIRGU/tree/375ad16faeab5f1cbec145e8a963a3619b1a7207).

Read-only public Drive inspection observed six benign day folders and an attack folder containing the three attack groups and Attacks_metadata.json (displayed 19 KB). Day 1 displayed six numbered logs; this does not establish six independent drives. No license document was visible in the inspected listings. [Author-linked dataset](https://drive.google.com/drive/folders/1uUKLEu_tFVMy9WkDnf1rqqPwuQLQFwBL), [attack directory](https://drive.google.com/drive/folders/12uq485mq0UviUXUtQCXo2GhI-l4US4Va).

## UCI deposited release

The UCI Machine Learning Repository lists CAN-MIRGU dataset 1035, DOI 10.24432/C5H911, donated 2024-07-24, with archive CAN-MIRGU-20240725T120247Z-001.zip and states CC BY 4.0. It describes sharing and adaptation with appropriate credit. The downloaded UCI object was retrieved on 2026-09-29 and is preserved in the ignored data/raw folder as can-mirgu-uci-1035-20260929.zip (520,860,717 bytes; SHA-256 121163e3e145cfe0d5977ff0bcc7937b279bddc18af6be039712db5f94ef8b7a), but its ZIP directory points one nested archive to a missing local file header; Python's ZIP reader refuses to open it. It is not a usable acquisition yet. See the [archive check](../runs/reports/can-mirgu-source-verification-20260929/archive-check.json). Cite Rajapaksha (2024) and keep the earlier Google Drive metadata separate until a valid package is hash-matched. The UCI record reports 48 instances; that catalog count is not a verified count of independent recording sessions. [UCI dataset record](https://archive.ics.uci.edu/dataset/1035/can-mirgu), [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/).

## Verification limits

- GitHub source revision: 375ad16faeab5f1cbec145e8a963a3619b1a7207, committed 2025-09-19T08:59:34Z. The recursive tree response was complete. Git blob identifiers are not SHA-256 content hashes.
- The repository tree is a sample inventory, not an inventory of the full Drive release. Public availability was observed; no complete local release was acquired.
- The browser follow-up failed, but direct public HTTP access subsequently retrieved Attacks_metadata.json in memory. The 19,553-byte file has SHA-256 a9cbb4b4482f31331a6847374e67f3f6021093c0fe673de155023735df0c4d6a. Strict JSON parsing fails at line 14, column 3 (character 467).
- A diagnostic scanner removed 37 trailing commas outside quoted strings in memory, after which the metadata parsed as 36 capture records. The source was not changed. This diagnostic correction is not an approved production importer.
- Record keys include description, attack_type, elapsed_sec, attack_duration, attack_technique, injection_CAN_id, injection_data_str, injection_interval, numbered versions of those fields, and masquerade/suspension fields. There are no dedicated parent/source-session/license keys in the inspected record schema. Free-text descriptions were not audited for embedded lineage, so lineage information is unresolved rather than proved entirely absent.
- The metadata URL is [Attacks_metadata.json](https://drive.google.com/file/d/1Fjup-GUt4zeUFsY3UrigI9MkoRSXhP0V/view). Attack payload values and traffic outcomes were not printed or used for modeling. Field structure alone does not verify label meanings, timestamp units or source relationships.
- Neither timestamps nor filenames alone establish acquisition-session identity. Attack/benign acquisition environments may be a confound.
- An undisclosed vehicle identity prevents proving independence from all earlier public collections. A new dataset name is insufficient.
- The UCI wrapper was downloaded and inspected, but no individual CAN capture was opened, parsed, scored, or used for fitting during this review. Public descriptions and metadata were inspected, so future wording should describe a reserved traffic/outcome evaluation, not complete blindness to the dataset.
- Exact per-file hashes, counts, intervals, duplicate/partial-overlap checks, label alignment, and chronological continuity are pending acquisition validation.

## Metadata parser verification

The parser was exercised on the public metadata bytes on 2026-09-29 America/New_York. The reviewed 64-character source hash matched. Strict JSON parsing fails because of trailing commas. Under the explicit exact-hash repair option, the reader removed 37 trailing commas outside quoted strings in memory and retained 36 top-level records as ordered key/value pairs. It does not modify or save the source.

The repaired structure contains one duplicate property name: `injection_interval_5` appears twice in top-level record index 30. Both values remain in the pair-preserving representation; neither was printed, selected, or interpreted. A normal dictionary conversion would risk silently dropping one. Any future metadata adapter must resolve this field collision explicitly before label mapping. The generic inventory loader remains strict and rejects duplicate keys.

This check accessed metadata structure only. It did not open CAN frames, check whether record descriptions correctly map to capture lineage, verify timestamp units against samples, or establish acquisition-session independence.

## Conditions for a reserved evaluation

For the UCI-hosted package, record CC BY 4.0 attribution and DOI and preserve the acquired archive hash. Keep the Drive acquisition and sample/derived artifacts separately identified, with source/version and allowed-use evidence; do not imply byte equivalence to the deposited archive. Read the metadata schema and build an explicit graph linking every derivative to its source capture and acquisition session. Assign whole verified groups to fit, calibration, or evaluation; a group cannot cross those partitions. Clean and attack evaluation populations may coexist inside the same evaluation partition. Preserve unknown lineage as unresolved, with a conditional planning status instead of an invented parent or session.

Benign days may support separate-session fitting, calibration, and clean evaluation only after their acquisition and continuity relationships are established. Put every real attack and its derived variants in the evaluation side for the proposed first study. Report real and derived cases separately. If a suspension derivative's benign parent would otherwise be assigned to fitting/calibration, reserve the parent with its derivative or omit that derived case explicitly from this study.

All proposed partitions remain provisional until this audit completes. If source evidence cannot support independence, either label the study exploratory with its exact limits or pursue another source. Do not silently relax the validation claim.

## Project evidence

Local project HEAD at review: 6431985eb43f03727ae0ca7bfe8df2c85b8c4693; the worktree already contains uncommitted implementation and documentation. This review makes no claim that HEAD alone contains those changes. The reason for this gate is documented in [ROAD v2 results](ROAD_TIMING_V2_RESULTS.md) and the [next milestone](CAN_NEXT_MILESTONE.md). No training, live hardware run, or CARLA evaluation was performed.

## Follow-up decision (2026-09-29)

Fresh public responses reproduce the unusable UCI prefix; an origin versus intermediary cause remains unresolved. The author-linked Drive listings and metadata endpoint are accessible. Use the [intake implementation brief](CAN_MIRGU_INTAKE_PLAN.md) to acquire and validate that source before outcome scoring. Unknown absolute clock origin, calendar dates or hardware clock accuracy do not universally prevent exploratory relative-timing analysis; they limit the claims and precision it can support. The current strict checker is a metadata-consistency gate, not independent certification of those facts.

## Intake results update (2026-09-30)

This supersedes the earlier pending-acquisition statements above. The distinct author-Drive release was acquired and audited locally; it is not claimed to be the UCI byte-identical deposit. The full audit covers 48 captures, 126,663,326 frame rows, no malformed records or within-file time backsteps, and no exact whole-file duplicates. The complete report and detailed limits are in [CAN-MIRGU intake results](CAN_MIRGU_INTAKE_RESULTS.md).

The paper confirms that the trailing data field represents 0=benign and 1=attack, and that suspension intervals receive interval-wide attack labels. A row-aligned check found all positive labels in all 36 attack captures inside the union of their metadata intervals. The union also contains 7,462,240 rows labeled benign. The duplicate injection_interval_5 properties in Multiple_attacks_2 were both retained for this broad consistency check; their individual subattack meaning remains unresolved. This check is not ground-truth validation.

Five real/masquerade pairs share normalized record-body matches for the first and last 256 records, ignoring line-ending differences, and must be kept together. Day folders remain provisional groups, not verified sessions. The creator paper describes one anonymized 2016 EV and different benign-road versus attack-proving-ground conditions. Thus the source offers attack-diversity evidence for an exploratory study on one vehicle, not a fix for cross-vehicle generalization or a basis for safety claims.

The public Drive listing showed no license terms, and its files have not been hash-matched to the UCI deposit. Preserve the UCI license statement only for the UCI deposit, keep raw files ignored, and resolve the Drive copy's usage terms before sharing derived artifacts. No detector was trained or scored, and no CARLA or hardware evaluation occurred.
