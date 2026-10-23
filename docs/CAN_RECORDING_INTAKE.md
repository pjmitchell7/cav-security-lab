# CAN recording intake

Prepared 2026-09-30, America/New_York. Use this packet to review recordings offered for the next offline CAN experiment. Start with a file list and collection notes. Keep unknown facts explicit and leave recording partitions unassigned until their relationships are understood.

The [advisor request](CAN_RECORDING_REQUEST.md) is drafted and unsent. No new recordings have been received. The [fresh evaluation plan](CAN_FRESH_EVALUATION_PLAN.md) defines the research question and qualification decision; this packet makes the first response easier to record.

## Collection notes to request

The provider can answer in ordinary text. A partial answer is useful. An anonymous vehicle alias and approximate collection chronology are sufficient for this first review; a VIN and precise route are unnecessary.

```text
Collection name or release:
Who can authorize research use, and what use/sharing terms apply:
Anonymous physical vehicle or testbench alias:
Bus/channel alias, and how it was observed:
Classical CAN or CAN FD; identifier and payload encoding:
Logger/file format; timestamp units and clock origin:
Known timing resolution, ordering, resets, gaps, filters or lost frames:
Normal operating conditions represented:
Attack collection method, if any (testbench, replay, edited files, other):
Label/target-ID definitions and annotation source, if available:
Available signal descriptions or DBC files and permission to use them:
Known previous analysis, excerpts or derivative releases:
Facts still unknown:
```

For each offered file, record the following. A session means one actual acquisition run or drive; file count alone cannot establish session count. Several files may belong to one session. Unknown parentage remains unknown rather than becoming a new independent group.

| Field | Provider response |
| --- | --- |
| File name or offered file reference | Unknown |
| Vehicle and bus aliases | Unknown |
| Acquisition run/session and approximate chronology | Unknown |
| Complete recording or excerpt; parent and derived files | Unknown |
| Ordinary operating conditions and approximate recorded duration | Unknown |
| Normal, attack, mixed or unresolved; evidence for that description | Unknown |
| Attack event times, target IDs and corresponding normal conditions | Unknown |
| Notes or source supporting these facts | Unknown |

Collection notes can establish a documented normal recording without row-level labels. Absence of attack labels alone cannot establish that a recording is normal. Ask how the provider knows the recording condition.

## Record the response

Copy [the neutral inventory starter](../examples/can_recording_intake_template.json) to a new local inventory for this collection. It contains one unassigned placeholder and unresolved facts. Replace the placeholder with the real file list; do not treat it as an acquired capture. Keep raw recordings and private provider correspondence out of Git.

Add evidence entries for the provider's actual notes and cite the specific assertions they support. A provider statement, structural inspection and later detector result are different evidence sources. Preserve the original notes and any qualifications. Record previous project exposure honestly; reviewing metadata does not mean nobody elsewhere has examined the traffic.

After authorized acquisition, preserve originals and record full-file hashes, acquisition time and release identity. Then review syntax, CAN-ID radix, active payload length, timestamp units/order/gaps, filtering, loss indications, labels and source relationships before choosing a detector partition. Record structural inspection as exposure; preserve reserved detector outcomes until the experiment is frozen.

Hash equality detects exact copies. Different hashes or file names do not rule out shared prefixes, excerpts or derived traffic. Keep known parent/derivative relationships together and report unresolved partial overlap. Clock accuracy can remain an explicit limitation for relative-time exploratory work; do not invent precision or independence to obtain a checker pass.

The current canonical preparation supports classical CAN with DLC 0 through 8, hexadecimal IDs and bytes, and seconds on the recording clock. Other formats have their own documented rules in [the data format guide](DATA_FORMAT.md). CAN FD, binary logger formats, decimal IDs and unsupported frame types require a separately reviewed conversion or adapter before analysis. Do not silently trim, relabel, reorder or reinterpret them.

## Choose the scope supported by the collection

| Available evidence | Next bounded decision |
| --- | --- |
| Representative normal recordings from one vehicle/bus, with separate documented fit, calibration and at least two evaluation groups | Freeze a clean-only alert-stability protocol. Report false alerts, occupied support, coverage and recording variation. Attack recall remains unmeasured. |
| The same normal evidence plus at least two independent annotated attack groups with matched normal context and target IDs | Apply the existing fresh-plan qualification gate, then freeze its timing/density comparison. |
| Useful traffic with unresolved session, bus, lineage or operating context | Keep it exploratory, list the unknowns and bound any development use. |
| Permission or essential source meaning unresolved | Keep the intake incomplete and request the missing evidence before the proposed analysis. |

These group counts are design floors in the current plan, not proof of statistical sufficiency. Do not split one long log into fit/calibration/evaluation and call the pieces independent sessions. Matching ordinary conditions matters because an unfamiliar normal mode can trigger a detector even without an attack.

## Use the existing checker with its actual limits

The existing checker reads inventory JSON only. It checks declared evidence references, supported states, vehicle/session/lineage partition conflicts, parent graphs and declared exact hashes. It does not open the referenced evidence or traffic, verify that hash declarations match files, authenticate provider claims, establish partial overlap or prove independent collection.

The starter adds `bus`, `recording_context`, `format_notes` and `matched_control_capture_ids` as intake notes. The current checker does not validate those fields, the target annotations or this plan's minimum group counts. Review them separately in the source qualification decision. A `ready_for_reserved_evaluation` result is therefore one structural input to that decision, not the decision itself.

Run from the project root with a fresh output directory:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.audit_can_capture_inventory --inventory examples\can_recording_intake_template.json --out runs\reports\can-recording-intake-starter-01
```

The untouched starter should produce an `audit.json` with status `not_ready`, reflecting missing evidence. For a completed audit, exit codes are 0 for ready, 1 for invalid inventory structure and 2 for incomplete evidence. Input or command errors also return 2 and produce no new audit, so inspect console diagnostics and the report from the fresh output directory. An older report in a reused directory cannot establish that the current command succeeded.

The checker currently requires a real-injection evaluation capture, so even a useful clean-only collection remains `not_ready` for that full scope. Use a separate documented clean-only decision and frozen protocol rather than adding fictitious attacks or weakening the checker.

## Additive intake completeness check

The separate `scripts.check_can_recording_intake` command checks the declared
fields and relationships omitted from the structural checker. The structural
checker and its `ready_for_reserved_evaluation` meaning remain unchanged.
The new checker reads the supplied JSON only; it opens no evidence locators,
capture files or target-label sidecars and does not score, fit or import traffic.

Choose `intake_scope.kind` explicitly:

- `clean_only`: separate benign fit and calibration groups, plus at least two
  clean evaluation groups from the declared vehicle and bus. Attack recall is
  outside this scope. The legacy structural check still reports its missing
  real-injection capture; this one blocker is explicitly inapplicable here.
- `extra_arrival_confirmation`: the same clean requirements plus at least two
  declared real-injection acquisition groups with extra-arrival annotations,
  matched standalone clean evaluation controls and unambiguous target IDs.
  Declare `primary_operating_point` as `per_id_timing_q99.5`, retaining the
  approved fresh-plan primary point before any scores.

The updated neutral starter supplies unresolved placeholders. Do not invent
records, group IDs, review statements or evidence to make it complete. Existing
`verified` evidence states are treated as caller declarations by this checker;
the referenced assertions remain **declared but unverified**.

Additional fields use the same `{status, evidence_ids}` objects as the inventory:

| Field | Required declaration |
| --- | --- |
| `intake_scope.enrollment` | `vehicle_alias`, `bus_alias`, cited source mapping |
| `intake_scope.detector_outcomes_reserved` | Boolean `value: true`, cited exposure history; this does not authenticate global freshness |
| `intake_scope.matching_policy` | `summary` and evidence of the proposed policy, for confirmation |
| Capture `bus` | Alias `value` matching enrollment, with evidence |
| Capture `recording_context` | `context_id`, `summary`, `logger`, `filters`, `dropped_frames` and cited collection notes |
| Capture `format_notes` | `name`, `frame_type`, `can_id_radix`, `ordering_policy` and evidence; syntax is not inspected |
| Capture `overlap_review` | `summary` and evidence of known relationships; absent overlap is not proved |
| Capture `overlap_capture_ids` | Explicit list of known overlapping captures, or an explicit empty declaration |
| Evaluation `target_annotations` | For confirmation, integer `target_ids` in `[0, 0x1fffffff]`, `semantics`, `alignment_summary`, evidence; clean controls declare presence of the corresponding IDs |
| Attack `target_annotations.mechanism` | `extra_arrival` for the primary scope |
| Attack `control_matching` | `summary` and evidence explaining comparable normal context |
| Attack `matched_control_capture_ids` | Nonempty list of assigned standalone benign evaluation captures |

All active captures need vehicle/session/lineage/source evidence required by the
legacy inventory plus these notes. Unknown required assertions remain missing.
Shared declared sessions, lineage IDs, exact hashes, parent links and explicit
overlap links form relationship components, including excluded parent links.
Components cannot cross fit/calibration/evaluation. Related files and derivatives
do not create extra group counts. Derived attacks cannot create a real-injection
group. Matched controls must be separate clean components with the same declared
context ID, and collectively declare all annotated target IDs. Context IDs,
hashes and component counts are assertions, not proof of physical independence,
matching, target availability or representative normal variation.

Run with a fresh output directory:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.check_can_recording_intake --inventory examples\can_recording_intake_template.json --out runs\reports\can-recording-intake-completeness-NEW
```

`audit.json` separates `completeness_status`, the unchanged structural audit,
`declared_group_counts`, missing/inconsistent issues and declared-unverified
claims. Statuses and completed-audit exits are:

| Completeness status | Exit | Meaning |
| --- | --- | --- |
| `missing` | 2 | Required assertions or evidence are absent/unresolved; insufficient evidence |
| `inconsistent` | 1 | Malformed or contradictory declarations; insufficient evidence |
| `declared_complete_unverified` | 0 | Fields complete for the declared scope; human/source review required |

**Every result retains `qualification_status: insufficient_evidence`,
`human_source_review_required: true` and `automated_qualification: false`.**
Exit 0 never authorizes acquisition, analysis, qualification or a claim of legal
permission, annotation truth, independence or safety. Caller fields asserting
approval cannot override this. Input/command errors exit 2 without a new audit;
existing output directories are refused. Packets are bounded to 2 MiB, 256
capture records and 512 evidence entries.

After field completeness, a person must inspect the actual source notes and
terms, physical vehicle/bus mapping, collection sessions and partial overlap,
normal context and label/target alignment, and reserved-outcome exposure. Record
that separate source decision as qualified for the declared scope, exploratory
only or insufficient evidence. The later frozen evaluation must still check
opportunity denominators, unsupported targets and unavailable scores under the
fresh-plan uncertainty rules. Group minima are design floors, not statistical
sufficiency. This command performs no human source review or evaluation itself.

## Current stopping point

The timing and payload mechanism studies are preserved as development evidence. The payload invariant study produced 16.02% to 91.04% clean-window false flags despite zero calibration alarms; its [report](CAN_PAYLOAD_INVARIANTS.md) explains the limited reference and variable-bit blind spots. More training on those exposed files would not establish representative normal behavior.

The next actionable step is to send the advisor request and review the reply with this packet. Sending it remains an owner action unless separately authorized. This intake preparation adds no detector training, live CAN acquisition, CARLA connection or safety validation.
