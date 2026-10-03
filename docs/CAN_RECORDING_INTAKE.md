# CAN recording intake

Prepared 2026-09-30, America/New_York. Use this packet to review recordings offered for the next offline CAN experiment. Start with a file list and collection notes. Keep unknown facts explicit and leave recording partitions unassigned until their relationships are understood.

The [advisor request](ASSISTANT_HANDOFF.md#recording-access-and-week-long-gap) is drafted and unsent. No new recordings have been received. The [fresh evaluation plan](CAN_FRESH_EVALUATION_PLAN.md) defines the research question and qualification decision; this packet makes the first response easier to record.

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

## Current stopping point

The timing and payload mechanism studies are preserved as development evidence. The payload invariant study produced 16.02% to 91.04% clean-window false flags despite zero calibration alarms; its [report](CAN_PAYLOAD_INVARIANTS.md) explains the limited reference and variable-bit blind spots. More training on those exposed files would not establish representative normal behavior.

The next actionable step is to send the advisor request and review the reply with this packet. Sending it remains an owner action unless separately authorized. This intake preparation adds no detector training, live CAN acquisition, CARLA connection or safety validation.


## Continuation note, 2026-10-03

This document records its original dated decision or implementation state. The [assistant handoff](ASSISTANT_HANDOFF.md) reconciles the current status: supervised timing integration and the additive attack-bearing engineering check are complete; independent recording qualification remains open. The owner manages advisor correspondence. The omitted email draft is personal correspondence, not a published protocol.
