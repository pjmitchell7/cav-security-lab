# Bounded CAN monitoring boundary

`cavlab.can_monitor` implements a label-free observation boundary around a window
scorer. It validates incoming Classic CAN data frames, derives timing features,
limits retained state, and returns explicit evidence and health events. It has no
CAN transmit, vehicle-control, disconnect, or automatic response action.

**Implementation status:** reviewed by source inspection, with one controlled
scorer-exception path demonstrated in the [ROAD case studies](ROAD_CASE_STUDIES.md)
and nine deterministic unit tests in [test_can_monitor.py](../tests/test_can_monitor.py).
They exercise malformed and backward input, source-gap and ID-history resets,
staleness, scorer exceptions and invalid results, post-return deadline misses,
unknown-ID coverage, and recovery. They do not verify concurrency, overload,
artifact corruption, a hung scorer, live-bus integration, or real-time behavior.
No vehicle-safety or intrusion-detection performance claim follows from this
module. Validation of a trained model and validation of this boundary are
separate work.

## Public interface

```python
from cavlab.can_monitor import CANMonitor, Frame, MonitorConfig

monitor = CANMonitor(
    scorer=score_window,
    config=MonitorConfig(
        threshold=calibrated_threshold,
        max_gap_s=operational_gap_limit_s,
        stale_after_s=ingress_silence_limit_s,
        max_score_latency_s=measured_score_budget_s,
        known_ids=frozenset(training_can_ids),
    ),
)
event = monitor.ingest(Frame(timestamp_s, can_id, dlc, tuple(payload_bytes)))
health = monitor.poll_health()
```

The policy values and scorer above must be supplied by the application. There is
no universal CAN timing limit. Configure the gap, silence, and model latency
limits for the capture and deployment being observed. The default capacities are
64 frames, a 32-frame scoring hop, and 4,096 identifier timing entries; smaller
capacities are configurable, while larger capacities are rejected.

`Frame(timestamp_s, can_id, dlc, payload)` carries no label or attack annotation.
Timestamps must be finite numbers. Source timestamps must be nondecreasing;
equal timestamps are permitted. CAN IDs are integers from 0 through `0x1FFFFFFF`,
DLC is an integer from 0 through 8, and payload length must exactly equal DLC.
Payload entries are integer bytes from 0 through 255. Booleans are rejected as
timestamps, identifiers, lengths, and payload entries. Valid payloads are copied
to immutable tuples before the scorer sees them.

The callback receives `tuple[ObservedFrame, ...]`. Each observed frame contains
the four ingress fields plus `dt_bus` and `dt_id`, in seconds. These differences
are derived from preceding accepted ingress, including frames before the start
of the current overlapping window. An identifier's first observation has
`dt_id=0.0`; the first frame after a reset has both differences equal to zero.
Nonfinite derived timing causes a degraded reset. Padding and model feature
normalization belong to the scorer adapter.

The callback must return a finite, nonnegative numeric score. An alarm occurs
only when **`score > threshold`**. Equality is below the alarm boundary, matching
the experiment protocol. The score does not imply a calibrated probability.

`CANMonitor` is synchronous and intended to have one owner. The injected `clock`
defaults to `time.perf_counter`; a supplied clock must return finite, nondecreasing
numbers. `poll_health(now_monotonic=...)` accepts the same clock domain. Invalid
or backward clock values raise `ValueError`; they never generate a healthy event.

## State and evidence

Every ingestion attempt and health poll returns a `MonitorEvent`. The monitor
retains only its latest event; the application chooses a bounded logging policy.

| Status | Meaning |
| --- | --- |
| `warmup` | No score for this observation: collecting a complete window, waiting for the next hop, or no ingress yet. |
| `no_alert` | A completed, timely score is at or below threshold, without known vocabulary gaps in that window. |
| `alert` | A completed, timely score is strictly greater than threshold. |
| `degraded` | Invalid ingress, a reset boundary, unknown identifier coverage, or a missed scoring deadline prevents a healthy interpretation. |
| `stale` | No ingress attempt has arrived within the configured monotonic silence limit. |
| `fault` | The scorer raised an exception or produced an invalid score. |

`model_alarm` is independently `True`, `False`, or `None`. A late computation
retains its actual valid score and threshold comparison while its overall status
is `degraded`. An invalid score is discarded. Unknown CAN IDs do not automatically
count as attacks or alter the score threshold.

When `known_ids` is configured, `unknown_id_frames` counts frames outside the
training vocabulary in the current window, and `coverage` is `known_ids` or
`unknown_ids`. A below-threshold score with unknown IDs is `degraded`; an
above-threshold score is `alert` with the unknown coverage still visible. With no
vocabulary configured, the count is `None` and coverage is `unconfigured`;
`no_alert` then makes no claim that the training vocabulary covers the window.
Membership alone also does not establish coverage of every operating condition.

Event fields include an increasing `sequence`, `reason`, `source_timestamp_s`,
`window_start_s`, `window_end_s`, `window_count`, and `monotonic_s`.
`processing_latency_s` measures the current method's elapsed monotonic time;
`scoring_latency_s` measures callback and score-validation time on scoring calls.
Neither value measures bus-to-process delivery latency. Health polls have zero
processing latency and no scoring latency, because no scoring call occurred.
A fresh health poll can repeat the last model result; it is not a new inference.

The `counters` snapshot contains `ingress`, `accepted`, `invalid`, `scored`,
`scoring_errors`, `deadline_misses`, `resets`, `gaps`, `history_exhaustions`, and
`stale_episodes`. `scored` counts valid scores, including late ones. Event records
do not contain attack labels, unbounded frame histories, or scorer exception text.

## Reset and timing policies

Invalid frames and backward source timestamps clear both the window and all
identifier timing history. The rejected frame is not accepted as a new baseline.
The returned event is explicitly degraded; subsequent valid frames must assemble
a fresh window before any healthy model result is possible.

A source gap strictly larger than `max_gap_s` also clears both histories. Its
valid arriving frame becomes the first frame of a new window, and that arrival
returns `degraded` with `source_gap_reset`. The next previously unseen identifier
when the timing table is full follows the same policy with
`timing_history_capacity_reset`. Entries are not silently evicted, and identifiers
are not silently assigned fabricated elapsed times to preserve an old window.

Call `poll_health()` during quiet periods. Observer silence uses elapsed monotonic
time since the last ingestion attempt (or monitor creation when none has arrived),
independently of recorded timestamps.
The default clock is Python's high-resolution monotonic `perf_counter`; replay
records its implementation and resolution. A coarser Windows clock cannot resolve
short scoring operations and must not support sub-millisecond timing claims.
This measures time between calls, not proof that the physical bus stopped. Time
spent blocked in this synchronous scorer or its caller can contribute to that gap.
Staleness clears window and timing state once per quiet episode. The next ingress
also checks elapsed wall time, so an unpolled quiet interval still resets state on
arrival. A resumed arrival reports `ingress_silence_reset`; a prior stale health
poll prevents counting and resetting that quiet episode twice. Continuously
arriving invalid data is degraded evidence rather than
source silence. A valid clean window must be assembled after the reset.

Recorded captures replayed faster than real time will not reproduce their source
gaps as wall-clock silence. Source gap detection still applies to the recorded
timestamps. A replay or simulator that needs wall-clock silence behavior must
advance the injected monotonic clock and call `poll_health` while input is absent.

## Limits and integration responsibilities

The retained frame deque and identifier map are bounded. The scorer receives at
most 64 immutable frames. Its model, allocations, runtime, and external event
storage are outside this module's memory bound. Callback deadlines are assessed
**after the call returns**. This module cannot interrupt a hung scorer or promise
hard real-time execution; a separate supervised execution mechanism is needed
where such guarantees are required.

The boundary cannot detect a frame lost before `ingest`. Source timestamps alone
cannot prove loss, freshness, clock synchronization, or driver queue health.
Transport adapters need explicit receive-drop and error evidence if those
conditions are to be reported. The ingress type carries only a numeric CAN ID,
payload, length, and timestamp; it does not represent CAN FD, remote/error frame
flags, channel identity, or transport queue state. Use one monitor per ordered
source, and have adapters explicitly handle unsupported transport records.

Consumers should inspect health, model alarm, and coverage together. A downstream
response policy, if one is later required, needs its own authorization, review,
and implementation. This module's output provides observational evidence only.
