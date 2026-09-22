# Capture manifests

I keep dataset choices in a JSON manifest. A manifest has a `dataset` name and a `captures` list. Every capture needs a unique `id`, `path` relative to the manifest, `format`, `role`, and `family`.

`role` is `benign` or `attack`. Benign captures are divided into three contiguous ranges. Attack captures go only to test. A capture cannot overlap another manifest entry. The same vehicle dataset needs its own preparation and model runs; Car Hacking and ROAD are not mixed for training or calibration.

Supported formats:

| Format | Input | Labels |
| --- | --- | --- |
| `hcrl` | Car Hacking CSV with timestamp, hex CAN ID, DLC, payload bytes, and optional final T/R flag | T is attack; R or no flag is benign |
| `canonical` | CSV with `timestamp,can_id,dlc,data0,...,data7,label`; CAN ID and payload bytes are hex | `1`/`T` is attack; `0`/`R` is benign |
| `candump` | Classic `(timestamp) interface ID#PAYLOAD` lines | Intervals from `attack_intervals` in the manifest |

For `candump`, `attack_intervals` is a list of `[start_timestamp, end_timestamp]` pairs using the same clock as the log. I will derive and verify those intervals from ROAD's metadata for each capture; an empty interval list marks every frame benign and is unsuitable for an attack experiment.

`end_time_s` is an optional inclusive timestamp cutoff when a documented end-of-capture gap would otherwise be retained. I will decide that cutoff from the source log and record the edited manifest with the experiment. The preparation output includes a timing audit so large gaps and label distribution can be checked before training.

CAN IDs in canonical CSV are hexadecimal, with or without a `0x` prefix. A decimal-looking string such as `123` is interpreted as hexadecimal `0x123`. Timestamps must be monotonic within a capture. The converter rejects malformed rows rather than filling them with guessed values.
