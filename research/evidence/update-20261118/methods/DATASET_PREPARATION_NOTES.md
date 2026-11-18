# Dataset preparation and reproduction limits

The JSON manifests record the exact original capture selections and Car Hacking end-time cuts. ROAD labels require both an inclusive published injection-interval match, measured from the first capture timestamp, and the metadata ID/payload-pattern match. Wildcards are preserved in the underlying project manifest. Four accelerator recordings lacked the frame-label metadata required by that rule.

This bundle identifies the source manifests and documents the chosen files; it does not distribute or relabel raw logs. Raw replay requires the dataset archives, the corresponding frozen parser and preprocessing snapshots, source-to-window mappings, and the recorded runtime dependencies. Those materials are not completely included here. The five-model benchmark and all engineering trials cannot be reproduced from this finite bundle alone.

Raw replay and experiment launch instructions are deliberately absent. The README commands are limited to integrity checks and a synthetic probability fixture. The component source files document feature and score definitions; they are not advertised as a standalone deployment.
