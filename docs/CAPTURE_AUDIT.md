# Car Hacking capture-end audit

I downloaded the public HCRL archive from the [dataset page](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset). The four attack CSVs and the benign CSV converted from the supplied text log match the SHA-256 hashes in my preserved corrected-baseline run. The untouched raw inputs stay outside Git.

I scanned each capture in timestamp order before building timing features. The four attack files all continue at timestamp `1478200727.419470` after a gap. Each gap follows the last injected frame in its capture. I therefore set `end_time_s` to the timestamp immediately before that gap in `examples/car_hacking_manifest.json`.

| Capture | Last injected timestamp | Last timestamp kept | Gap before shared tail |
| --- | ---: | ---: | ---: |
| DoS | 1478200651.438389 | 1478200705.061203 | 22.358267 s |
| Fuzzy | 1478198177.328353 | 1478198187.937162 | 2539.482308 s |
| Gear | 1478195126.677102 | 1478195139.293625 | 5588.125845 s |
| RPM | 1478192970.835750 | 1478192982.484684 | 7744.934786 s |

The benign capture has no corresponding long gap; its largest observed interframe interval is 0.006452 s. The full local scan is saved as `data/raw/car_hacking/timing_audit.json`. This cutoff decision removes a shared capture-end artifact. It does not by itself establish that remaining timing features are free of label-correlated artifacts; that requires further review of attack and benign intervals before reporting model findings.
