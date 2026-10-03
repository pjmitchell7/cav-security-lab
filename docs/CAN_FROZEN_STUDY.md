# Run future CAN studies from a source snapshot

`scripts.run_frozen_can_study` copies the study implementation into a new output
directory before starting a study. Every variant and seed then loads that copied
implementation. This prevents ordinary edits to the development checkout during
the study from changing the files recorded as its implementation.

**Implementation status:** executed for the sequence repeat study (seeds 43 and
44) on September 23, 2026. Both runs and the study summary completed with child
exit code 0. The manifest records `copy_verified: true` and
`snapshot_unchanged: true`. The launcher therefore has execution evidence for
its normal successful path; interruption, abrupt termination, and failure
cleanup paths remain unverified.

The feature-comparison study completed all nine requested fits across ID-only, timing, and combined configurations. The launcher and child study both exited with code 0. The manifest records copy_verified: true and snapshot_unchanged: true. This provides normal-path execution evidence; interruption, abrupt termination, and failure-cleanup paths remain unverified.

## Plan first

From the repository, use its virtual environment to inspect a future study:

```powershell
.\.venv\Scripts\python.exe -B -m scripts.run_frozen_can_study `
  --data .\data\processed\car_hacking `
  --out .\runs\can\frozen-study-new
```

Replace the example data path with a prepared dataset containing `metadata.json`
and select a fresh output directory. Without `--run`, the helper prints its
configuration and child command and creates no output. `-B` also prevents Python
from creating bytecode files while loading the planning command.

Add `--run` only when training is intended. The flags and defaults match
`scripts.run_can_study`: all five variants (`dense`, `sequence`, `id`, `timing`,
`combined`); seeds 42, 43, and 44; 30 epochs; batch size 256; learning rate 0.001;
device `auto`; and two threads. The flags are `--variants`, `--seeds`, `--epochs`,
`--batch-size`, `--learning-rate`, `--device`, and `--threads`.

The wrapper uses the interpreter that launched it (`sys.executable`), so launch
it with the repository virtual environment when that is the intended dependency
environment. It does not create a new virtual environment or pin dependencies.

## What a run preserves

The output root is reserved exclusively and must be outside the prepared dataset.
An existing output directory is rejected even if a prior study failed.

| Path inside the output root | Evidence |
| --- | --- |
| `source/cavlab/` | Raw byte copies of `__init__.py`, `can_data.py`, `can_models.py`, `can_experiment.py`, and `can_reporting.py`. |
| `source/scripts/` | Raw byte copies of `__init__.py` and `run_can_study.py`. |
| `source_manifest.json` | SHA-256 hashes of original files before and after copying, copied files before execution, and snapshot contents after execution. |
| `launcher.json` | Configuration, launcher identity/hash, interpreter, command, child PID and exit code, execution state, source verification outcome, and timestamps. |
| `stdout.log`, `stderr.log` | Child study output when execution starts. |
| `results/` | The study's ledger, individual runs, and summaries. |

Before starting the child process, the wrapper requires the original hashes from
before copying, original hashes after copying, and copied file hashes to match.
A mismatch stops execution and preserves the partial snapshot and manifest.

The child starts with `source/` as its working directory, absolute data/results
paths, and `PYTHONPATH` replaced with the snapshot directory. External inherited
`PYTHONPATH` entries are not retained. Bytecode writes are disabled. Training data,
model outputs, and dependency packages are not copied into the source snapshot.
Use the ignored `runs/` directory for local run artifacts; do not add model or
dataset outputs to Git.

After the child finishes or the launcher handles an error/interruption, the
wrapper hashes the snapshot again, including added or missing files. If it differs
from the verified initial snapshot, the launcher records `invalid_source` and
returns exit code 3, even when the child study returned zero. Completed and partial
results remain available for investigation but do not have verified source
provenance. `launcher.json` preserves the child exit code independently of the
wrapper's exit code. A study failure with an unchanged snapshot returns 1; a
successful study with an unchanged snapshot returns 0.

## What the snapshot does not establish

This is an ordinary directory, without file locking or tamper resistance. Do not
edit it while the study runs. Hash comparisons establish agreement at the observed
boundaries; they cannot rule out an external edit that is restored between those
checks, or prove that every executed instruction matches files after arbitrary
external interference. A hard process termination or machine failure can also
leave a running ledger without final verification.

Caught errors or keyboard interruption trigger an attempt to stop the direct
child process. Abrupt launcher termination cannot run that cleanup and may leave
training alive. Descendant-process cleanup is not independently verified. This
helper preserves study evidence; it is not a process supervisor or a resource
isolation mechanism.

The prepared dataset remains external. Its existing per-run provenance checks
still matter. The snapshot does not pin Python, PyTorch, NumPy, drivers, hardware,
randomness behavior, or dataset files; preserve that evidence alongside the study.
If a Git revision is discoverable from a surrounding checkout, it remains context;
the copied raw source hashes identify the implementation used by this helper.

Repeated seeds share the same prepared capture splits. Preserving implementation
identity does not create independent captures or establish generalization to a
vehicle, a new bus, or an operational deployment.
