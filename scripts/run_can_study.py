"""Plan or execute the fixed CAN model comparison in a fresh study directory.

Use ``python -m scripts.run_can_study --data PATH --out PATH`` to inspect the
plan. Add ``--run`` to train and summarize it. A failed study is preserved;
continuation requires a new output directory rather than overwriting evidence.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile


VARIANTS = ("dense", "sequence", "id", "timing", "combined")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path, value):
    """Replace the study ledger only after its complete new contents are saved."""
    contents = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=str(path.parent), prefix=".study-",
                                         suffix=".json", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _plan(args):
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("variants must be distinct")
    if len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed <= 4294967295 for seed in args.seeds):
        raise ValueError("seeds must be distinct unsigned 32-bit integers")
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("epochs, batch size, and thread count must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", args.device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")
    data = args.data.expanduser().resolve()
    output = args.out.expanduser().resolve()
    if not data.is_dir() or not (data / "metadata.json").is_file():
        raise ValueError("data must be a prepared dataset directory with metadata.json")
    if not data.name or not re.fullmatch(r"[A-Za-z0-9_.-]+", data.name):
        raise ValueError("prepared dataset directory name must be filename-safe")
    if data.name.lower() in {"summaries", "study.json"}:
        raise ValueError("prepared dataset directory name conflicts with study outputs")
    if output.exists():
        raise ValueError("study output already exists; choose a fresh --out directory")
    if data == output or data in output.parents:
        raise ValueError("study output must be outside the prepared dataset")
    runs = []
    summaries = []
    destinations = [output / "study.json"]
    for variant in args.variants:
        variant_dir = output / data.name / variant
        for seed in args.seeds:
            directory = variant_dir / "seed-{}".format(seed)
            destinations.append(directory)
            runs.append({"variant": variant, "seed": seed, "run_dir": str(directory),
                         "state": "planned"})
        summary_dir = output / "summaries" / variant
        destinations.append(summary_dir)
        summaries.append({"variant": variant, "runs_dir": str(variant_dir),
                          "output_dir": str(summary_dir), "state": "planned"})
    if len(set(destinations)) != len(destinations) or any(path.exists() for path in destinations):
        raise ValueError("all study destinations must be distinct and nonexisting")
    return {
        "schema_version": 1, "state": "planned", "phase": "planning",
        "created_at": _now(), "updated_at": _now(),
        "output_dir": str(output),
        "configuration": {"processed_dir": str(data), "variants": args.variants,
                          "seeds": args.seeds, "epochs": args.epochs,
                          "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                          "requested_device": args.device, "threads": args.threads},
        "runs": runs, "summaries": summaries,
        "notes": [
            "States describe execution progress, not model quality or independent validation.",
            "Each child run records the actual data, source, device, and protocol identities.",
            "Repeated seeds reuse the same data split and do not create independent capture evidence.",
            "A failure stops the study. Completed and partial evidence remain in this directory.",
        ],
    }


def _execute(study):
    output = Path(study["output_dir"])
    # Reserve the fresh study root before any child run can create artifacts.
    output.mkdir(parents=True, exist_ok=False)
    ledger = output / "study.json"
    current = None
    study.update(state="running", phase="initializing", started_at=_now(), updated_at=_now())
    _atomic_json(ledger, study)
    try:
        from cavlab.can_experiment import run_once
        from cavlab.can_reporting import summarize_runs, write_summary

        config = study["configuration"]
        for variant in config["variants"]:
            for item in (row for row in study["runs"] if row["variant"] == variant):
                current = item
                item.update(state="running", started_at=_now())
                study.update(phase="running_model", updated_at=_now())
                _atomic_json(ledger, study)
                run_once(Path(config["processed_dir"]), variant, item["seed"],
                         config["epochs"], config["batch_size"], config["learning_rate"],
                         config["requested_device"], Path(item["run_dir"]),
                         num_threads=config["threads"])
                item.update(state="completed", finished_at=_now())
                study["updated_at"] = _now()
                _atomic_json(ledger, study)
                current = None
            summary_item = next(row for row in study["summaries"] if row["variant"] == variant)
            current = summary_item
            summary_item.update(state="running", started_at=_now())
            study.update(phase="writing_summary", updated_at=_now())
            _atomic_json(ledger, study)
            summary = summarize_runs(Path(summary_item["runs_dir"]))
            paths = write_summary(summary, Path(summary_item["output_dir"]))
            summary_item.update(state="completed", finished_at=_now(), artifacts=paths)
            study["updated_at"] = _now()
            _atomic_json(ledger, study)
            current = None
        study.update(state="completed", phase="completed", finished_at=_now(), updated_at=_now())
        _atomic_json(ledger, study)
    except BaseException as error:
        state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        details = {"state": state, "error": str(error), "error_type": type(error).__name__,
                   "finished_at": _now()}
        if current is not None:
            current.update(details)
        study.update(details)
        study["updated_at"] = _now()
        _atomic_json(ledger, study)
        raise
    print("Completed study: {}".format(ledger), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Plan or execute a reproducible CAN model study")
    parser.add_argument("--data", type=Path, required=True, help="prepared dataset directory")
    parser.add_argument("--out", type=Path, required=True, help="new study output directory")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="execute the plan; omission prints it only")
    args = parser.parse_args()
    try:
        study = _plan(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(study, indent=2, allow_nan=False), flush=True)
    if args.run:
        _execute(study)
    else:
        print("Plan only. No output was written. Add --run to execute this study.", flush=True)


if __name__ == "__main__":
    main()
