"""Install durable active-goal navigation, preserving historical branch checkpoint."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parents[2];out=base/'outputs';current=out/'START_HERE.md';archive=out/'checkpoint-history/START_HERE_before_autonomous_goal_20261023.md'
with archive.open('xb') as f:f.write(current.read_bytes())
root=out/'detector-engineering/autonomous';(root/'CHECKPOINT_RECEIPT.json').write_text(json.dumps(dict(archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),reason='User explicitly requested ongoing autonomous >70recall/F1 goal and overnightcontinuation; prior standardbranchstopping no longer ends overallwork'),indent=2)+'\n')
current.write_text('''# Active autonomous CAN detector improvement goal

The user explicitly authorized sustained independent research, engineering, strategy realignment, experienced Franklin advice and expert experiment briefs, with overnight continuation. The formal goal is ACTIVE. Poor experimental results close branches, not this goal. High Evolutionary is now intensive with no preset revision cap. Do not mistake the archived standard-mode branch stop for permission to end the overall effort.

Authoritative [goal contract](detector-engineering/autonomous/GOAL_CONTRACT.json), [strategy](detector-engineering/autonomous/STRATEGY.md), [experiment ledger](detector-engineering/autonomous/EXPERIMENT_LEDGER.json), and [coordinator state](detector-engineering/autonomous/COORDINATOR.json).

Success requires >70% original6family macro recall and >70% pooled positive-window recall/F1 simultaneously at one frozen operating point. Primary headline uses original attacks plus all3clean captures; full32original+derived pool also must meet recall/F1. All proposal metrics and per-family, sustained-target and clean-alert burden remain visible. No test-tuned cutoffs, cherry-picked populations, healthy unsupported labels or industry-grade claim from metric thresholds. Exposed ROAD is development evidence; external-decoder diagnostics alone cannot complete the evidence gate.

Continuation: active30minute heartbeat `improve-can-detector-continuously` in this chat. Computer and app must remain on for local work. Account/tool/resource limits can interrupt execution; preserve exact state and surface blockers honestly. Keep the heartbeat active despite failed experiments. Independent target verification or explicit user stop is required before disabling it.

Current experiment: [Franklin brief001](detector-engineering/autonomous/EXPERIMENT_BRIEF_001.json). Official decoder was already inside local road.zip. All105message layouts/664fields pass63,660exact provider-value checks; maxprovider/source timestampdifference1.907microseconds is documented, originalrawtimesunchanged. A42bit precision issue was fixed beforetraining. Seventeen new decoder/causality/network tests pass.

Implementation: `work/autonomous_detector/`. Three fixed configurations: raw-byte nonlinear context, decoded ownhistory, decoded nonlinear all-ID context. Same sampled benign fitting rows,20epochs, seeds42/43/44, frozen benign calibration. Decoded fields plus residualbytes preserve every activebit; masks/ages and earlier-row ordering prevent current/future leakage. Published decoder provenance overlaps evaluation captures and stays explicitly external diagnostic, never a train-only/physical-groundtruth or mathematical-upper-bound claim.

Numerical workers may be ACTIVE. Read the live ledger/coordinator status and verify expected process identity before any launch. The coordinator waits for preparation, runs a fitting-only pilot, trains9jobs serially with epoch checkpoints, and only launches the evaluator after a hash-bound reviewed release. Do not duplicate, kill or restart a healthy worker. Preserve partial checkpoints, source/model/input hashes and failures. If a worker fails, diagnose/resume or pivot—the overall goal remains active.

Franklin authors/challenges strategy and experiment prompts; separate critics verify methods/results. A weak-gain plateau triggers a substantive evidence-backed pivot rather than cutoff/width sweeps. Research must answer a decision tied to runnable detector work. CARLA, academic reports and presentations stay parked; original data/models/proposal artifacts remain unchanged. No advisor messaging, liveCAN transmission, paidcompute, power-setting changes or destructive cleanup is authorized.

The prior branch checkpoint and its score-based stopping decision are [archived](checkpoint-history/START_HERE_before_autonomous_goal_20261023.md), with [receipt](detector-engineering/autonomous/CHECKPOINT_RECEIPT.json). Historical scientific receipts remain unchanged.
''',encoding='utf-8')
print('Active autonomous goal checkpoint installed')
