"""Execution-only wrapper: coalesce read-only recursive budget inventories.

The accepted chunked evaluator retains every scientific operation and gate.
No numerical imports or execution occur until its owned execute() path. A new
exact root release and independent wrapper source review are mandatory.
"""
import argparse
import importlib
import json
from pathlib import Path
import time
from reference_002 import ROOT,DEFAULT,Budget as ReferenceBudget,read,sha,check_review
from run_owned_audit import resources
from resource_budget_002 import check_budget

BASE=Path(__file__).with_name('evaluate_002_chunked.py').resolve()
BASE_SHA='f3f077b4314172088ecb55918e32f0e0c286f1666aea07b3b054e77dbbeb3ee7'
WRAPPER_REVIEW=ROOT/'CHUNKED_GUARD_WRAPPER_SOURCE_ACCEPTANCE_002.json'
AMENDMENT=ROOT/'EXECUTION_PHASE_AMENDMENT_002_v3.json'


class GuardedBudget(ReferenceBudget):
    """Cheap limits every call; full inventories at most once/5sec unless forced.

    Returned cumulative_storage is the last full inventory (possibly up to five
    seconds old) on read-only calls. Every nonzero reservation is checked fresh;
    no caller can allocate from cached accounting. Existing write/reserve_write
    functions retain their own unconditional full inventories unchanged.
    """
    def __init__(self,out,clock=None,availability=None,inventory=None):
        super().__init__(out)
        self.clock=time.monotonic if clock is None else clock
        self.started=self.clock()
        self.availability=resources if availability is None else availability
        self.inventory=check_budget if inventory is None else inventory
        self.last_inventory=None;self.storage=None

    def check(self,planned_extra_bytes=0,force=False):
        now=self.clock()
        if now-self.started>7200:raise RuntimeError('Two-hour owned phase limit')
        parent=self.out
        while not parent.exists():parent=parent.parent
        observed=self.availability(parent)
        # Nonzero (including malformed) reservations always go to the original
        # helper for its strict validation, never to a cached read-only success.
        if force or type(planned_extra_bytes) is not int or planned_extra_bytes!=0 or self.last_inventory is None or now-self.last_inventory>=5:
            storage=self.inventory(DEFAULT,planned_extra_bytes=planned_extra_bytes)
            self.storage=storage;self.last_inventory=self.clock()
        return dict(availability=observed,cumulative_storage=self.storage)


def preflight(review):
    own=Path(__file__).resolve();tests=own.with_name('test_evaluate_002_chunked_guarded.py')
    required=[own,tests,BASE]
    if sha(BASE)!=BASE_SHA:raise ValueError('Exact accepted base chunked CLI required')
    # This validates the root's method, source and independent-receipt hashes;
    # the unchanged evaluator repeats its original complete release gates.
    check_review(review,required,'evaluate-chunked')
    release=read(review);receipt=read(WRAPPER_REVIEW)
    if release.get('review_receipts',{}).get(str(WRAPPER_REVIEW))!=sha(WRAPPER_REVIEW):
        raise ValueError('Independent wrapper review must be root-release bound')
    if (receipt.get('passed') is not True or receipt.get('source_sha256')!=sha(own) or
        receipt.get('test_sha256')!=sha(tests) or receipt.get('base_cli_sha256')!=BASE_SHA):
        raise ValueError('Exact independent wrapper source review required')


def execute(args):
    preflight(args.review)
    base=importlib.import_module('evaluate_002_chunked')
    original=base.Budget;instances=[]
    class OwnedGuardedBudget(GuardedBudget):
        def __init__(self,out):
            super().__init__(out);instances.append(self)
            # Constructed by unchanged base.execute only inside its shared lease.
            self.check(force=True)
    try:
        base.Budget=OwnedGuardedBudget
        try:return base.execute(args)
        finally:
            # Original terminal writes already reserve freshly while owned.
            # This adds a fresh resource-only check after return/failure; it
            # never claims a lease, touches arrays or writes an output itself.
            for budget in instances:budget.check(force=True)
    finally:base.Budget=original


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('--experiment',default=str(DEFAULT));result.add_argument('--out',required=True)
    result.add_argument('--review',required=True);result.add_argument('--execution-amendment',default=str(AMENDMENT))
    result.add_argument('--stage',choices=('calibration-chunk','finalize-calibration','test-chunk','aggregate-capture','finalize'),required=True)
    result.add_argument('--capture');result.add_argument('--chunk',type=int)
    return result


if __name__=='__main__':print(json.dumps(execute(parser().parse_args())))
