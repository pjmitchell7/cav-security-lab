"""Frozen external-minus-original-prior reverse component qualification.

No numerical imports, files, fitting, model selection, or execution authority.
Injected dependencies are unchanged authenticated012/018 components. This score
is a signed contrast, NOT proper predictive NLL or an attack probability.
"""
from array import array
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct

QUERY=208
BIT=19

def need(ok,message):
    if not ok: raise ValueError(message)

@dataclass(frozen=True)
class Evidence:
    source_row:int
    state:object  # None means target not transmitted; never infer from padding.
    score:object
    resolved:bool
    full_nll:object
    prior_nll:object
    status:int

def evidence(row,state,geometry,full_available,prior_available,full_nll,prior_nll,status):
    need(type(row)is int and row>=0 and type(status)is int and 0<=status<=255,'Row/status')
    need(all(type(v)is bool for v in (geometry,full_available,prior_available)),'Explicit availability')
    need(type(state)is int and state in (0,1),'Physical state bit')
    resolved=geometry and full_available and prior_available
    f=float(full_nll); p=float(prior_nll)
    if resolved:
        need(math.isfinite(f) and math.isfinite(p) and f>=0 and p>=0,'Available proper bit losses finite')
        e=f-p  # Exactly one represented-F64 subtraction, no reassociation/clipping.
        need(math.isfinite(e),'Finite signed contrast')
    else:e=None
    return Evidence(row,state if geometry else None,e,resolved,f if math.isfinite(f) else None,
                    p if math.isfinite(p) else None,status)

class Calibration:
    def __init__(self,captures,expected_matching):
        need(len(captures)==2 and len(set(captures))==2,'Two complete original benign captures')
        need(set(expected_matching)==set(captures),'Explicit all-matching census')
        need(all(type(n)is int and n>=0 for n in expected_matching.values()),'Exact census integers')
        self.captures=tuple(captures);self.expected=dict(expected_matching)
        self.counts=Counter();self.finished=set();self.values=array('d');self.frozen=False
    def append(self,capture,item,*,positive):
        need(not self.frozen and capture in self.expected and capture not in self.finished,'Open original calibration')
        need(type(positive)is bool and not positive,'All calibration source labels must be zero')
        need(isinstance(item,Evidence),'Evidence DTO')
        self.counts[capture]+=1;need(self.counts[capture]<=self.expected[capture],'No dropped/extra matching rows')
        if item.resolved:self.values.append(item.score)
    def close_capture(self,capture,raw_rows,expected_raw_rows,positive_source_rows):
        need(capture in self.expected and capture not in self.finished,'Close once')
        need(raw_rows==expected_raw_rows and positive_source_rows==0 and self.counts[capture]==self.expected[capture],
             'Entire calibration source, including nonfocal/tail labels')
        self.finished.add(capture)
    def freeze(self):
        need(not self.frozen and self.finished==set(self.captures),'Both whole captures before freeze')
        self.frozen=True;values=sorted(self.values);n=len(values)
        rank=(99*(n-1)+99)//100 if n else None;qualified=n>=100
        cut=values[rank] if qualified else None
        h=hashlib.sha256()
        for v in values:h.update(struct.pack('<d',v))
        return dict(schema='context020-frozen-cut-v1',qualified=qualified,n=n,rank=rank,cut=cut,
                    cut_hex=cut.hex() if cut is not None else None,
                    below=sum(x<cut for x in values) if qualified else None,
                    ties=sum(x==cut for x in values) if qualified else None,
                    above=sum(x>cut for x in values) if qualified else None,
                    sorted_f64_sha256=h.hexdigest(),matching=sum(self.counts.values()),
                    unresolved=sum(self.counts.values())-n,captures=list(self.captures))

def decision(item,frozen):
    need(isinstance(item,Evidence),'Evidence DTO')
    if not item.resolved or not frozen['qualified']:return 'unresolved'
    cut=frozen['cut'];need(math.isfinite(cut) and cut.hex()==frozen['cut_hex'],'Frozen F64 point')
    return 'cross' if item.score>cut else ('tie' if item.score==cut else 'noncross')

class Accounting:
    """All matching-ID rows; unresolved positives are misses/background warnings."""
    def __init__(self):self.cells=Counter();self.events={}
    def append(self,item,frozen,*,positive,sustained=False):
        need(type(positive)is bool and type(sustained)is bool and (not sustained or positive),'Annotation subset')
        d=decision(item,frozen);state='UNKNOWN_STATE' if item.state is None else ('ON' if item.state else 'OFF')
        for group in ('all','positive' if positive else 'background')+(('sustained',) if sustained else ()):
            for s in ('ALL',state): self.cells[group,s,d]+=1
    def counts(self,group='all',state='ALL'):
        c=self.cells[group,state,'cross'];t=self.cells[group,state,'tie'];n=self.cells[group,state,'noncross'];u=self.cells[group,state,'unresolved']
        return dict(n=c+t+n+u,cross=c,noncross=t+n,ties=t,unresolved=u)
    def report(self):
        return {g:{s:self.counts(g,s) for s in ('ALL','OFF','ON','UNKNOWN_STATE')}
                for g in ('all','positive','background','sustained')}

def component_gates(clean_reports,direction_reports):
    need(len(clean_reports)==3 and set(direction_reports)=={'reverse_light_off','reverse_light_on'},'Fixed cohorts')
    clean={}
    for capture,r in clean_reports.items():
        for key in ('n','cross','noncross','ties','unresolved'):
            need(r['all']['ALL'][key]==sum(r['all'][s][key] for s in ('OFF','ON','UNKNOWN_STATE')),
                 'Clean ALL equals transmitted OFF+ON+UNKNOWN_STATE')
        states={}
        for s in ('ALL','OFF','ON'):
            x=r['all'][s];states[s]=('NOT_OBSERVED' if x['n']==0 else 'PASS' if 100*(x['cross']+x['unresolved'])<=x['n'] else 'FAIL')
        clean[capture]=states
    recall={}
    for family,r in direction_reports.items():
        recall[family]={}
        for group in ('positive','sustained'):
            x=r[group]['ALL'];recall[family][group]=('NOT_OBSERVED' if not x['n'] else 'PASS' if 10*x['cross']>7*x['n'] else 'FAIL')
    statuses=[x for r in clean.values() for x in r.values()]+[x for r in recall.values() for x in r.values()]
    return dict(clean=clean,recall=recall,component_necessary_gates_pass=all(x=='PASS' for x in statuses),
                whole_detector_qualified=False,global70_verified=False)

class Events:
    """Inclusive publisher intervals, first positive ANY-ID onset, union sustained."""
    def __init__(self,intervals,first_source_timestamp):
        need(type(first_source_timestamp) in (int,float) and math.isfinite(first_source_timestamp),'First whole-source timestamp')
        self.origin=float(first_source_timestamp)
        self.intervals=tuple((float(a),float(b)) for a,b in intervals)
        need(all(math.isfinite(a) and math.isfinite(b) and a<=b for a,b in self.intervals),'Intervals')
        self.onsets=[None]*len(self.intervals);self.first_cross=[None]*len(self.intervals)
    def annotate_after_prediction(self,timestamp,positive):
        need(math.isfinite(timestamp) and type(positive)is bool,'Post-prediction source annotation')
        membership=[]
        for i,(a,b) in enumerate(self.intervals):
            inside=a<=timestamp-self.origin<=b;membership.append(inside)
            if positive and inside and self.onsets[i] is None:self.onsets[i]=timestamp
        return tuple(membership)
    def sustained(self,timestamp,positive):
        return positive and any(a<=timestamp-self.origin<=b and onset is not None and timestamp>=onset+1.
                               for (a,b),onset in zip(self.intervals,self.onsets))

def canonical_contrast(legitimate,injected):
    """Each e is rounded first, THEN subtract; never reassociate018 contrasts.

    Exact Fraction check covers arithmetic on saved F64 loss atoms only, not
    uncertainty of underlying logits/logarithms or statistical uncertainty.
    A differing exact-input/rounded-point sign is numerical ambiguity.
    """
    if not legitimate.resolved or not injected.resolved:
        return dict(delta=None,sign='UNRESOLVED',exact_input_sign=None)
    delta=injected.score-legitimate.score
    need(math.isfinite(delta),'Finite canonical contrast')
    exact=((Fraction(injected.full_nll)-Fraction(injected.prior_nll))-
           (Fraction(legitimate.full_nll)-Fraction(legitimate.prior_nll)))
    sign=lambda x:1 if x>0 else -1 if x<0 else 0
    point_sign=sign(delta);exact_sign=sign(exact)
    classification=('POSITIVE' if point_sign>0 else 'NEGATIVE' if point_sign<0 else 'TIE')
    if point_sign!=exact_sign:classification='NUMERICALLY_AMBIGUOUS'
    return dict(delta=delta,sign=classification,exact_input_sign=exact_sign)

class FixedContextBridge:
    """Current DTO to accepted018 interleaved<=64pair/128context geometry.

    Caller injects unchanged018 swap_target; source/model authentication and
    13508-link reconciliation remain caller obligations. No files or retention
    beyond the bounded pair batch; emit receives one complete pair dictionary.
    """
    def __init__(self,np,raw_helpers,projection,bank,legacy,swap_target,emit,check):
        self.np=np;self.raw=raw_helpers;self.projection=projection;self.bank=bank
        self.legacy=legacy;self.swap_target=swap_target;self.emit=emit;self.check=check
        self.pending=[];self.pairs=0;self.counts=Counter();self.counterfactual_rows=0
    def add(self,pair,left,right):
        need(pair.can_id==208 and pair.previous_row==left['evidence'].source_row and
             pair.positive_row==right['evidence'].source_row,'Exact018 linked source coordinates/currentDTO')
        need(left['evidence'].state==pair.previous_target_value and right['evidence'].state==pair.positive_target_value,
             'Transmitted target states match pair')
        self.pending.append((pair,left,right))
        if len(self.pending)==64:self.flush()
    def flush(self):
        if not self.pending:return
        self.check();np=self.np
        contexts=[o['snapshot'] for pair,left,right in self.pending for o in (left,right)]
        packed=self.raw.stack_snapshots(contexts,len(self.projection.vocabulary))
        _,flags=self.bank.mandatory_warning(packed,self.legacy)
        actual=self.projection.score(208,packed,flags)
        values=[v for pair,left,right in self.pending for v in (pair.positive_target_value,pair.previous_target_value)]
        alternate=self.swap_target(np,packed,208,values)
        swapped=self.projection.score(208,alternate,flags)
        need(np.array_equal(actual['resolved'],swapped['resolved']) and
             np.array_equal(actual['context'],swapped['context']) and
             np.array_equal(actual['source_row'],swapped['source_row']),
             'Only target changes, never context/source/availability')
        def item(scored,i):
            return evidence(int(scored['source_row'][i]),int(scored['state'][i]),bool(scored['geometry'][i]),
                            bool(scored['resolved'][i,0]),bool(scored['resolved'][i,2]),
                            float(scored['bit_losses']['full'][i,0]),float(scored['bit_losses']['prior'][i,0]),int(scored['status'][i]))
        for i,(pair,left,right) in enumerate(self.pending):
            self.check();a,b=2*i,2*i+1
            la,ia=item(actual,a),item(swapped,a)
            li,ii=item(swapped,b),item(actual,b)
            need(la.source_row==ia.source_row==pair.previous_row and li.source_row==ii.source_row==pair.positive_row,
                 'Interleaved paired geometry source order')
            need((la.state,ia.state,li.state,ii.state)==(pair.previous_target_value,pair.positive_target_value,
                 pair.previous_target_value,pair.positive_target_value),'Both fixed-context target orientations')
            comparisons=dict(actual_transmission_descriptive=canonical_contrast(left['evidence'],right['evidence']),
                             legitimate_context=canonical_contrast(la,ia),injected_context=canonical_contrast(li,ii))
            for name,result in comparisons.items():self.counts[name,result['sign']]+=1
            self.emit(dict(previous_row=pair.previous_row,positive_row=pair.positive_row,
                           previous_timestamp=pair.previous_timestamp,positive_timestamp=pair.positive_timestamp,
                           equal_target=pair.equal_target,timedelta=pair.timedelta,comparisons=comparisons,
                           fixed_context_scores=[la.score,ia.score,li.score,ii.score],
                           fixed_context_losses=[(x.full_nll,x.prior_nll) for x in (la,ia,li,ii)]))
            self.pairs+=1
        self.counterfactual_rows+=2*len(contexts);self.pending.clear();self.check()
    def finish(self):
        self.flush()
        return dict(pairs=self.pairs,counterfactual_rows=self.counterfactual_rows,
                    sign_counts={name:{s:self.counts[name,s] for s in ('POSITIVE','NEGATIVE','TIE','UNRESOLVED','NUMERICALLY_AMBIGUOUS')}
                                 for name in ('actual_transmission_descriptive','legitimate_context','injected_context')},
                    arithmetic='(Lfull_injected-Lprior_injected) minus (Lfull_legitimate-Lprior_legitimate), each F64 e formed first',
                    actual_replay_qualification=False)

def replay_capture(np,raw_helpers,projection,bank,legacy,frames,binding,*,check,on_evidence,on_pair,
                   old_projection_check,linkage_module,snapshot_one):
    """Injected chronological512/128 adapter; no files/model assembly/ownership.

    on_evidence(item, raw_frame, sustained) receives labels ONLY after scoring.
    old_projection_check verifies unchanged012 source/status/predictions.
    on_pair(pair, previous_record, current_record) must use unchanged018 bounded
    target-swap scorer for BOTH fixed contexts. This adapter does not substitute
    actual-context differences for target preference or certify pair replay.
    """
    need(len(frames)==binding['raw_rows'] and binding['derived'] is False,'Whole fixed original capture')
    need(binding['role'] in ('benign','attack'),'Original clean/reverse only')
    need(binding['role']=='benign' or binding['primary_query']==208,'Six reverse captures only')
    builder=raw_helpers.CausalSnapshots(projection.vocabulary,binding['capture'],fit_counts=False)
    link=linkage_module.Linkage(primary_query=208,target_mask=1<<19)
    need(len(frames)>0,'Nonempty authenticated original capture')
    events=Events(binding['attack_intervals'],float(frames[0]['timestamp']))
    last=None;matching=positive=0
    for start in range(0,len(frames),512):
        check();pending=[];observations={}
        for ordinal in range(start,min(start+512,len(frames))):
            f=frames[ordinal];q=int(f['can_id'])
            snap=builder.observe(f['timestamp'],f['can_id'],f['dlc'],f['payload'],ordinal,emit=q==208)
            if snap is not None:pending.append(snap)
        for offset in range(0,len(pending),128):
            check();packed=raw_helpers.stack_snapshots(pending[offset:offset+128],len(builder.vocab))
            _,flags=bank.mandatory_warning(packed,legacy);scored=projection.score(208,packed,flags)
            old_projection_check(scored)
            for i,row in enumerate(scored['source_row']):
                full=float(scored['bit_losses']['full'][i,0]);prior=float(scored['bit_losses']['prior'][i,0])
                item=evidence(int(row),int(scored['state'][i]),bool(scored['geometry'][i]),
                              bool(scored['resolved'][i,0]),bool(scored['resolved'][i,2]),full,prior,int(scored['status'][i]))
                observations[int(row)]=dict(evidence=item,snapshot=snapshot_one(np,packed,i),scored_012=(tuple(map(float,scored['scores'][i])),tuple(map(bool,scored['resolved'][i]))))
        # All source annotations and pair linkage follow unchanged predictor calls.
        for ordinal in range(start,min(start+512,len(frames))):
            if ordinal%128==0:check()
            f=frames[ordinal];label=int(f['label']);stamp=float(f['timestamp']);q=int(f['can_id'])
            events.annotate_after_prediction(stamp,label>0)
            if binding['role']=='benign':need(label==0,'Every clean/calibration raw label including tail zero')
            frame=linkage_module.Frame(ordinal,stamp,q,int(f['dlc']),bytes(f['payload']),label)
            d=link.consume_after_prediction(frame)
            if q==208:
                need(ordinal in observations,'Every matching opportunity scored, no DLC drop')
                current=observations[ordinal];matching+=1;positive+=int(label>0)
                on_evidence(current['evidence'],f,events.sustained(stamp,label>0))
                if d is not None and d.pair is not None:
                    need(last is not None and last['evidence'].source_row==d.pair.previous_row,'Nearest linked context retained')
                    on_pair(d.pair,last,current)
                last=current
    need(builder.next_row==len(frames),'Full source exhausted')
    need(matching==binding['matching_query208'],'Authenticated matching-ID census')
    return dict(raw_rows=len(frames),matching_query208=matching,positive_query208=positive,
                linkage=link.summary(),any_id_onsets=events.onsets,
                fixed_context_counterfactuals_verified=False,execution_admission=False)
