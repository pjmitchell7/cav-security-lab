"""Invented stdlib tests only; no NumPy, files, model or recording reads."""
import math
from context_transport_020_v2 import evidence,Calibration,decision,Accounting,Events,component_gates,canonical_contrast

def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('mutation accepted')

def run():
    # Genuine proper-Bernoulli reversal: qON=.4, priorON=.1. Raw prefers
    # OFF (.6>.4), while prior-relative score makes ON less anomalous.
    on=evidence(0,1,True,True,True,-math.log(.4),-math.log(.1),48)
    off=evidence(1,0,True,True,True,-math.log(.6),-math.log(.9),48)
    assert on.full_nll>off.full_nll and on.score<off.score
    assert canonical_contrast(on,off)['sign']=='POSITIVE'
    # Separate exact negative-cut case.
    a=evidence(0,1,True,True,True,.7,1.7,48)
    b=evidence(1,0,True,True,True,.8,.2,48)
    assert a.score==-1. and b.score==.8-.2 and a.full_nll<b.full_nll
    c=Calibration(('a','b'),{'a':50,'b':52})
    for capture,n in [('a',50),('b',52)]:
        for i in range(n):
            # 100 resolved scores all -1; unavailable context cannot pool fallback0.
            x=a if i<50 else evidence(i,1,True,False,True,0.,1.,16)
            c.append(capture,x,positive=False)
        c.close_capture(capture,n,n,0)
    frozen=c.freeze();assert frozen['cut']==-1. and frozen['n']==100 and frozen['ties']==100 and frozen['unresolved']==2
    assert decision(a,frozen)=='tie' and decision(b,frozen)=='cross'
    unknown=evidence(3,1,False,False,False,math.nan,math.nan,0)
    assert unknown.state is None and decision(unknown,frozen)=='unresolved'
    reject(lambda:c.append('a',a,positive=False));reject(lambda:evidence(0,1,True,True,True,math.inf,1.,0))
    reject(lambda:Calibration(('a','a'),{'a':1}))
    small=Calibration(('a','b'),{'a':1,'b':1})
    for name in ('a','b'):small.append(name,a,positive=False);small.close_capture(name,1,1,0)
    assert not small.freeze()['qualified']
    # Unknown backgrounds are warnings, unsupported positives stay misses.
    accounting=Accounting();accounting.append(unknown,frozen,positive=True,sustained=True)
    accounting.append(unknown,frozen,positive=False)
    accounting.append(a,frozen,positive=False)
    report=accounting.report()
    assert report['positive']['ALL']==dict(n=1,cross=0,noncross=0,ties=0,unresolved=1)
    assert report['all']['UNKNOWN_STATE']['n']==2
    events=Events(((0.,3.),(1.,4.)),100.)
    events.annotate_after_prediction(100.,False) # FIRST source, not first focal.
    events.annotate_after_prediction(100.5,True) # ANY-ID, not necessarily query208.
    events.annotate_after_prediction(101.,True)
    assert events.onsets==[100.5,101.]
    assert not events.sustained(101.49,True) and events.sustained(101.5,True)
    assert events.sustained(104.,True) and not events.sustained(104.01,True)
    assert not events.sustained(105.,True) and not events.sustained(102.,False)
    # Exact <=1% and strict >70%, not rounded displayed rates.
    def table(n,cross=0,u=0):return dict(n=n,cross=cross,noncross=n-cross-u,ties=0,unresolved=u)
    def clean_cells(off,on,unknown):
        all_={k:off[k]+on[k]+unknown[k] for k in off}
        return {'all':{'ALL':all_,'OFF':off,'ON':on,'UNKNOWN_STATE':unknown}}
    clean={name:clean_cells(table(100,1),table(100,1),table(0)) for name in ('a','b','c')}
    directions={name:{g:{'ALL':table(10,8)} for g in ('positive','sustained')} for name in ('reverse_light_off','reverse_light_on')}
    assert component_gates(clean,directions)['component_necessary_gates_pass']
    clean['a']=clean_cells(table(991),table(9,1),table(0))
    assert not component_gates(clean,directions)['component_necessary_gates_pass']
    clean['a']=clean_cells(table(991),table(9),table(0))
    assert component_gates(clean,directions)['component_necessary_gates_pass']
    clean['a']=clean_cells(table(990),table(9),table(1,0,1))
    assert component_gates(clean,directions)['clean']['a']['ALL']=='PASS'
    assert clean['a']['all']['UNKNOWN_STATE']['unresolved']==1
    clean['a']=clean_cells(table(100),table(0),table(0))
    assert component_gates(clean,directions)['clean']['a']['ON']=='NOT_OBSERVED'
    directions['reverse_light_on']['sustained']['ALL']=table(10,7)
    assert component_gates(clean,directions)['recall']['reverse_light_on']['sustained']=='FAIL'
    bad={k:v for k,v in clean.items()};bad['a']=clean_cells(table(100),table(9),table(0));bad['a']['all']['ALL']['n']+=1
    reject(lambda:component_gates(bad,directions))
    assert canonical_contrast(unknown,a)['sign']=='UNRESOLVED'
    assert canonical_contrast(a,a)['sign']=='TIE'
    return dict(passed=True,scope='Pure signed score, frozen pool, opportunity accounting and exact component gates only; injected adapter unrun')

if __name__=='__main__':print(run())
