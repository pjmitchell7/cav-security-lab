"""Independent011 saved sufficient-statistic arithmetic; stdlib, no inference.

Shared codec may decode artifacts. Production reducers/gates are NEVER called.
One-ULP accumulation envelopes cannot turn strict inequalities into advancement.
"""
from fractions import Fraction
import math
FIT=('ambient_dyno_drive_winter','ambient_dyno_exercise_all_bits','ambient_dyno_idle_radio_infotainment','ambient_dyno_reverse')
PARTITIONS=('BYTE','WORD_LE','WORD_BE')
ARMS=('null_native','context_native','context_bits')
GROUPS=('full','count_floor_failure','range_only_failure','old_optimistic_pass','raw_bit_novel','codeword_novel')

def need(ok,message):
    if not ok:raise ValueError(message)

def integer(value):return type(value) is int and value>=0

def loss(value):return type(value) in (float,int) and math.isfinite(value) and value>=0

def rounded_sum(values):
    exact=sum((Fraction.from_float(float(value)) for value in values),Fraction())
    result=float(exact);need(math.isfinite(result),'Finite exact-rational accumulation')
    # math.fsum may double-round one bit on some builds. This envelope is ONLY
    # for accumulated losses; counts, zeros, empty strata and gates stay exact.
    bound=0. if result==0 else math.ulp(result)
    return result,(math.nextafter(max(0.,result-bound),-math.inf) if result else 0.,math.nextafter(result+bound,math.inf) if result else 0.)

def interval_mean(intervals,count):
    low=float(sum((Fraction.from_float(x[0]) for x in intervals),Fraction())/count)
    high=float(sum((Fraction.from_float(x[1]) for x in intervals),Fraction())/count)
    return max(0.,math.nextafter(low,-math.inf)),math.nextafter(high,math.inf)

def close_loss(actual,expected):
    need(loss(actual) and loss(expected),'Finite duplicated loss')
    if expected==0:need(actual==0,'Exact zero retained')
    else:need(abs(actual-expected)<=math.ulp(float(expected)),'Duplicate loss differs beyond one-ULP reconstruction allowance')


def reconstruct(records_by_key,provider,raw):
    """ALL complete decoded queries -> independent capture/class reports."""
    expected={(part,q) for part in PARTITIONS for q in provider.vocabulary}
    need(set(records_by_key)==expected,'Every class/query exactly once')
    classes=[];intervals={}
    for partition in PARTITIONS:
        captures=[]
        for heldout in FIT:
            totals={name:{arm:[] for arm in ARMS} for name in GROUPS};bits={name:0 for name in GROUPS};opps=dict(bits);available=dict(bits)
            knownrows=raw[heldout]['known_query_rows'];knownrows={int(k):v for k,v in knownrows.items()}
            need(set(knownrows)==set(provider.vocabulary) and all(integer(n) for n in knownrows.values()),'Complete known query rows')
            need(sum(knownrows.values())+raw[heldout]['unknown_rows']==raw[heldout]['raw_rows'],'Known/unknown rows retain DLC0 frames')
            for query in provider.vocabulary:
                rows=records_by_key[(partition,query)]
                need(tuple(row['capture'] for row in rows)==FIT,'Four canonical heldouts')
                row=rows[FIT.index(heldout)];train=tuple(c for c in FIT if c!=heldout)
                need(tuple(row['fitroles'])==train and tuple(r['field'] for r in row['records'])==provider.fields(query,partition),'Canonical complete head inventory/roles')
                for record in row['records']:
                    field=record['field'];model=record['model'];result=record['losses'];width=len(field.bits)
                    need(model.target==field and model.fitroles==train and model.operational_evidence_certified is False,'Same target and excluded heldout')
                    need(integer(result['rows']) and result['rows']<=knownrows[query] and set(result['groups'])==set(GROUPS),'Bounded complete head losses')
                    full=result['groups']['full']['opportunities'];need(full==result['rows'],'Full head population')
                    need(sum(result['groups'][name]['opportunities'] for name in GROUPS[1:4])==full,'Old strata exactly partition head rows')
                    for name in GROUPS:
                        g=result['groups'][name];n=g['opportunities'];a=g['prediction_available'];reasons=g['unavailable_by_reason']
                        need(integer(n) and n<=full and integer(a) and a<=n and g['active_bits']==width*n and set(reasons)=={'1','2','3'} and all(integer(v) for v in reasons.values()) and a+sum(reasons.values())==n,'Exact head stratum bits/availability')
                        need(model.fit_available or a==0,'Rejected model cannot predict')
                        need(set(g['total_nll'])==set(ARMS) and all(loss(v) for v in g['total_nll'].values()),'Finite all-arm sufficient losses')
                        if model.parent is None:need(g['total_nll']['null_native']==g['total_nll']['context_native'],'NULL native arms are exact same distribution')
                        if not model.fit_available:need(len(set(g['total_nll'].values()))==1,'Unavailable model uses exact shared prior in ALLarms')
                        bits[name]+=width*n;opps[name]+=n;available[name]+=a
                        for arm in ARMS:totals[name][arm].append(g['total_nll'][arm])
            unknown=raw[heldout]['unknown_active_bits'];need(integer(unknown) and unknown<=64*raw[heldout]['unknown_rows'],'Unknown activebit bounds')
            groups={}
            for name in GROUPS:
                extra=unknown if name in ('full','count_floor_failure','raw_bit_novel','codeword_novel') else 0
                count=bits[name]+extra;values={};means={}
                for arm in ARMS:
                    value,envelope=rounded_sum(totals[name][arm]+[extra*math.log(2.)]);values[arm]=value;means[arm]=value/count if count else None
                    intervals[(partition,heldout,name,arm)]=(max(0.,math.nextafter(envelope[0]/count,-math.inf)),math.nextafter(envelope[1]/count,math.inf)) if count else None
                groups[name]=dict(active_bits=count,total_nll=values,nll_per_bit=means,known_head_opportunities=opps[name],prediction_available_known_head_opportunities=available[name],unknown_active_bits=extra)
            need(groups['full']['active_bits']==raw[heldout]['raw_active_bits'] and sum(groups[n]['active_bits'] for n in GROUPS[1:4])==raw[heldout]['raw_active_bits'],'Complete capture bits/strata conserved')
            need(raw[heldout]['raw_active_bits']==64*raw[heldout]['raw_rows'],'Declared fixed all-DLC8 population')
            for arm in ARMS:
                parts=math.fsum(groups[n]['total_nll'][arm] for n in GROUPS[1:4]);need(math.isclose(parts,groups['full']['total_nll'][arm],rel_tol=1e-12,abs_tol=1e-12),'Head-group reduction loss conservation only')
            captures.append(dict(capture=heldout,partition=partition,fitroles=tuple(c for c in FIT if c!=heldout),raw_rows=raw[heldout]['raw_rows'],raw_active_bits=raw[heldout]['raw_active_bits'],unknown_rows=raw[heldout]['unknown_rows'],unknown_active_bits=unknown,groups=groups,operational_evidence_certified=False))
        nonempty=[r for r in captures if r['groups']['range_only_failure']['active_bits']>0]
        full={arm:math.fsum(r['groups']['full']['nll_per_bit'][arm] for r in captures)/4 for arm in ARMS}
        ranges={arm:math.fsum(r['groups']['range_only_failure']['nll_per_bit'][arm] for r in nonempty)/len(nonempty) if nonempty else None for arm in ARMS}
        controls=('null_native','context_bits')
        improves_full=all(full['context_native']<full[arm] for arm in controls)
        improves_range=len(nonempty)>=2 and all(ranges['context_native']<ranges[arm] for arm in controls)
        concentration=all(r['groups'][name]['nll_per_bit']['context_native']<=r['groups'][name]['nll_per_bit'][arm]+math.log(4.) for r in captures for name in ('full','range_only_failure') if r['groups'][name]['active_bits'] for arm in controls)
        witnesses=tuple(r['capture'] for r in captures if r['groups']['range_only_failure']['prediction_available_known_head_opportunities']>=64)
        point=improves_full and improves_range and concentration and len(witnesses)>=2
        full_i={arm:interval_mean([intervals[(partition,c,'full',arm)] for c in FIT],4) for arm in ARMS}
        range_i={arm:interval_mean([intervals[(partition,r['capture'],'range_only_failure',arm)] for r in nonempty],len(nonempty)) if nonempty else None for arm in ARMS}
        separated=all(full_i['context_native'][1]<full_i[arm][0] for arm in controls) and len(nonempty)>=2 and all(range_i['context_native'][1]<range_i[arm][0] for arm in controls)
        conservative_concentration=all(Fraction.from_float(intervals[(partition,r['capture'],name,'context_native')][1])<=Fraction.from_float(intervals[(partition,r['capture'],name,arm)][0])+Fraction.from_float(math.nextafter(math.log(4.),-math.inf)) for r in captures for name in ('full','range_only_failure') if r['groups'][name]['active_bits'] for arm in controls)
        decision=dict(partition=partition,full_equal_capture_nll=full,range_equal_nonempty_capture_nll=ranges,range_nonempty_captures=tuple(r['capture'] for r in nonempty),witness_captures=witnesses,improves_full=improves_full,improves_entire_range_stratum=improves_range,concentration_guard_passed=concentration,supports_next_hypothesis_only=bool(point),operational_evidence_certified=False,detector_target_verified=False)
        classes.append(dict(partition=partition,captures=tuple(captures),decision=decision,numerically_verified_advancement=bool(point and separated and conservative_concentration),numerical_ambiguity=bool(point and not(separated and conservative_concentration))))
    return tuple(classes)


def compare_result(saved,rebuilt):
    need(len(saved['classes'])==3 and tuple(c['partition'] for c in saved['classes'])==PARTITIONS,'All three classes')
    for source,independent in zip(saved['classes'],rebuilt):
        need(tuple(c['capture'] for c in source['captures'])==FIT,'All four captures')
        for a,b in zip(source['captures'],independent['captures']):
            for key in ('capture','partition','raw_rows','raw_active_bits','unknown_rows','unknown_active_bits'):need(a[key]==b[key],'Independent capture identity/count '+key)
            need(tuple(a['fitroles'])==b['fitroles'],'Disjoint fitroles')
            for group in GROUPS:
                x=a['groups'][group];y=b['groups'][group]
                for key in ('active_bits','known_head_opportunities','prediction_available_known_head_opportunities','unknown_active_bits'):need(type(x[key]) is int and x[key]==y[key],'Exact independent group counts')
                for arm in ARMS:
                    close_loss(x['total_nll'][arm],y['total_nll'][arm])
                    if y['nll_per_bit'][arm] is None:need(x['nll_per_bit'][arm] is None,'Empty means are None, never0')
                    else:close_loss(x['nll_per_bit'][arm],y['nll_per_bit'][arm])
        x=source['decision'];y=independent['decision']
        for key in ('partition','improves_full','improves_entire_range_stratum','concentration_guard_passed','supports_next_hypothesis_only','operational_evidence_certified','detector_target_verified'):need(type(x[key]) is type(y[key]) and x[key]==y[key],'Independent strict gate '+key)
        for key in ('range_nonempty_captures','witness_captures'):need(tuple(x[key])==y[key],'Exact nonempty/witness capture set')
        for key in ('full_equal_capture_nll','range_equal_nonempty_capture_nll'):
            for arm in ARMS:
                if y[key][arm] is None:need(x[key][arm] is None,'Exact empty class stratum')
                else:close_loss(x[key][arm],y[key][arm])
    need(saved['detector_target_verified'] is False and saved['operational_evidence_certified'] is False,'Diagnostic-only scope')
