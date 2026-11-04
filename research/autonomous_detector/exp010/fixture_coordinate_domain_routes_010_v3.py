"""Invented paired-route composition qualification; NumPy caller-injected only."""
from dataclasses import replace
import math
from joint_field_residual_010_v3 import FieldSpec,MechanicsError
from coordinate_domain_routes_010_v3 import (OutputDomain,Competence,compile_route,evaluate,
    transport_probe,convex_hull,in_hull,competence_pass)

def reject(call):
    try:call()
    except (MechanicsError,ValueError):return
    raise AssertionError('Expected rejected domain/role certificate')

def run(np):
    captures=('a','b','c');target=FieldSpec(1,'BYTE:0:8',tuple(range(8)));parent=FieldSpec(2,'BYTE:0:8',tuple(range(8)))
    def view(rows,parents=(parent,)):
        return dict(target=target,identities=tuple((c,i) for c,i,y,x in rows),target_codes=tuple(y for c,i,y,x in rows),candidates=parents,parent_codes=tuple(x for c,i,y,x in rows))
    def domains(rows,low=None,high=None,extra=64):
        result=[]
        for c in captures:
            ys=[y for cap,i,y,x in rows if cap==c]
            result.append(OutputDomain(c,len(ys)+extra,min(ys) if low is None else low,max(ys) if high is None else high,target.key,target.bits,'0'*64))
        return tuple(result)
    competence=tuple(Competence(c,tuple(x for x in captures if x!=c),96,96,.1,.1) for c in captures)
    rows=[(c,i,95+2*(i%32),(95+2*(i%32),)) for c in captures for i in range(96)]
    data=view(rows);raw=domains(rows,95,159)
    model=compile_route(np,data,(0,),captures,'gaussian',raw,competence=competence)
    assert model.selected_rows==288 and len(model.source_identity_sha256)==64
    coherent=evaluate(model,128,(128,));one_sided=evaluate(model,127,(128,))
    assert coherent['evidence'] and coherent['structural_supported'] and not coherent['prior_used']
    assert coherent['native_nll']<one_sided['native_nll']
    assert coherent['native_nll']<coherent['bit_nll']
    assert coherent['bit_minus_native_nll']>0 and coherent['native_minus_bit_nll']<0
    assert coherent['bit_minus_native_nll']==coherent['bit_nll']-coherent['native_nll']
    assert abs(coherent['native_minus_bit_nll']+coherent['bit_minus_native_nll'])<1e-14
    assert model.normalizers[0][1]>0 and abs(model.leaves[0].native_parameters[1][0]-1.)>1. # normalized coefficients, not raw slope1
    for _ in range(3):assert evaluate(model,127,(128,))==one_sided
    assert abs(evaluate(model,127,(127,))['native_nll']-evaluate(model,129,(129,))['native_nll'])<1e-10
    # EVERY unqualified case uses SAME selected-row proper bit prior in botharms.
    cases=[evaluate(model,128,(None,)),evaluate(model,128,(128,),context_complete=False),evaluate(model,128,(250,)),evaluate(model,250,(128,))]
    for result in cases:
        assert not result['evidence'] and result['warning'] and result['prior_used']
        assert math.isfinite(result['native_nll']) and result['native_nll']==result['bit_nll'] and result['bit_minus_native_nll']==result['native_minus_bit_nll']==0.
    no_certificate=replace(model,competence_valid=False)
    assert not evaluate(no_certificate,128,(128,))['evidence']
    probe=transport_probe(no_certificate,128,(128,))
    assert probe['structural_supported'] and not probe['operational'] and not probe['evidence'] # never a window alarm pass
    reject(lambda:competence_pass(competence[:-1],captures))
    bad=list(competence);bad[0]=replace(bad[0],covered=1);assert not competence_pass(tuple(bad),captures)
    bad=list(competence);bad[0]=replace(bad[0],model_captures=captures);reject(lambda:competence_pass(tuple(bad),captures))
    # Correctly normalized NULLuniform permits native interpolation, not extrapolation.
    null_rows=[(c,i,y,()) for c,i,y,x in rows];null_view=view(null_rows,())
    uniform=compile_route(np,null_view,(),captures,'uniform',raw,competence=competence)
    inside=evaluate(uniform,128);assert inside['evidence'] and abs(inside['native_nll']-math.log(63))<1e-13
    outside=evaluate(uniform,159);assert outside['prior_used'] and outside['reasons']==('ZERO_UNIFORM_MASS_OUTSIDE_FIT_RANGE',) and outside['native_nll']==outside['bit_nll']
    # Sharedcategorical state must have32 SELECTEDrows EACH in2captures:
    #31+31 would pass the earlier weaker pooled32/capturemask predicate.
    cat_rows=[]
    for c in captures:
        vals=[1]*64+([2]*31 if c!='c' else [])
        cat_rows.extend((c,i,y,()) for i,y in enumerate(vals))
    categorical=compile_route(np,view(cat_rows,()),(),captures,'categorical',domains(cat_rows))
    assert evaluate(categorical,1)['evidence']
    rare=evaluate(categorical,2);assert rare['prior_used'] and rare['reasons']==('CATEGORY_FEWER_THAN32_EACH_TWO_CAPTURES',)
    assert evaluate(categorical,3)['prior_used']
    assert evaluate(categorical,1)['native_nll']==evaluate(categorical,1)['bit_nll']
    # WholeRAWconstant qualification, not merely a selected-row constant.
    constant_rows=[(c,i,7,()) for c in captures for i in range(64)]
    constant_view=view(constant_rows,());constant_domains=domains(constant_rows,7,7)
    constant=compile_route(np,constant_view,(),captures,'constant',constant_domains)
    assert evaluate(constant,7)['evidence'] and evaluate(constant,7)['native_nll']==0.
    assert evaluate(constant,8)['warning'] and evaluate(constant,8)['prior_used']
    varied_raw=list(constant_domains);varied_raw[0]=replace(varied_raw[0],high=8)
    not_constant=compile_route(np,constant_view,(),captures,'constant',tuple(varied_raw))
    assert not evaluate(not_constant,7)['evidence']
    uncertain_target=dict(data,target=replace(target,kind='uncertain'))
    reject(lambda:compile_route(np,uncertain_target,(0,),captures,'gaussian',raw,competence=competence))
    uncertain_parent=dict(data,candidates=(replace(parent,kind='uncertain'),))
    reject(lambda:compile_route(np,uncertain_parent,(0,),captures,'gaussian',raw,competence=competence))
    # Conditional hulls use only selected leaf points, NOT broad rawtarget ranges.
    narrow=[replace(d,low=120,high=130) for d in raw]
    reject(lambda:compile_route(np,data,(0,),captures,'gaussian',tuple(narrow),competence=competence)) # selected values contradict raw summary
    wrong=list(raw);wrong[0]=replace(wrong[0],field_key=(99,'wrong'))
    reject(lambda:compile_route(np,data,(0,),captures,'gaussian',tuple(wrong),competence=competence))
    reject(lambda:compile_route(np,data,(0,),('a','b','foreign'),'gaussian',raw,competence=competence))
    copied=dict(data,candidates=(parent,target),parent_codes=tuple((x[0],y) for (_,_,y,x) in rows))
    reject(lambda:compile_route(np,copied,(1,),captures,'gaussian',raw,competence=competence))
    reject(lambda:compile_route(np,data,(0,),captures,'gaussian',raw,aliases=(parent,),competence=competence))
    # A complete partition can contain an unqualified rare leaf; no row discarded.
    split=compile_route(np,data,(0,),captures,'gaussian',raw,tree=(0,'le',110.,0,1),competence=competence)
    assert evaluate(split,100,(100,))['prior_used'] and not split.leaves[0].valid
    reject(lambda:compile_route(np,data,(0,),captures,'gaussian',raw,tree=(0,'le',110.,0,0),competence=competence))
    # Fullrank2-parent triangle hull rejects bbox-only(2,2); interior(1,1)valid.
    p2=FieldSpec(3,'BYTE:0:8',tuple(range(8)))
    rows2=[]
    for c in captures:
        for i in range(96):
            x,z=((0,0),(2,0),(0,2))[i%3];rows2.append((c,i,50+x+2*z,(x,z)))
    route2=compile_route(np,view(rows2,(parent,p2)),(0,1),captures,'gaussian',domains(rows2),competence=competence)
    assert evaluate(route2,53,(1,1))['evidence']
    off=evaluate(route2,56,(2,2));assert off['prior_used'] and off['reasons']==('OUTSIDE_TWO_CAPTURE_JOINT_HULLS',)
    rank_rows=[(c,i,y,(x[0],x[0])) for c,i,y,x in rows]
    rank_bad=compile_route(np,view(rank_rows,(parent,p2)),(0,1),captures,'gaussian',raw,competence=competence)
    rank_result=evaluate(rank_bad,128,(128,128))
    assert rank_result['prior_used'] and rank_result['native_nll']==rank_result['bit_nll']
    assert abs(math.fsum(math.exp(model.prior.log_mass(y)) for y in range(256))-1.)<1e-12
    empty=dict(target=target,identities=(),target_codes=(),candidates=(),parent_codes=())
    empty_domains=tuple(OutputDomain(c,0,None,None,target.key,target.bits,'0'*64) for c in captures)
    unavailable=compile_route(np,empty,(),captures,'gaussian',empty_domains)
    missing=evaluate(unavailable,128);assert missing['prior_used'] and abs(missing['native_nll']-8*math.log(2.))<1e-14
    # Exacthulls can have >8vertices; no prototype truncation or float epsilon.
    polygon=convex_hull(tuple((x,x*x) for x in range(12)))
    assert len(polygon)==12 and in_hull((5,25),polygon) and not in_hull((5,-1),polygon)
    return dict(passed=True,invented_selected_rows=len(rows),paired_normalized_interpolation=True,shared_prior_on_all_uncertainty=True,strong32_each_capture=True,selected_hulls_raw_output_domains_distinct=True,normalization_and_gain_polarity=True,source_roles_and_copy_masks=True,fullrank_joint_domain=True,no_actual_data=True,no_ROUTE_search=True,no_operational_ROAD_claim=True)
