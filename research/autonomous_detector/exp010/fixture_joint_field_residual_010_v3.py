"""Invented parameter/mechanics qualification; NOT a discovery or ROAD witness."""
from dataclasses import replace
import math
from joint_field_residual_010_v3 import (FieldSpec,Observation,Domain,Region,AffineModel,
    integer_log_mass,bit_log_mass,evaluate,categorical_log_mass,categorical_evaluate,
    constant_evaluate,validate_partition,active_partition,frame_coverage,MechanicsError,NumericalUncertain)

def expect_error(call):
    try:call()
    except MechanicsError:return
    raise AssertionError('Expected explicit rejected mechanics input')

def encoded(field,value):
    lo,hi=field.bounds;assert lo<=value<=hi;code=value%(1<<len(field.bits));p=[0]*8
    for i,b in enumerate(field.bits):p[b//8]|=((code>>i)&1)<<(b%8)
    return tuple(p)

def run():
    # Extraction is integer exact including shuffled significance, signed carry,
    # wide64bit codewords. This does NOT validate that such a field exists in ROAD.
    for field,values in ((FieldSpec(1,'carry',tuple(range(16))),[0,127,128,255,256,65535]),(FieldSpec(1,'signed',tuple(range(8)),True),[-128,-1,0,1,127]),(FieldSpec(1,'shuffled',(9,1,17,0)),[0,7,8,15]),(FieldSpec(1,'wide',tuple(range(64))),[0,2**53+1,2**64-1])):
        for value in values:assert field.extract(encoded(field,value),8)==value
    expect_error(lambda:FieldSpec(1,'repeat',(0,0)))
    expect_error(lambda:FieldSpec(1,'partial',(7,8)).extract((0,)*8,1))
    checks=0
    for width in range(1,5):
        for signed in (False,True):
            field=FieldSpec(1,'small',tuple(range(width)),signed);lo,hi=field.bounds
            for mean in (float(lo-1),(lo+hi)/2.,float(hi+1)):
                for sigma in (.5,1.,3.):
                    probabilities=[math.exp(integer_log_mass(y,mean,sigma,field.bounds)) for y in range(lo,hi+1)]
                    assert abs(math.fsum(probabilities)-1.)<2e-14
                    checks+=len(probabilities)
            intercepts=(.25,)*width;weights=((.1,),)*width
            assert abs(math.fsum(math.exp(bit_log_mass(y,field,intercepts,weights,(2,))) for y in range(lo,hi+1))-1.)<2e-14
    # Endpoints own unbounded tails, not a truncated unnormalized density.
    assert math.exp(integer_log_mass(0,-3.,1.,(0,3)))>.99
    assert math.exp(integer_log_mass(3,6.,1.,(0,3)))>.99
    expect_error(lambda:integer_log_mass(0,1e300,.5,(0,255)))
    expect_error(lambda:integer_log_mass(255,0.,.5,(0,255))) # explicit tail underflow, never healthy zero loss
    expect_error(lambda:integer_log_mass(2**63,0.,1.,(0,2**64-1)))
    target=FieldSpec(1,'target',tuple(range(8)));parent=FieldSpec(2,'parent',tuple(range(8)))
    domain=Domain(((95,),(159,)),True)
    region=Region(domain,0.,(1.,),.5,128,3,(64,64,0,0,0,0,0),33,True,(0.,)*8,((0.,),)*8)
    model=AffineModel(target,(parent,),(region,))
    def observation(value,row=0,time=0.,capture='invented'):
        return Observation(encoded(parent,value),8,row,time,capture)
    def score(x,y,row=1,time=.1,contexts=None):
        return evaluate(model,{parent.key:observation(x)} if contexts is None else contexts,encoded(target,y),8,row,time,'invented')
    # External supplied structure joins constant internalLSB; CAN-D constant
    # singleton discovery would NOT qualify this toy. No claimed learned relation.
    coherent=score(128,128);broken=score(128,127)
    assert coherent['evidence'] and broken['evidence'] and coherent['mean']==broken['mean']==128.
    assert coherent['joint_logp']>broken['joint_logp'] and coherent['bit_logp']==broken['bit_logp']==-8*math.log(2.)
    assert abs(score(127,127)['joint_logp']-score(129,129)['joint_logp'])<1e-14
    for row in range(1,6):assert score(128,127,row,row*.1)['joint_logp']==broken['joint_logp']
    assert not score(128,128,contexts={})['evidence']
    assert not score(128,128,time=2.)['evidence']
    assert not score(128,128,contexts={parent.key:observation(128,row=1)})['evidence']
    assert not score(128,128,contexts={parent.key:observation(128,capture='other')})['evidence']
    assert not score(90,90)['evidence']
    assert not evaluate(replace(model,regions=(replace(region,distinct_targets=1),)),{parent.key:observation(128)},encoded(target,128),8,1,.1,'invented')['evidence']
    assert not evaluate(replace(model,regions=(replace(region,capture_counts=(127,1,0,0,0,0,0)),)),{parent.key:observation(128)},encoded(target,128),8,1,.1,'invented')['evidence']
    expect_error(lambda:replace(model,parents=(target,)))
    alias=FieldSpec(2,'alias',tuple(range(8)))
    expect_error(lambda:replace(model,aliases=(alias,)))
    for invalid_row in (-1,.5):
        assert not score(128,128,contexts={parent.key:observation(128,row=invalid_row)})['evidence']
    overlapping=FieldSpec(2,'overlap',tuple(range(4,12)))
    expect_error(lambda:replace(model,parents=(parent,overlapping)))
    expect_error(lambda:replace(model,regions=(replace(region,distinct_targets=129),)))
    expect_error(lambda:replace(model,regions=(replace(region,fit_rows=512,capture_counts=(256,256,0,0,0,0,0),distinct_targets=257),)))
    expect_error(lambda:replace(model,regions=(replace(region,domain=Domain(((-1,),(159,)),True)),)))
    # Two-parent support is JOINT, not bbox: diagonal includes(1,1) but not(0,1).
    line=Domain(((0,0),(2,2)),True);assert line.contains((1,1)) and not line.contains((0,1))
    polygon=Domain(((0,0),(2,0),(2,2),(0,2)),True);assert polygon.contains((1,1)) and not polygon.contains((3,1))
    expect_error(lambda:Domain(((0,0),(2,2),(0,2),(2,0)),True).validate(2))
    expect_error(lambda:Domain(((0,),(1,)),False).contains((0,)))
    other=FieldSpec(3,'other',tuple(range(8)))
    r2=Region(line,0.,(1.,0.),.5,128,3,(64,64,0,0,0,0,0),33,True,(0.,)*8,((0.,0.),)*8)
    m2=AffineModel(target,(parent,other),(r2,))
    off=evaluate(m2,{parent.key:observation(0),other.key:Observation(encoded(other,1),8,0,0.,'invented')},encoded(target,0),8,1,.1,'invented')
    assert off['reasons']==('UNSUPPORTED_JOINT_DOMAIN',)
    # Current nonoverlapping companion is allowed; target poison cannot affect it.
    companion=FieldSpec(1,'companion',tuple(range(8,16)));mc=replace(model,parents=(companion,))
    def current(y):
        wire=list(encoded(target,y));wire[1]=128
        return evaluate(mc,{companion.key:Observation(tuple(wire),8,1,.1,'invented')},tuple(wire),8,1,.1,'invented')
    assert current(127)['mean']==current(128)['mean']==128.
    old_companion=evaluate(mc,{companion.key:Observation(tuple([0,128]+[0]*6),8,0,0.,'invented')},tuple([128,128]+[0]*6),8,1,.1,'invented')
    assert not old_companion['evidence'] and old_companion['reasons']==('NONCAUSAL_OR_CROSS_CAPTURE',)
    # Categorical probability is proper on entire native alphabet; unseen state
    # remains uncertain even though it receives nonzero smoothed probability.
    cat=FieldSpec(4,'category',(0,1),kind='categorical');counts={0:64,2:64}
    assert abs(sum(math.exp(categorical_log_mass(v,cat,counts)) for v in range(4))-1.)<1e-14
    unknown=categorical_evaluate(1,cat,counts,{0:3,2:3});assert not unknown['evidence'] and math.isfinite(unknown['joint_logp']) and unknown['joint_logp']==unknown['bit_logp']
    boolean=FieldSpec(4,'bool',(0,),kind='categorical');expect_error(lambda:AffineModel(boolean,(parent,),(region,)))
    assert constant_evaluate(1,boolean,1,(32,32,0,0,0,0,0))['evidence']
    assert not constant_evaluate(0,boolean,1,(32,32,0,0,0,0,0))['evidence']
    assert not constant_evaluate(1,boolean,1,(63,1,0,0,0,0,0))['evidence']
    remainder=FieldSpec(1,'uncertain',tuple(range(8,64)),kind='uncertain');fields=(target,remainder)
    validate_partition(1,fields)
    assert not frame_coverage(1,8,fields,{target.key:coherent})['evidence_complete']
    assert frame_coverage(1,1,fields,{target.key:coherent})['evidence_complete']
    assert not frame_coverage(1,0,fields,{target.key:coherent})['evidence_complete']
    assert frame_coverage(999,8,None,{})['uncertain_bits']==2**64-1
    expect_error(lambda:validate_partition(1,(target,target)))
    partial=(FieldSpec(1,'cross',(7,8)),FieldSpec(1,'rest',tuple(i for i in range(64) if i not in (7,8)),kind='uncertain'))
    assert active_partition(1,1,partial)[1]==255
    return dict(passed=True,native_mass_cell_checks=checks,parameter_only=True,discovery_tested=False,ROAD_evidence=False,gaussian_endpoint_tails=True,matched_control_normalized=True,all_active_uncertainty_retained=True)
