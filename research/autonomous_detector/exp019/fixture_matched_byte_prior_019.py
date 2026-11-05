"""Synthetic stdlib-only matched-byte algebra, no data/model/NumPy access."""
from fractions import Fraction
import math
from matched_byte_prior_019 import BytePrior,MAX_N


def run():
    rejected=0
    def bad(call):
        nonlocal rejected
        try:call()
        except (ValueError,TypeError):rejected+=1;return
        raise AssertionError('Invalid inputs accepted')
    # Four complementary codes cover each bit exactly twice, but exclude255.
    # Analytic counts independent of the implementation's marginal extraction.
    counts=tuple(16 if y in (15,240,51,204) else 0 for y in range(256))
    original=((32,32),)*8
    model=BytePrior(counts,original);proof=model.verify_mass()
    assert all(model.bit_one(bit)==Fraction(1,2) for bit in range(8))
    assert all(model.factorized(y)==Fraction(1,256) for y in range(256))
    assert model.categorical(255)==Fraction(1,256*65)
    assert model.categorical(15)==Fraction(4097,16640)
    assert model.categorical(15)>model.factorized(15)>model.categorical(255)>0
    assert model.categorical(0)==model.categorical(255) # no selected255 rule
    assert abs(model.nll(255)['categorical']-math.log(16640))<1e-12
    assert abs(model.nll(255)['factorized']-8*math.log(2))<1e-12
    # N=1/allzero observed: strength1, not percodealpha.5(total128).
    tiny=BytePrior((1,)+(0,)*255,((1,0),)*8)
    tiny.verify_mass()
    assert tiny.categorical(0)==Fraction(257,512) and tiny.categorical(1)==Fraction(1,512)
    assert tiny.bit_one(0)==Fraction(1,4) and tiny.factorized(255)==Fraction(1,4**8)
    assert tiny.categorical(255)>0 and tiny.factorized(0)==Fraction(3**8,4**8)
    near=BytePrior((MAX_N,)+(0,)*255,((MAX_N,0),)*8)
    assert all(math.isfinite(v) for v in near.nll(255).values())
    assert all(v>0 for v in near.nll(0).values()) # do not cancel near1 loss to0
    wrong=list(original);wrong[0]=(31,33)
    bad(lambda:BytePrior(counts,tuple(wrong)))
    wrong[0]=(31,32);bad(lambda:BytePrior(counts,tuple(wrong)))
    bad(lambda:BytePrior((0,)*256,((0,0),)*8))
    bad(lambda:BytePrior(list(counts),original))
    bad(lambda:BytePrior(counts,list(original)))
    bad(lambda:BytePrior(counts,original[:7]))
    for value in (-1,1.,True,float('inf'),MAX_N+1):
        invalid=list(counts);invalid[0]=value
        bad(lambda invalid=invalid:BytePrior(tuple(invalid),original))
    invalid=list(original);invalid[0]=(True,63);bad(lambda:BytePrior(counts,tuple(invalid)))
    bad(lambda:BytePrior((MAX_N,1)+(0,)*254,((MAX_N,1),)*8))
    for value in (-1,256,True,1.):bad(lambda value=value:model.nll(value))
    bad(lambda:model.bit_one(8))
    return dict(passed=True,synthetic_only=True,all256_exact_mass=True,all8_exact_marginals=True,
        unseen_joint_counterexample=True,strength_one_small_N=True,rejections=rejected,n=proof['n'],
        source_membership_verified=False,actual_data_or_model_access=False)


if __name__=='__main__':
    import json
    print(json.dumps(run(),sort_keys=True))
