"""EXP010 invented mechanics only: parameter input, no discovery, fit or I/O.

Field bits are ordered LEAST to MOST significant, in physical CAN bit numbering.
Domain hulls are externally qualified INPUTS, never inferred from axis bounds.
"""
from dataclasses import dataclass
import math

class MechanicsError(ValueError):pass
class NumericalUncertain(MechanicsError):pass

def need(ok,message):
    if not ok:raise MechanicsError(message)

@dataclass(frozen=True)
class FieldSpec:
    query:int
    name:str
    bits:tuple
    signed:bool=False
    kind:str='continuous'
    def __post_init__(self):
        need(type(self.query) is int and 0<=self.query<2**32 and type(self.name) is str and bool(self.name),'Field identity')
        need(type(self.bits) is tuple and 1<=len(self.bits)<=64 and len(set(self.bits))==len(self.bits) and all(type(b) is int and 0<=b<64 for b in self.bits),'Explicit unique physical significance order')
        need(type(self.signed) is bool and self.kind in ('continuous','categorical','uncertain'),'Declared type, no inferred semantics')
    @property
    def key(self):return (self.query,self.name)
    @property
    def mask(self):return sum(1<<b for b in self.bits)
    @property
    def bounds(self):
        w=len(self.bits)
        return (-(1<<(w-1)),(1<<(w-1))-1) if self.signed else (0,(1<<w)-1)
    def extract(self,payload,dlc):
        need(len(payload)==8 and all(type(v) is int and 0<=v<=255 for v in payload),'Exact eight-byte wire payload')
        need(type(dlc) is int and 0<=dlc<=8 and all(b//8<dlc for b in self.bits),'Entire field physically present')
        value=sum(((payload[b//8]>>(b%8))&1)<<i for i,b in enumerate(self.bits))
        if self.signed and value&(1<<(len(self.bits)-1)):value-=1<<len(self.bits)
        return value

def validate_partition(query,fields):
    need(len({f.key for f in fields})==len(fields),'Unique field identities');mask=0
    for field in fields:
        need(field.query==query and not(mask&field.mask),'Same-query disjoint fields');mask|=field.mask
    need(mask==(1<<64)-1,'All64 physical bits partitioned, including explicit uncertain fragments')
    return tuple(fields)

def active_partition(query,dlc,fields):
    need(type(dlc) is int and 0<=dlc<=8,'Classic current DLC')
    if fields is None:return (), (1<<(8*dlc))-1, ('UNKNOWN_QUERY',)
    fields=validate_partition(query,fields);active=(1<<(8*dlc))-1;whole=[];uncertain=0
    for field in fields:
        intersection=field.mask&active
        if intersection:
            if intersection!=field.mask or field.kind=='uncertain':uncertain|=intersection
            else:whole.append(field)
    need(sum(f.mask for f in whole)|uncertain==active,'Every active bit accounted')
    return tuple(whole),uncertain,('PARTIAL_OR_UNCERTAIN_FIELD',) if uncertain else ()

@dataclass(frozen=True)
class Observation:
    payload:tuple
    dlc:int
    source_row:int
    timestamp:float
    capture:str

@dataclass(frozen=True)
class Domain:
    vertices:tuple
    externally_qualified:bool
    def validate(self,dimension):
        need(type(self.externally_qualified) is bool and self.externally_qualified,'No geometry qualification by mechanics')
        need(type(self.vertices) is tuple and 1<=len(self.vertices)<=8 and len(set(self.vertices))==len(self.vertices),'Small explicit joint hull')
        need(all(type(v) is tuple and len(v)==dimension and all(type(x) is int for x in v) for v in self.vertices),'Integer joint coordinates')
        if dimension==1:need(len(self.vertices)<=2,'Interval endpoints only')
        if dimension==2 and len(self.vertices)>2:
            signs=[]
            for i,a in enumerate(self.vertices):
                b=self.vertices[(i+1)%len(self.vertices)]
                for c in self.vertices:
                    z=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
                    if z:signs.append(z>0)
            need(signs and all(x==signs[0] for x in signs),'Ordered convex joint hull, not independent axis box')
    def contains(self,point):
        self.validate(len(point));v=self.vertices
        if len(point)==1:return min(x[0] for x in v)<=point[0]<=max(x[0] for x in v)
        if len(v)==1:return point==v[0]
        if len(v)==2:
            a,b=v;cross=(b[0]-a[0])*(point[1]-a[1])-(b[1]-a[1])*(point[0]-a[0])
            return cross==0 and all(min(a[i],b[i])<=point[i]<=max(a[i],b[i]) for i in range(2))
        crosses=[(v[(i+1)%len(v)][0]-a[0])*(point[1]-a[1])-(v[(i+1)%len(v)][1]-a[1])*(point[0]-a[0]) for i,a in enumerate(v)]
        return all(z>=0 for z in crosses) or all(z<=0 for z in crosses)

@dataclass(frozen=True)
class Region:
    domain:Domain
    intercept:float
    coefficients:tuple
    sigma:float
    fit_rows:int
    capture_mask:int
    capture_counts:tuple
    distinct_targets:int
    relation_qualified:bool
    bit_intercepts:tuple
    bit_coefficients:tuple

@dataclass(frozen=True)
class AffineModel:
    target:FieldSpec
    parents:tuple
    regions:tuple
    aliases:tuple=()
    max_age:float=1.
    def __post_init__(self):
        need(self.target.kind=='continuous' and len(self.target.bits)>1,'No binary/categorical interpolation')
        need(type(self.parents) is tuple and 1<=len(self.parents)<=2 and len({p.key for p in self.parents})==len(self.parents),'One or two explicit parents')
        need(type(self.regions) is tuple and 1<=len(self.regions)<=4,'At most four frozen regions')
        need(math.isfinite(self.max_age) and self.max_age>0,'Frozen finite context age')
        excluded={}
        for field in (self.target,)+self.aliases:excluded[field.query]=excluded.get(field.query,0)|field.mask
        for parent in self.parents:need(parent.kind!='uncertain' and not(parent.mask&excluded.get(parent.query,0)),'No target/declared alias bit as parent')
        if len(self.parents)==2 and self.parents[0].query==self.parents[1].query:
            need(not(self.parents[0].mask&self.parents[1].mask),'Parent fields may not overlap each other')
        for r in self.regions:
            r.domain.validate(len(self.parents))
            need(all(parent.bounds[0]<=vertex[i]<=parent.bounds[1] for vertex in r.domain.vertices for i,parent in enumerate(self.parents)),'Domain vertices inside declared native parent alphabets')
            need(len(r.coefficients)==len(self.parents),'Affine parent count')
            need(all(math.isfinite(x) for x in (r.intercept,r.sigma,*r.coefficients)) and r.sigma>=.5,'Finite parameters and sigmafloor half native unit')
            need(type(r.fit_rows) is int and r.fit_rows>=0 and type(r.capture_mask) is int and 0<=r.capture_mask<128 and type(r.distinct_targets) is int and 0<=r.distinct_targets<=min(r.fit_rows,1<<len(self.target.bits)) and type(r.relation_qualified) is bool,'External support metadata')
            need(type(r.capture_counts) is tuple and len(r.capture_counts)==7 and all(type(n) is int and n>=0 for n in r.capture_counts) and sum(r.capture_counts)==r.fit_rows and sum(1<<i for i,n in enumerate(r.capture_counts) if n)==r.capture_mask,'Exact per-capture support input conservation')
            need(len(r.bit_intercepts)==len(self.target.bits) and len(r.bit_coefficients)==len(self.target.bits) and all(len(c)==len(self.parents) for c in r.bit_coefficients),'Matched factorized control for EVERY target bit')
            need(all(math.isfinite(x) for x in r.bit_intercepts) and all(math.isfinite(x) for c in r.bit_coefficients for x in c),'Finite bit control')

def integer_log_mass(value,mean,sigma,bounds):
    """Censored Gaussian: native endpoints own infinite outside tails.

    No clipping epsilon/zero-loss fallback. Unrepresentable/underflow bins fail
    explicitly; future owner must retain those observations as uncertain.
    """
    lo,hi=bounds
    need(type(value) is int and type(lo) is int and type(hi) is int and lo<=value<=hi,'Native integer observation')
    if max(abs(lo),abs(hi),abs(mean))>2**51 or not(math.isfinite(mean) and math.isfinite(sigma) and sigma>0):raise NumericalUncertain('Unrepresentable integer-bin geometry')
    root=math.sqrt(2.)
    if value==lo:p=.5*math.erfc(-((value+.5-mean)/sigma)/root)
    elif value==hi:p=.5*math.erfc(((value-.5-mean)/sigma)/root)
    else:
        a=(value-.5-mean)/sigma;b=(value+.5-mean)/sigma
        if a>=0:p=.5*(math.erfc(a/root)-math.erfc(b/root))
        elif b<=0:p=.5*(math.erfc(-b/root)-math.erfc(-a/root))
        else:p=.5*(math.erf(b/root)-math.erf(a/root))
    if not(math.isfinite(p) and 0<p<=1):raise NumericalUncertain('Integer-bin probability underflow/cancellation')
    return math.log(p)

def bit_log_mass(value,field,intercepts,coefficients,parents):
    need(len(intercepts)==len(coefficients)==len(field.bits) and len(parents)<=2 and all(len(c)==len(parents) for c in coefficients),'Complete bounded factorized native control')
    lo,hi=field.bounds;need(type(value) is int and lo<=value<=hi,'Native bit control observation');code=value%(1<<len(field.bits));terms=[]
    for i,(intercept,weights) in enumerate(zip(intercepts,coefficients)):
        z=math.fsum((intercept,*(a*x for a,x in zip(weights,parents))))
        if not math.isfinite(z):raise NumericalUncertain('Nonfinite control logit')
        signed_z=-z if code&(1<<i) else z
        terms.append(-(max(signed_z,0.)+math.log1p(math.exp(-abs(signed_z)))))
    return math.fsum(terms)

def evaluate(model,contexts,target_payload,target_dlc,source_row,timestamp,capture):
    """Parent extraction precedes current target read. Qualification is shared."""
    need(type(source_row) is int and source_row>=0 and math.isfinite(timestamp) and type(capture) is str,'Current source coordinate')
    reasons=[];values=[]
    for parent in model.parents:
        observation=contexts.get(parent.key)
        if observation is None:reasons.append('MISSING_CONTEXT');continue
        current_companion=parent.query==model.target.query
        valid_row=type(observation.source_row) is int and observation.source_row>=0
        valid_clock=math.isfinite(observation.timestamp) and observation.timestamp<=timestamp
        coordinate_ok=valid_row and valid_clock and ((observation.source_row==source_row and observation.timestamp==timestamp) if current_companion else observation.source_row<source_row)
        if observation.capture!=capture or not coordinate_ok:reasons.append('NONCAUSAL_OR_CROSS_CAPTURE');continue
        if timestamp-observation.timestamp>model.max_age:reasons.append('STALE_CONTEXT');continue
        try:values.append(parent.extract(observation.payload,observation.dlc))
        except MechanicsError:reasons.append('INCOMPLETE_PARENT')
    if reasons:return dict(evidence=False,reasons=tuple(sorted(set(reasons))),mean=None,joint_logp=None,bit_logp=None)
    point=tuple(values);matching=[r for r in model.regions if r.domain.contains(point)]
    if len(matching)!=1:return dict(evidence=False,reasons=('UNSUPPORTED_JOINT_DOMAIN' if not matching else 'AMBIGUOUS_REGION',),mean=None,joint_logp=None,bit_logp=None)
    r=matching[0];varying=any(len({v[i] for v in r.domain.vertices})>1 for i in range(len(values)))
    if not(r.relation_qualified and sum(n>=32 for n in r.capture_counts)>=2 and r.distinct_targets>16 and varying):return dict(evidence=False,reasons=('UNQUALIFIED_OR_CONSTANT_RELATION',),mean=None,joint_logp=None,bit_logp=None)
    mean=None
    try:
        mean=math.fsum((r.intercept,*(a*x for a,x in zip(r.coefficients,point))))
        value=model.target.extract(target_payload,target_dlc)
        joint=integer_log_mass(value,mean,r.sigma,model.target.bounds)
        control=bit_log_mass(value,model.target,r.bit_intercepts,r.bit_coefficients,point)
    except (MechanicsError,OverflowError,ValueError) as error:
        return dict(evidence=False,reasons=('NUMERICAL_OR_WIRE_UNCERTAINTY',),detail=str(error),mean=mean,joint_logp=None,bit_logp=None)
    return dict(evidence=True,reasons=(),mean=mean,joint_logp=joint,bit_logp=control,observed=value)

def categorical_log_mass(value,field,counts):
    """Shared categorical control: Dirichlet-half over ALL native integers."""
    lo,hi=field.bounds;need(field.kind=='categorical' and type(value) is int and lo<=value<=hi,'Categorical native value')
    need(len(counts)<=16 and all(type(k) is int and lo<=k<=hi and type(n) is int and n>0 for k,n in counts.items()),'At most16 observed categorical native levels')
    return math.log(counts.get(value,0)+.5)-math.log(sum(counts.values())+.5*(hi-lo+1))

def categorical_evaluate(value,field,counts,state_capture_masks):
    logp=categorical_log_mass(value,field,counts);mask=state_capture_masks.get(value,0)
    need(type(mask) is int and 0<=mask<128,'Categorical state capture mask')
    qualified=counts.get(value,0)>=32 and mask.bit_count()>=2
    return dict(evidence=qualified,reasons=() if qualified else ('UNSUPPORTED_CATEGORICAL_STATE',),joint_logp=logp,bit_logp=logp,rule='SHARED_NATIVE_DIRICHLET_HALF')

def constant_evaluate(value,field,observed,capture_counts):
    need(type(value) is int and field.bounds[0]<=value<=field.bounds[1] and type(observed) is int and field.bounds[0]<=observed<=field.bounds[1],'Native constant domain')
    need(field.kind!='uncertain' and type(capture_counts) is tuple and len(capture_counts)==7 and all(type(n) is int and n>=0 for n in capture_counts),'Constant exact per-capture support metadata')
    good=value==observed and sum(n>=32 for n in capture_counts)>=2
    return dict(evidence=good,reasons=() if good else ('OUTSIDE_QUALIFIED_CONSTANT_DOMAIN',),joint_logp=0. if good else None,bit_logp=0. if good else None,rule='OBSERVED_POINT_DOMAIN_ONLY_NOT_VARIABLE_RELATION')

def frame_coverage(query,dlc,fields,outcomes):
    whole,uncertain,reasons=active_partition(query,dlc,fields);missing=[]
    for field in whole:
        result=outcomes.get(field.key)
        if result is None or result.get('evidence') is not True:uncertain|=field.mask;missing.append(field.key)
    active=(1<<(8*dlc))-1
    return dict(evidence_complete=bool(active) and uncertain==0,uncertain_bits=uncertain,active_bits=active,unqualified_fields=tuple(missing),reasons=reasons+(('NO_CURRENT_BITS',) if not active else ()))
