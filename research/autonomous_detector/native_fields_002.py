"""Version002 canonical encoded integers, typed metadata and overlap contracts.

No affine scaling is applied to encoded integers. Differences are ordinary
int64 subtraction BEFORE any float32 conversion (not circular counter deltas).
Fields up to63bits are supported;64bit domains can overflow int64 differences.
Fallback fragments densely project their explicitly ordered mask bits. Separate
physical-presence/task-activation masks preserve shorter-DLC history semantics.
"""
from fractions import Fraction
import math
import numpy as np

MAX_WIDTH=63


def _integers(values,lo,hi):
    array=np.asarray(values)
    if not np.issubdtype(array.dtype,np.integer):raise ValueError('Exact integer values required')
    if array.size and not lo<=int(array.min())<=int(array.max())<=hi:raise ValueError('Integer value outside canonical domain')
    return array.astype(np.int64,copy=False)


def native_bounds(width,signed=False):
    if type(width) is not int or not 1<=width<=MAX_WIDTH:raise ValueError('Only1..63bit canonical fields supported')
    return (-(1<<(width-1)),(1<<(width-1))-1) if signed else (0,(1<<width)-1)


def exact_difference(current,previous,width,signed=False):
    lo,hi=native_bounds(width,signed);current=_integers(current,lo,hi);previous=_integers(previous,lo,hi)
    if current.shape!=previous.shape:raise ValueError('Delta operands must have equal shapes')
    # The maximum magnitude is2**width-1 <=INT64_MAX, including signed fields.
    return np.subtract(current,previous,dtype=np.int64)


def project_masked_byte(value,mask):
    if type(mask) is not int or not 0<=mask<=255:raise ValueError('Invalid byte mask')
    source=_integers(value,0,255);out=np.zeros(source.shape,np.int64);dense=0
    for bit in range(8):
        if mask&(1<<bit):out|=((source>>bit)&1)<<dense;dense+=1
    return out


def restore_masked_byte(value,mask):
    if type(mask) is not int or not 0<=mask<=255:raise ValueError('Invalid byte mask')
    source=_integers(value,0,(1<<mask.bit_count())-1);out=np.zeros(source.shape,np.int64);dense=0
    for bit in range(8):
        if mask&(1<<bit):out|=((source>>dense)&1)<<bit;dense+=1
    return out.astype(np.uint8)


class UniformIntegerPrior:
    """Exact rational unit-mass prior on an inclusive finite integer interval.

    Rational mass is authoritative; floating probabilities are numerical views.
    Native power-of-two domains have exactly representable dyadic probabilities.
    This utility selects neither a learned model nor a channel mixture policy.
    """
    def __init__(self,lower,upper):
        if type(lower) is not int or type(upper) is not int or lower>upper:raise ValueError('Invalid integer prior support')
        self.lower,self.upper=lower,upper;self.cardinality=upper-lower+1
    def mass(self,value):
        if not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)):raise ValueError('Integer prior argument required')
        return Fraction(1,self.cardinality) if self.lower<=int(value)<=self.upper else Fraction(0)
    @property
    def total_mass(self):return self.cardinality*Fraction(1,self.cardinality)
    def descriptor(self):return dict(lower=self.lower,upper=self.upper,cardinality=self.cardinality,mass_numerator=1,mass_denominator=self.cardinality,total_mass_numerator=1,total_mass_denominator=1)


def _descriptor(ident,slot,kind,positions_lsb,signed,factor,offset,task_dlcs,**extra):
    width=len(positions_lsb);lo,hi=native_bounds(width,signed)
    if not math.isfinite(factor) or not math.isfinite(offset):raise ValueError('Nonfinite affine metadata')
    masks=[0]*8
    for position in positions_lsb:masks[position//8]|=1<<(position%8)
    return dict(can_id=ident,slot=slot,kind=kind,width=width,signed=bool(signed),native_minimum=lo,native_maximum=hi,native_cardinality=1<<width,
        likelihood_type='categorical_le4bits' if width<=4 else 'wider_discrete',positions_lsb=list(positions_lsb),raw_bit_masks=masks,
        affine_factor=float(factor),affine_offset=float(offset),affine_applied=False,task_dlcs=sorted(task_dlcs),
        broad_native_prior=UniformIntegerPrior(lo,hi).descriptor(),broad_difference_prior=UniformIntegerPrior(-((1<<width)-1),(1<<width)-1).descriptor(),**extra)


class NativeLayout:
    VERSION='canonical-native-002-explicit-short-DLC-fragments'
    def __init__(self,messages,vocab):
        vocab=np.asarray(vocab)
        if vocab.ndim!=1 or not np.issubdtype(vocab.dtype,np.integer):raise ValueError('Integer vocabulary vector required')
        if np.any((vocab<0)|(vocab>0x1fffffff)) or np.any(np.diff(vocab.astype(np.int64))<=0):raise ValueError('Sorted unique classic-CAN IDs required')
        self.vocab=vocab.astype(np.int64,copy=True);self.specs=[];self.groups={};self._fields={};self._plans={};offset=0
        for can_id in self.vocab:
            ident=int(can_id);signals=list(messages.get(ident,[]));fields=[]
            for ordinal,s in enumerate(signals):
                native_bounds(s.width,s.signed);positions=s.positions();minimum_dlc=max(positions)//8+1
                ordered=positions if s.little else positions[::-1]
                fields.append(_descriptor(ident,len(fields),'published_encoded_integer',ordered,s.signed,s.factor,s.offset,range(minimum_dlc,9),
                    source_signal_ordinal=ordinal,dbc_start=s.start,dbc_little_endian=bool(s.little)))
            fragments={}
            for dlc in range(9):
                covered=[0]*8
                for field in fields:
                    if dlc in field['task_dlcs']:
                        for byte,mask in enumerate(field['raw_bit_masks']):covered[byte]|=mask
                for byte in range(dlc):
                    mask=255^covered[byte]
                    if mask:fragments.setdefault((byte,mask),set()).add(dlc)
            for (byte,mask),dlcs in sorted(fragments.items()):
                positions=[8*byte+bit for bit in range(8) if mask&(1<<bit)]
                fields.append(_descriptor(ident,len(fields),'dense_masked_byte_fragment',positions,False,1.,0.,dlcs,
                    byte=byte,byte_mask=mask,projection='Increasing raw bit position maps to increasing dense native bit; inverse restores mask bits exactly'))
            self.groups[ident]=np.arange(offset,offset+len(fields),dtype=np.int64)
            for field in fields:field['global_index']=offset+field['slot']
            self.specs.extend(fields);self._fields[ident]=fields;offset+=len(fields)
            plans=[]
            for little in (True,False):
                selected=[(slot,s) for slot,s in enumerate(signals) if s.little==little]
                if selected:
                    slots,ss=zip(*selected)
                    plans.append(dict(little=little,slots=np.asarray(slots),shifts=np.asarray([s.start if little else 56-8*(s.start//8)+(s.start%8)-s.width+1 for s in ss],np.uint64),
                        masks=np.asarray([(1<<s.width)-1 for s in ss],np.uint64),signbits=np.asarray([1<<(s.width-1) if s.signed else 0 for s in ss],np.uint64),required=np.asarray([max(s.positions())//8+1 for s in ss])))
            self._plans[ident]=plans
        self.width=offset;self.slots=max((len(fields) for fields in self._fields.values()),default=0)

    def decode(self,frames):
        """Return int64 values, physical_present, task_active, allN×slots.

        A task-inactive fragment still carries observed predecessor values when
        its raw bits are physically present. Missing complete fields stay masked.
        Unknown IDs have zero values and both masks false; no history is invented.
        """
        if frames.dtype.names is None or not {'can_id','dlc','payload'}.issubset(frames.dtype.names):raise ValueError('Missing frame columns')
        ids,dlc,payload=frames['can_id'],frames['dlc'],frames['payload']
        if ids.shape!=(len(frames),) or dlc.shape!=(len(frames),):raise ValueError('Scalar ID/DLC columns required')
        if not np.issubdtype(ids.dtype,np.integer) or np.any((ids<0)|(ids>0x1fffffff)):raise ValueError('Invalid CAN ID')
        if not np.issubdtype(dlc.dtype,np.integer) or np.any((dlc<0)|(dlc>8)):raise ValueError('Invalid classic-CAN DLC')
        if payload.dtype!=np.uint8 or payload.shape!=(len(frames),8):raise ValueError('Expected padded uint8Nby8 payload')
        native=np.zeros((len(frames),self.slots),np.int64);physical=np.zeros_like(native,bool);tasks=np.zeros_like(native,bool)
        for ident in np.unique(ids):
            fields=self._fields.get(int(ident))
            if fields is None:continue
            rows=np.flatnonzero(ids==ident);p=np.ascontiguousarray(payload[rows]);lengths=dlc[rows]
            for plan in self._plans[int(ident)]:
                word=p.view('<u8' if plan['little'] else '>u8').reshape(-1).astype(np.uint64,copy=False)
                integer=(word[:,None]>>plan['shifts'])&plan['masks']
                value=(integer^plan['signbits']).astype(np.int64)-plan['signbits'].astype(np.int64)
                active=lengths[:,None]>=plan['required']
                index=np.ix_(rows,plan['slots']);native[index]=np.where(active,value,0);physical[index]=active;tasks[index]=active
            for field in fields:
                if field['kind']!='dense_masked_byte_fragment':continue
                slot=field['slot'];present=lengths>field['byte'];active=np.isin(lengths,field['task_dlcs'])
                value=project_masked_byte(p[:,field['byte']],field['byte_mask'])
                native[rows,slot]=np.where(present,value,0);physical[rows,slot]=present;tasks[rows,slot]=active
        return native,physical,tasks

    def overlap_exclusions(self):
        """Whole-field exclusion of all same-ID raw-bit overlaps, including self.

        Apply these exclusions to every temporal copy beforeB payload mixing;
        aliases/fragments cannot expose any target bit through another field.
        Other IDs are distinct raw payloads even at identical bit positions.
        """
        result={}
        for fields in self._fields.values():
            for target in fields:
                bits=set(target['positions_lsb'])
                result[target['global_index']]=[field['global_index'] for field in fields if bits.intersection(field['positions_lsb'])]
        return result


def encoded_field_bits(value,spec):
    """Inverse native integer to eight raw bytes+mask; no affine inversion."""
    lo,hi=spec['native_minimum'],spec['native_maximum'];integer=_integers(value,lo,hi)
    if integer.ndim!=0:raise ValueError('One scalar native field value required')
    value=int(integer)
    if value<0:value+=1<<spec['width']
    payload=np.zeros(8,np.uint8);mask=np.asarray(spec['raw_bit_masks'],np.uint8)
    for dense,position in enumerate(spec['positions_lsb']):payload[position//8]|=np.uint8(((value>>dense)&1)<<(position%8))
    return payload,mask
