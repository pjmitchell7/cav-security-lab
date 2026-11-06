"""Frozen offline ROAD coolant-target byte expert. Standard library only.

Only ID1255/physicalbyte5 is assessed. NO_ALARM says nothing about the rest of
the vehicle. Scores/cuts are loaded from exact frozen F64 hex, never refitted
or recomputed with the host's logarithm implementation.
"""
import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache
try:
    from .matched_byte_prior_019 import BytePrior
except ImportError:
    from matched_byte_prior_019 import BytePrior

MODEL_SHA256='22cc975a2687917c86615ef8e37d385747c69de704762dd4f59326d5fb857c15'
ARMS=('categorical','factorized')


def _require(ok,message):
    if not ok:raise ValueError(message)


def _validate_model(document):
    _require(document['schema']=='can019-portable-coolant-byte-expert-v1','Unsupported checkpoint schema')
    field=document['field']
    _require((field['can_id'],field['byte_index'],field['minimum_dlc'],field['physical_bits'])==
             (1255,5,6,list(range(40,48))),'Exact frozen raw coordinate')
    fit=document['fitting']
    _require(fit['total_dirichlet_strength']==1 and fit['alpha_per_code']=='1/256','Fixed strength-one categorical law')
    prior=BytePrior(tuple(fit['counts']),tuple(tuple(v) for v in fit['original_bit_counts']))
    _require(prior.n==fit['selected_complete_byte_rows']==1792,'Exact matched fitting population')
    prior.verify_mass() # exact probability/count algebra only, not log scoring
    _require(set(document['arms'])==set(ARMS),'Both fixed matched arms')
    tables={};cuts={}
    for arm in ARMS:
        model=document['arms'][arm];raw=model['nll_hex']
        _require(type(raw) is list and len(raw)==256 and all(type(v) is str for v in raw),'Complete256-code hex lookup')
        values=tuple(float.fromhex(v) for v in raw)
        _require(all(math.isfinite(v) and v>=0 and v.hex()==s for v,s in zip(values,raw)),'Canonical finite F64 losses')
        cut=float.fromhex(model['cut_hex']);p=model['calibration_point']
        _require(math.isfinite(cut) and cut.hex()==model['cut_hex'] and cut==model['cut_decimal'] and cut in values,'Exact frozen cut')
        _require(p['qualified'] is True and type(p['n']) is int and p['n']>=100 and
                 p['rank']==(99*(p['n']-1)+99)//100 and p['below']<=p['rank']<p['below']+p['at'] and
                 p['below']+p['at']+p['above']==p['n'],'Frozen higherq99/tie accounting')
        tables[arm]=values;cuts[arm]=cut
    return prior,tables,cuts


class FrozenCoolantExpert:
    def __init__(self,model_path=None):
        path=Path(model_path) if model_path is not None else Path(__file__).with_name('frozen_model.json')
        raw=path.read_bytes()
        _require(hashlib.sha256(raw).hexdigest()==MODEL_SHA256,'Checkpoint bytes differ from accepted frozen export')
        self._prior,self._tables,self._cuts=_validate_model(json.loads(raw))

    def score_frame(self,can_id,payload,dlc=None,*,include_factorized=False):
        """Assess one classic-CAN payload; standard or extended29bit ID.

        Omitted DLC means len(payload). A padded buffer never overrides an
        explicit shorter DLC. Truncated declared payload is unresolved even if
        its target byte happens to be present. No frame is transmitted.
        """
        if type(can_id) is not int or not 0<=can_id<=0x1fffffff:
            raise ValueError('CAN ID must be an exact integer in0..0x1fffffff')
        if not isinstance(payload,(bytes,bytearray,memoryview)):
            raise TypeError('Payload must be bytes, bytearray or a byte memoryview')
        view=memoryview(payload)
        if view.ndim!=1 or view.itemsize!=1:raise TypeError('Payload must expose one-dimensional bytes')
        data=view.tobytes()
        if len(data)>8:raise ValueError('Classic CAN payload length cannot exceed8')
        if dlc is None:dlc=len(data)
        if type(dlc) is not int or not 0<=dlc<=8:raise ValueError('DLC must be an exact integer in0..8')
        if type(include_factorized) is not bool:raise TypeError('include_factorized must be bool')
        if can_id!=1255:
            return dict(status='NOT_ASSESSED',decision=None,reason='OTHER_CAN_ID')
        if len(data)<dlc:
            return dict(status='UNRESOLVED',decision=None,reason='TRUNCATED_DECLARED_PAYLOAD')
        if dlc<6 or len(data)<6:
            return dict(status='UNRESOLVED',decision=None,reason='TARGET_BYTE_NOT_TRANSMITTED')
        code=data[5]
        def arm(name):
            loss=self._tables[name][code];cut=self._cuts[name];cross=loss>cut
            return dict(nll=loss,nll_hex=loss.hex(),cut=cut,cut_hex=cut.hex(),crosses_cut=cross,
                        decision='ALARM' if cross else 'NO_ALARM')
        result=dict(status='ASSESSED',can_id=1255,byte_index=5,native_code=code,
                    empirical_unseen=self._prior.counts[code]==0,**arm('categorical'))
        if include_factorized:result['factorized']=arm('factorized')
        return result


@lru_cache(maxsize=1)
def _expert():return FrozenCoolantExpert()


def score_frame(can_id,payload,dlc=None,*,include_factorized=False):
    return _expert().score_frame(can_id,payload,dlc,include_factorized=include_factorized)
