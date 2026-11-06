"""Portable synthetic/lookup tests; optional acceptedJSON parity, no raw data."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from detector import FrozenCoolantExpert,MODEL_SHA256,ARMS,_validate_model


def run():
    path=Path(__file__).with_name('frozen_model.json');raw=path.read_bytes();document=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==MODEL_SHA256
    expert=FrozenCoolantExpert();checked=0;rejected=0
    def bad(call):
        nonlocal rejected
        try:call()
        except (ValueError,TypeError,KeyError,OverflowError):rejected+=1;return
        raise AssertionError('Malformed input accepted')
    for code in range(256):
        data=bytes((0,0,0,0,0,code,0,0));result=expert.score_frame(1255,data,8,include_factorized=True)
        for arm in ARMS:
            value=result if arm=='categorical' else result[arm]
            expected=document['arms'][arm]
            assert value['nll'].hex()==expected['nll_hex'][code]
            assert value['crosses_cut']==(float.fromhex(expected['nll_hex'][code])>float.fromhex(expected['cut_hex']))
            checked+=1
        assert expert.score_frame(1255,bytearray(data),8)['nll_hex']==result['nll_hex']
        assert expert.score_frame(1255,memoryview(data),8)['nll_hex']==result['nll_hex']
    for arm in ARMS:
        values=document['arms'][arm]['nll_hex'];cut=document['arms'][arm]['cut_hex']
        tie=values.index(cut);above=next(i for i,v in enumerate(values) if float.fromhex(v)>float.fromhex(cut))
        def value(code):
            r=expert.score_frame(1255,bytes(5)+bytes([code]),include_factorized=True)
            return r if arm=='categorical' else r[arm]
        assert value(tie)['decision']=='NO_ALARM' and value(above)['decision']=='ALARM'
    assert expert.score_frame(208,bytes(8),8)['status']=='NOT_ASSESSED'
    assert expert.score_frame(0x1fffffff,bytes(8),8)['status']=='NOT_ASSESSED'
    assert expert.score_frame(1255,bytes(8),5)['status']=='UNRESOLVED'
    assert expert.score_frame(1255,bytes(7),8)['reason']=='TRUNCATED_DECLARED_PAYLOAD'
    assert expert.score_frame(1255,bytes(5))['status']=='UNRESOLVED'
    assert expert.score_frame(1255,bytes(6))['status']=='ASSESSED'
    for identifier in (-1,0x20000000,True,1255.,None):bad(lambda identifier=identifier:expert.score_frame(identifier,bytes(8)))
    for dlc in (-1,9,True,6.):bad(lambda dlc=dlc:expert.score_frame(1255,bytes(8),dlc))
    for payload in (None,[0]*8,'12345678',bytes(9)):bad(lambda payload=payload:expert.score_frame(1255,payload))
    bad(lambda:expert.score_frame(1255,bytes(8),include_factorized=1))
    invalid=deepcopy(document);invalid['fitting']['counts'][0]+=1;bad(lambda:_validate_model(invalid))
    invalid=deepcopy(document);invalid['arms']['categorical']['nll_hex'].pop();bad(lambda:_validate_model(invalid))
    invalid=deepcopy(document);invalid['field']['minimum_dlc']=5;bad(lambda:_validate_model(invalid))
    invalid=deepcopy(document);invalid['fitting']['original_bit_counts'][0][0]+=1;bad(lambda:_validate_model(invalid))
    return dict(passed=True,code_arm_lookup_checks=checked,strict_ties=True,invalid_rejections=rejected,raw_data_or_NumPy_used=False)


def accepted_capture_parity(directory,native_path,acceptance_path):
    """SavedJSON-only port check, not a fresh performance experiment."""
    directory=Path(directory);native_raw=Path(native_path).read_bytes();acceptance_raw=Path(acceptance_path).read_bytes()
    model=json.loads(Path(__file__).with_name('frozen_model.json').read_bytes());p=model['provenance']
    assert hashlib.sha256(native_raw).hexdigest()==p['producer_native_sha256']
    assert hashlib.sha256(acceptance_raw).hexdigest()==p['accepted_scientific_replay_sha256']
    native=json.loads(native_raw);acceptance=json.loads(acceptance_raw)
    assert native['native_exit_code']==0 and native['normal_terminal_verified'] and acceptance['passed']
    assert acceptance['result']['independent_scientific_replay_complete'] and not acceptance['errors']
    expert=FrozenCoolantExpert();captures=0;cells=0;matching=0;table_checks=0;totals=[[0]*4 for a in ARMS]
    for name,reference in native['artifact_inventory'].items():
        raw=(directory/name).read_bytes()
        assert len(raw)==reference['bytes'] and hashlib.sha256(raw).hexdigest()==reference['sha256']
        document=json.loads(raw)
        if name in ('FIT_FROZEN.json','CAL_FROZEN.json'):
            for arm in ARMS:
                for code,value in enumerate(document['score_tables'][arm]):
                    assert float(value).hex()==model['arms'][arm]['nll_hex'][code]
                    table_checks+=1
            if name=='FIT_FROZEN.json':
                assert document['histogram']==model['fitting']['counts']
                assert document['original_HEADS_bit_counts']==model['fitting']['original_bit_counts']
            else:
                for arm in ARMS:
                    assert document['points'][arm]['cut_hex']==model['arms'][arm]['cut_hex']
        if not isinstance(document,dict) or 'code_histogram' not in document or 'all_code_counts' not in document:continue
        captures+=1;matching+=document['matching_rows'];aggregate=[[0]*4 for a in ARMS]
        for code in range(256):
            result=expert.score_frame(1255,bytes(5)+bytes([code])+bytes(2),8,include_factorized=True)
            unresolved=expert.score_frame(1255,bytes(5)+bytes([code])+bytes(2),5)
            assert unresolved['status']=='UNRESOLVED'
            resolved_n=document['code_histogram'][code];missing=document['missing_geometry_payload_histogram'][code]
            for a,arm in enumerate(ARMS):
                scored=result if a==0 else result[arm];cross=resolved_n*int(scored['crosses_cut'])
                tie=resolved_n*int(scored['nll_hex']==scored['cut_hex'])
                expected=[resolved_n+missing,cross,resolved_n-cross,missing,tie]
                assert document['all_code_counts'][code][a]==expected
                for j in range(4):aggregate[a][j]+=expected[j]
                cells+=1
        assert aggregate==document['groups']['all']
        for a in range(2):
            for j in range(4):totals[a][j]+=aggregate[a][j]
    assert captures==17 and matching==51287 and table_checks==1024
    return dict(passed=True,captures=captures,accepted_FIT_CAL_bitexact_table_checks=table_checks,code_arm_count_checks=cells,matching_rows=matching,
                cross_noncross_unresolved_totals=totals,scope='Already accepted savedJSON count/lookup parity only; no raw replay or new performance test.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--accepted-directory');parser.add_argument('--native');parser.add_argument('--acceptance')
    args=parser.parse_args();result=run()
    if args.accepted_directory:
        if not args.native or not args.acceptance:parser.error('SavedJSON parity also needs --native and --acceptance')
        result['accepted_capture_parity']=accepted_capture_parity(args.accepted_directory,args.native,args.acceptance)
    print(json.dumps(result,sort_keys=True))
