"""Stdlib-only exact head-table format/byte/coordinate fixture; no scientificdata."""
import io,math
from types import SimpleNamespace
from joint_field_residual_010_v3 import FieldSpec
from predictive_transport_head_table_011 import HEADER,ROW_MAX,TABLE_MAX,coordinate,rows,write_table
from audit_predictive_transport_math_011_v2 import FIT

def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('Expected invalid table evidence rejection')

def run():
    target=FieldSpec(536870911,'WORD_BE:48:16',tuple(range(56,64))+tuple(range(48,56)))
    parent=FieldSpec(536870910,'WORD_BE:16:16',tuple(range(24,32))+tuple(range(16,24)))
    model=SimpleNamespace(target=target,parent=parent,fit_available=False,reason='PAIRED_FIT_REJECTED_NO_ALTERNATE_PARENT',selected_rows=768,matched_rows=768)
    def group(n):return dict(opportunities=n,active_bits=n*16,prediction_available=0,unavailable_by_reason={'1':n,'2':0,'3':0},total_nll={'null_native_nll':0.})
    g=group(283402);values=(float.fromhex('0x1.fffffffffffffp+1023'),float.fromhex('0x1.0000000000001p-1022'),0.)
    g['total_nll']=dict(zip(('null_native','context_native','context_bits'),values))
    record=dict(field=target,model=model,losses=dict(groups={'full':g,'range_only_failure':dict(g)}))
    encoded=rows('WORD_BE',FIT[2],record)
    assert coordinate(target)==(536870911,48,16) and target.bits[0]==56
    for line in encoded:
        assert len(line)<=ROW_MAX and len(line.decode('ascii').rstrip('\n').split('\t'))==22
        columns=line.decode('ascii').rstrip('\n').split('\t')
        assert columns[3:5]==['48','16'] and columns[6:9]==['536870910','16','16']
        assert tuple(float(x) for x in columns[19:22])==values
    stream=io.BytesIO();receipt=write_table(stream,(('WORD_BE',FIT[2],record),),expected_heads=1)
    assert receipt['rows']==2 and receipt['bytes']==len(stream.getvalue()) and stream.getvalue().startswith(('\t'.join(HEADER)+'\n').encode())
    null=SimpleNamespace(**dict(model.__dict__,parent=None));none=dict(record,model=null)
    assert rows('WORD_BE',FIT[2],none)[0].decode().split('\t')[6:9]==['NA','NA','NA']
    badfield=FieldSpec(1,'invented',tuple((0,2,3,4,5,6,7,8)));reject(lambda:coordinate(badfield))
    bad=dict(record,losses=dict(groups={'full':dict(g,opportunities=283403),'range_only_failure':g}));reject(lambda:rows('WORD_BE',FIT[2],bad))
    reject(lambda:write_table(io.BytesIO(),(('WORD_BE',FIT[2],record),('WORD_BE',FIT[2],record)),expected_heads=2))
    assert ROW_MAX==264 and TABLE_MAX==5373212 and TABLE_MAX+1024**2<8*1024**2
    return dict(passed=True,stdlib_only=True,rows=2,columns=22,BEstart_uses_minphysicalbit=True,parent_NA_consistent=True,exact_F64repr=True,invalid_interval_count_duplicate_rejected=True,all20352rows_absolute_plain_bound=TABLE_MAX,total_with1MiBJSON_bound=TABLE_MAX+1024**2,no_compression_assumption=True,no_actual_artifacts_or_likelihood_computation=True)
