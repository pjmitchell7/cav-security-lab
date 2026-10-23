"""Small-member extraction and exact provider/raw decoder correspondence."""
import sys,csv,io,json,zipfile,hashlib,time
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from decoder import parse,decode_message
BASE=Path(__file__).resolve().parents[2];OUT=BASE/'outputs/detector-engineering/autonomous';DEST=OUT/'external_reference';DATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1');ZIP=Path('C:/Users/mitch/Documents/cav-security-lab/data/raw/road/road.zip')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    return h.hexdigest()
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def main():
    start=time.monotonic();assert not (DEST/'PARITY.json').exists(),'Completed parity is immutable';DEST.mkdir(exist_ok=True);z=zipfile.ZipFile(ZIP);members={'anonymized.dbc':'road/signal_extractions/DBC/anonymized.dbc','provider_readme.md':'road/readme.md','provider_ambient_metadata.json':'road/signal_extractions/ambient/metadata.json','provider_attack_metadata.json':'road/signal_extractions/attacks/metadata.json'};receipt=[]
    for name,member in members.items():
        entry=z.getinfo(member);assert entry.file_size<65536;content=z.read(member)
        if (DEST/name).exists():assert (DEST/name).read_bytes()==content,'Existing reference member changed'
        else:
            with (DEST/name).open('xb') as f:f.write(content)
        receipt.append(dict(member=member,path=str(DEST/name),bytes=len(content),sha256=hashlib.sha256(content).hexdigest(),zip_CRC_validated=True))
    messages=parse((DEST/'anonymized.dbc').read_text());layout=[]
    for can_id,fields in messages.items():
        seen=set();covered=set()
        for field in fields:
            assert field.name not in seen;seen.add(field.name);covered.update(field.positions())
        layout.append(dict(can_id=can_id,field_count=len(fields),fields=[dict(name=s.name,start=s.start,width=s.width,little=s.little,signed=s.signed,factor=s.factor,offset=s.offset,positions=s.positions()) for s in fields],covered_payload_bits=sorted(covered),uncovered_payload_bits=sorted(set(range(64))-covered)))
    write(DEST/'LAYOUT.json',layout)
    write(DEST/'PROVENANCE.json',dict(classification='Externally supplied decoder, exposed-data diagnostic feature reference; not a train-only learned decoder, not physical labels or mathematical upper bound',archive=str(ZIP),archive_sha256=sha(ZIP),archive_bytes=ZIP.stat().st_size,members=receipt,message_definitions=len(messages),signal_definitions=sum(map(len,messages.values())),source_note='ROAD section6.3 derives published decoder from10ambient dynamometer captures overlapping ourcalibration/benign test allocation',roles='Use immutable original manifest, not archive folders; ambient signal folder also contains attack CSVs'))
    metadata=json.loads((DATA/'metadata.json').read_text());rows=[r for r in metadata['segments'] if r['role']=='benign'];seen={i:0 for i in messages};captured=[];checks=0;maxerror=0.;max_time_error=0.
    for row in rows:
        source=np.load(DATA/row['file'],mmap_mode='r');assert np.all(source['label']==0);names=[n for n in z.namelist() if not n.startswith('__MACOSX') and n.endswith('/'+row['capture']+'.csv')];assert names;name=sorted(names)[0];provider=csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf-8'));pointer=0;sample_rows={};sample_values={};scanned=0
        for r in provider:
            scanned+=1
            if scanned>100000:break
            can_id=int(r['ID']);elapsed=float(r['Time']);limit=min(len(source),pointer+1000)
            while pointer<limit:
                t=float(source['timestamp'][pointer]-source['timestamp'][0])
                if abs(t-elapsed)<=1e-4 and int(source['can_id'][pointer])==can_id:break
                if t>elapsed+1e-4:raise AssertionError(f'Provider/source order mismatch {row["capture"]}:{scanned}')
                pointer+=1
            assert pointer<limit,'Provider record did not match raw rows'
            max_time_error=max(max_time_error,abs(t-elapsed));fields=messages.get(can_id,[])
            if fields and len(sample_rows.get(can_id,[]))<8:
                sample_rows.setdefault(can_id,[]).append(pointer);sample_values.setdefault(can_id,[]).append([float(r[f'Signal_{j+1}_of_ID']) for j in range(len(fields))])
            pointer+=1
        for can_id,idx in sample_rows.items():
            f=source[np.array(idx)];values,valid=decode_message(messages,can_id,f['payload'],f['dlc']);expected=np.array(sample_values[can_id]);assert valid.all();error=np.abs(values-expected);maxerror=max(maxerror,float(error.max()));np.testing.assert_array_equal(values,expected);checks+=values.size;seen[can_id]+=len(idx)
        captured.append(dict(capture=row['capture'],split=row['split'],member=name,provider_rows_scanned=min(scanned,100000),raw_rows_advanced=pointer,sampled_messages=sum(map(len,sample_rows.values())),message_layouts=len(sample_rows)));write(DEST/'PARITY_PROGRESS.json',dict(captures=len(captured),layouts_seen=sum(n>0 for n in seen.values()),value_checks=checks,elapsed_seconds=time.monotonic()-start))
        assert time.monotonic()-start<600
    missing=[i for i,n in seen.items() if n==0];assert not missing,f'Unvalidated message layouts:{missing}'
    result=dict(passed=True,external_decoder_diagnostic_only=True,field_order='DBC textual Unknown_j corresponds exactly to provider Signal_(j+1)_of_ID on matched rows',message_layouts_checked=len(messages),signals_checked=sum(map(len,messages.values())),maximum_field_width=max(s.width for fs in messages.values() for s in fs),decoded_value_checks=checks,maximum_absolute_error=maxerror,maximum_timestamp_difference_seconds=max_time_error,timestamp_matching='Original row order and CAN-ID exact, time within published100microsecond hardwareaccuracy. Provider may increment duplicate timestamps by1microsecond; original source times never changed.',captures=captured,samples_per_ID=seen,source_sha256={str(Path(__file__)):sha(__file__),str(Path(__file__).with_name('decoder.py')):sha(Path(__file__).with_name('decoder.py')),str(DATA/'metadata.json'):sha(DATA/'metadata.json')},seconds=time.monotonic()-start,limits='Provider prefix sampling covers every layout and all its fields, not every message in complete CSVs. No model fitting, no physical labels, no decoder learning or clean heldout claim.')
    write(DEST/'PARITY.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('captures','samples_per_ID','source_sha256')}),flush=True)
if __name__=='__main__':main()
