"""Packed causal002 snapshots and raw-bit A/B minibatch contracts.

Bit index=8*byte+LSB bit. No model, fitting-source I/O, or calibration here.
Native descriptor aliases are NOT extra Binput views: alias_mask is zero for
this one raw-bit current-message vector; exact target bits are removed once.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from decoder import Signal
from native_fields_002 import NativeLayout

MASKS=np.arange(64)[None,:]<8*np.arange(9)[:,None]


def bits(payload):return np.unpackbits(np.asarray(payload),axis=-1,bitorder='little')


def cache_schema(history_count):
    return dict(source_row=('i8',()),timestamp=('f8',()),can_id=('u4',()),id_code=('u2',()),payload=('u1',(8,)),dlc=('u1',()),
        lag_payload=('u1',(2,8)),lag_dlc=('u1',(2,)),lag_timestamp=('f8',(2,)),lag_ref=('i8',(2,)),
        history_payload=('u1',(history_count,8)),history_dlc=('u1',(history_count,)),history_timestamp=('f8',(history_count,)),history_ref=('i8',(history_count,)))


class CausalSnapshots:
    def __init__(self,vocab,capture_identity,fit_counts=False):
        vocab=np.asarray(vocab)
        if vocab.ndim!=1 or not np.issubdtype(vocab.dtype,np.integer) or np.any((vocab<0)|(vocab>0x1fffffff)) or np.any(np.diff(vocab.astype(np.int64))<=0):raise ValueError('Sorted unique ID vocabulary required')
        self.vocab=vocab.astype(np.int64);self.codes={int(i):j+1 for j,i in enumerate(vocab)};self.capture_identity=str(capture_identity)
        shape=(len(vocab)+1,2);self.payload=np.zeros(shape+(8,),np.uint8);self.dlc=np.zeros(shape,np.uint8);self.timestamp=np.zeros(shape,np.float64);self.ref=np.full(shape,-1,np.int64)
        self.last_bus=None;self.next_row=0;self.fit_counts=bool(fit_counts);self.unknown_frames=0
        self.counts={key:np.zeros((len(vocab)+1,64),np.int64) for key in ('a_observed','a_changed','b_observed','b_ones')}
    def observe(self,timestamp,can_id,dlc,payload,ordinal,emit=False):
        p=np.asarray(payload)
        if not np.isfinite(timestamp) or self.last_bus is not None and timestamp<self.last_bus:raise ValueError('Finite nondecreasing times required')
        if not isinstance(can_id,(int,np.integer)) or not 0<=int(can_id)<=0x1fffffff:raise ValueError('Invalid CAN ID')
        if not isinstance(dlc,(int,np.integer)) or not 0<=int(dlc)<=8 or p.dtype!=np.uint8 or p.shape!=(8,):raise ValueError('Invalid padded classic-CAN payload/DLC')
        if not isinstance(ordinal,(int,np.integer)) or int(ordinal)!=self.next_row:raise ValueError('Contiguous source ordinals required')
        if self.last_bus is not None and timestamp-self.last_bus>1:
            self.ref.fill(-1);self.payload.fill(0);self.dlc.fill(0);self.timestamp.fill(0)
        code=self.codes.get(int(can_id),0);snapshot=None
        if emit:
            snapshot=dict(source_row=np.int64(ordinal),timestamp=np.float64(timestamp),can_id=np.uint32(can_id),id_code=np.uint16(code),payload=p.copy(),dlc=np.uint8(dlc),
                lag_payload=self.payload[code].copy() if code else np.zeros((2,8),np.uint8),lag_dlc=self.dlc[code].copy() if code else np.zeros(2,np.uint8),
                lag_timestamp=self.timestamp[code].copy() if code else np.zeros(2,np.float64),lag_ref=self.ref[code].copy() if code else np.full(2,-1,np.int64),
                history_payload=self.payload[1:,0].copy(),history_dlc=self.dlc[1:,0].copy(),history_timestamp=self.timestamp[1:,0].copy(),history_ref=self.ref[1:,0].copy())
        if code:
            if self.fit_counts:
                current=bits(p);active=MASKS[int(dlc)];prior=MASKS[self.dlc[code,0]]&(self.ref[code,0]>=0);valid=active&prior
                self.counts['a_observed'][code]+=valid;self.counts['a_changed'][code]+=(current^bits(self.payload[code,0]))&valid
                self.counts['b_observed'][code]+=active;self.counts['b_ones'][code]+=current&active
            self.payload[code,1]=self.payload[code,0];self.dlc[code,1]=self.dlc[code,0];self.timestamp[code,1]=self.timestamp[code,0];self.ref[code,1]=self.ref[code,0]
            self.payload[code,0]=p;self.dlc[code,0]=dlc;self.timestamp[code,0]=timestamp;self.ref[code,0]=ordinal
        else:self.unknown_frames+=1
        self.last_bus=float(timestamp);self.next_row+=1
        return snapshot


def stack_snapshots(snapshots,history_count):
    schema=cache_schema(history_count)
    return {key:np.asarray([s[key] for s in snapshots],dtype=dtype).reshape((len(snapshots),)+shape) for key,(dtype,shape) in schema.items()}


def assert_references(packed):
    rows=packed['source_row'];n=len(rows)
    if np.asarray(packed['history_ref']).ndim!=2:raise ValueError('History reference matrix required')
    history_count=packed['history_ref'].shape[1]
    for key,(dtype,shape) in cache_schema(history_count).items():
        value=np.asarray(packed[key])
        if value.shape!=(n,)+shape or value.dtype!=np.dtype(dtype):raise ValueError('Packed cache shape/dtype differs: '+key)
    if not np.isfinite(packed['timestamp']).all() or np.any(rows<0):raise ValueError('Invalid current timestamp/source row')
    if np.any(packed['id_code']>history_count) or np.any(packed['can_id']>0x1fffffff):raise ValueError('Invalid packed ID/code')
    if any(np.any(packed[key]>8) for key in ('dlc','lag_dlc','history_dlc')):raise ValueError('Invalid packed DLC')
    for name,times in (('lag_ref','lag_timestamp'),('history_ref','history_timestamp')):
        refs=packed[name];present=refs>=0
        if np.any(present&(refs>=rows[:,None])):raise ValueError('Current/future source reference')
        age=packed['timestamp'][:,None]-packed[times]
        if np.any(present&((age<0)|~np.isfinite(age))):raise ValueError('Invalid precise history age')
    if packed['payload'].shape!=(n,8):raise ValueError('Malformed packed batch')


def a_batch(packed,fitting_counts):
    if len(packed['source_row'])>512:raise ValueError('Expand at most512 packed rows per minibatch')
    assert_references(packed);code=packed['id_code'].astype(np.int64);current=bits(packed['payload']);lag=bits(packed['lag_payload'])
    current_mask=MASKS[packed['dlc']];presence=packed['lag_ref']>=0;lag_masks=MASKS[packed['lag_dlc']]&presence[:,:,None]
    ages=np.where(presence,packed['timestamp'][:,None]-packed['lag_timestamp'],0.)
    previous=(lag[:,0]^lag[:,1])&(lag_masks[:,0]&lag_masks[:,1]);target=(current^lag[:,0])&(current_mask&lag_masks[:,0])
    fitting_counts=np.asarray(fitting_counts)
    if fitting_counts.shape!=(packed['history_ref'].shape[1]+1,64) or not np.issubdtype(fitting_counts.dtype,np.integer) or np.any(fitting_counts<0):raise ValueError('A fitting-count table differs')
    support=fitting_counts[code]>0;available=current_mask&lag_masks[:,0]&support&(code[:,None]>0)
    warnings=dict(unknown=code==0,no_current_bits=~current_mask.any(1),missing_prior_bits=(current_mask&~lag_masks[:,0]).any(1),missing_fitting_support=(current_mask&~support).any(1))
    warnings['core_unavailable']=np.logical_or.reduce(list(warnings.values()))
    inputs=dict(id_codes=code,previous_xor=previous.astype(np.float32),current_mask=current_mask,lag_masks=lag_masks,ages=ages,presence=presence,dlc=np.column_stack((packed['dlc'],packed['lag_dlc'])).astype(np.int64))
    return inputs,target.astype(np.float32),available,warnings


def b_row_batch(packed,metadata_only=False):
    if len(packed['source_row'])>512:raise ValueError('Expand at most512 packed rows per minibatch')
    assert_references(packed);n=len(packed['id_code']);history_count=packed['history_ref'].shape[1]
    mode=np.broadcast_to(np.asarray(metadata_only,bool),(n,)).copy();query=packed['id_code'].astype(np.int64)
    age=packed['timestamp'][:,None]-packed['history_timestamp'];present=(packed['history_ref']>=0)&(age>=0)&(age<=1)
    own=np.arange(1,history_count+1)[None,:]==query[:,None];present&=~own
    history_mask=MASKS[packed['history_dlc']]&present[:,:,None];history=bits(packed['history_payload'])&history_mask
    history=np.where(mode[:,None,None],0,history).astype(np.float32)
    current_mask=MASKS[packed['dlc']];current=bits(packed['payload'])&current_mask;current=np.where(mode[:,None],0,current).astype(np.float32)
    return dict(query_id=query,current_bits=current,current_mask=current_mask,current_dlc=packed['dlc'].astype(np.int64),
        history_bits=history,history_masks=history_mask,history_id_codes=np.where(present,np.arange(1,history_count+1)[None,:],0).astype(np.int64),
        history_age_seconds=np.where(present,age,0.),history_present=present,history_dlc=np.where(present,packed['history_dlc'],0).astype(np.int64),metadata_only=mode)


def b_query_batch(packed,row_indices,field_codes,qualification,layout):
    assert_references(packed)
    row_indices=np.asarray(row_indices);field_codes=np.asarray(field_codes)
    if row_indices.ndim!=1 or field_codes.shape!=row_indices.shape or not np.issubdtype(row_indices.dtype,np.integer) or not np.issubdtype(field_codes.dtype,np.integer):raise ValueError('Aligned integer query rows/field codes required')
    if np.any((row_indices<0)|(row_indices>=len(packed['id_code']))) or np.any((field_codes<0)|(field_codes>layout.width)):raise ValueError('Invalid query index/code')
    target=np.zeros((len(row_indices),64),bool);train=np.zeros(len(row_indices),bool);activation=np.zeros(len(row_indices),bool)
    for q,(row,code) in enumerate(zip(row_indices,field_codes)):
        if code==0:continue
        spec=layout.specs[int(code)-1]
        if int(packed['can_id'][row])!=spec['can_id']:raise ValueError('Field query routed to another source ID')
        target[q,spec['positions_lsb']]=True
        entry=qualification[str(spec['global_index'])];train[q]=bool(entry['qualified']);activation[q]=int(packed['dlc'][row]) in spec['task_dlcs']
    current_mask=MASKS[packed['dlc'][row_indices]];complete=np.all(~target|current_mask,axis=1)&target.any(1)
    age=packed['timestamp'][:,None]-packed['history_timestamp'];present=(packed['history_ref']>=0)&(age>=0)&(age<=1)
    present&=np.arange(1,packed['history_ref'].shape[1]+1)[None,:]!=packed['id_code'][:,None]
    current_other=(current_mask&~target).any(1);other_history=(present&(packed['history_dlc']>0))[row_indices].any(1);context=current_other|other_history
    inputs=dict(field_codes=field_codes.astype(np.int64),target_mask=target,alias_mask=np.zeros_like(target),task_qualified=train&activation)
    diagnostics=dict(train_qualified=train,task_active_at_current_dlc=activation,target_complete=complete,permitted_current_other_bits=current_other,permitted_other_history=other_history,context_available=context,relational_available=train&activation&complete&context)
    return inputs,diagnostics


def sanitize_current_queries(row_inputs,row_indices,query_inputs):
    """Reference before-encoder masking; optimized network must do the same."""
    rows=np.asarray(row_indices);allowed=row_inputs['current_mask'][rows]&~(query_inputs['target_mask']|query_inputs['alias_mask'])
    return row_inputs['current_bits'][rows]*allowed,allowed


class SelectedTaskCounts:
    def __init__(self,layout):self.layout=layout;self.counts={}
    def observe(self,frame):
        native,_,tasks=self.layout.decode(frame)
        for row,ident in enumerate(frame['can_id']):
            group=self.layout.groups.get(int(ident),[])
            for slot in np.flatnonzero(tasks[row,:len(group)]):
                counter=self.counts.setdefault(str(int(group[slot])),Counter());counter[int(native[row,slot])]+=1
    def serializable(self):return {key:[[value,count] for value,count in sorted(counter.items())] for key,counter in self.counts.items()}


def qualify_tasks(layout,per_capture_counts):
    result={}
    for spec in layout.specs:
        key=str(spec['global_index']);combined=Counter();varied=0;by_capture={}
        for capture,fields in per_capture_counts.items():
            counts=Counter({int(value):int(count) for value,count in fields.get(key,[])})
            if any(count<=0 for count in counts.values()):raise ValueError('Task counts must be positive')
            combined.update(counts);varied+=len(counts)>=2;by_capture[capture]=sum(counts.values())
        total=sum(combined.values());modal_count=max(combined.values(),default=0);nonmodal=total-modal_count
        reasons=[]
        if total<128:reasons.append('fewer_than128selected_observations')
        if nonmodal<16:reasons.append('fewer_than16nonmodal_observations')
        if varied<2:reasons.append('variation_in_fewer_than2fit_captures')
        modal=min((value for value,count in combined.items() if count==modal_count),default=None)
        result[key]=dict(qualified=not reasons,selected_observations=total,nonmodal_observations=nonmodal,modal_native_value=modal,varying_fit_captures=varied,selected_counts_by_capture=by_capture,reasons=reasons)
    return result


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()


def descriptor_layout(document,vocab):
    """Reconstruct the accepted NativeLayout using only frozen descriptors."""
    if document.get('version')!=NativeLayout.VERSION:raise ValueError('Native descriptor version differs')
    messages={}
    for spec in document['specs']:
        if spec['kind']=='published_encoded_integer':
            messages.setdefault(spec['can_id'],[]).append(Signal('anonymous_'+str(spec['source_signal_ordinal']),spec['dbc_start'],spec['width'],spec['dbc_little_endian'],spec['signed'],spec['affine_factor'],spec['affine_offset']))
    layout=NativeLayout(messages,np.asarray(vocab,np.int64))
    if layout.specs!=document['specs'] or layout.width!=document['width'] or layout.slots!=document['slots']:raise ValueError('Native descriptor reconstruction differs')
    return layout


class PackedDataset:
    """Read-only preparation loader; callers own the numerical phase lease.

    `batch` returns copied packed arrays plus global_row/capture_code lineage.
    `identities` concatenates only metadata, never expanded payload histories.
    Source-row order is precisely the001 selected-row concatenation order.
    """
    def __init__(self,manifest_path,verify=True):
        self.path=Path(manifest_path).resolve();self.manifest=json.loads(self.path.read_text(encoding='utf-8'))
        if self.manifest.get('schema')!='packed-causal-features-002-v1' or self.manifest.get('complete') is not True:raise ValueError('Complete002 cache manifest required')
        self.vocab=np.asarray(self.manifest['vocabulary'],np.int64);self.vocab.flags.writeable=False
        self.shards=self.manifest['shards'];self.capture_names=tuple(s['capture'] for s in self.shards);self.rows=self.manifest['selected_rows']
        self._arrays=[];self._ends=[];offset=0;self.capture_counts={}
        for shard in self.shards:
            if shard['selected_offset']!=offset:raise ValueError('Noncontiguous selected-row lineage')
            complete_path=Path(shard['directory'])/'COMPLETE.json'
            if verify and file_sha(complete_path)!=shard['completion_sha256']:raise ValueError('Completed shard changed')
            receipt=json.loads(complete_path.read_text(encoding='utf-8'))
            if not receipt.get('complete') or receipt['capture']!=shard['capture'] or receipt['rows']!=shard['rows']:raise ValueError('Shard identity differs')
            for name,expected in receipt['files'].items():
                if verify and file_sha(Path(shard['directory'])/name)!=expected:raise ValueError('Packed shard hash differs: '+name)
            arrays={key:np.load(Path(shard['directory'])/(key+'.npy'),mmap_mode='r',allow_pickle=False) for key in cache_schema(len(self.vocab))}
            for key,(dtype,shape) in cache_schema(len(self.vocab)).items():
                if arrays[key].dtype!=np.dtype(dtype) or arrays[key].shape!=(shard['rows'],)+shape:raise ValueError('Packed schema differs: '+key)
            self._arrays.append(arrays);offset+=shard['rows'];self._ends.append(offset)
            with np.load(Path(shard['directory'])/'COUNTS.npz',allow_pickle=False) as archive:self.capture_counts[shard['capture']]={key:archive[key] for key in archive.files}
            for array in self.capture_counts[shard['capture']].values():array.flags.writeable=False
        if offset!=self.rows:raise ValueError('Selected-row total differs')
        for key in ('qualification','base_counts','native_layout'):
            item=self.manifest[key]
            if verify and file_sha(item['path'])!=item['sha256']:raise ValueError('Preparation metadata hash differs: '+key)
        self.qualification=json.loads(Path(self.manifest['qualification']['path']).read_text(encoding='utf-8'))
        document=json.loads(Path(self.manifest['native_layout']['path']).read_text(encoding='utf-8'));self.layout=descriptor_layout(document,self.vocab);specs=self.layout.specs
        self.field_codes=np.arange(1,len(specs)+1,dtype=np.int64)
        self.qualified_field_codes=np.asarray([int(key)+1 for key,value in self.qualification.items() if value['qualified']],np.int64)
        with np.load(self.manifest['base_counts']['path'],allow_pickle=False) as archive:self.counts={key:archive[key] for key in archive.files}
        for array in self.counts.values():array.flags.writeable=False
    @property
    def identities(self):
        dtype=[('global_row','i8'),('capture_code','u1'),('source_row','i8'),('timestamp','f8'),('can_id','u4'),('id_code','u2')]
        out=np.empty(self.rows,dtype);offset=0
        for capture_code,(shard,arrays) in enumerate(zip(self.shards,self._arrays)):
            count=shard['rows'];out['global_row'][offset:offset+count]=np.arange(offset,offset+count);out['capture_code'][offset:offset+count]=capture_code
            for key in ('source_row','timestamp','can_id','id_code'):out[key][offset:offset+count]=arrays[key]
            offset+=count
        out.flags.writeable=False;return out
    def batch(self,indices):
        indices=np.asarray(indices)
        if indices.ndim!=1 or not np.issubdtype(indices.dtype,np.integer) or np.any((indices<0)|(indices>=self.rows)) or len(indices)>512:raise ValueError('Up to512 valid global row indices required')
        indices=indices.astype(np.int64,copy=False);codes=np.searchsorted(self._ends,indices,side='right');out={key:np.empty((len(indices),)+shape,dtype) for key,(dtype,shape) in cache_schema(len(self.vocab)).items()}
        for code in np.unique(codes):
            take=codes==code;local=indices[take]-self.shards[int(code)]['selected_offset']
            for key in out:out[key][take]=self._arrays[int(code)][key][local]
        out.update(global_row=indices.copy(),capture_code=codes.astype(np.uint8));return out
    def iter_batches(self,batch_size=512,order=None):
        if not isinstance(batch_size,int) or not 1<=batch_size<=512:raise ValueError('Batch size1..512 required')
        order=np.arange(self.rows,dtype=np.int64) if order is None else np.asarray(order)
        for lo in range(0,len(order),batch_size):
            indices=order[lo:lo+batch_size];yield indices,self.batch(indices)
