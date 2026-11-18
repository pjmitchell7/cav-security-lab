"""Decoder-free raw A primitives. No source I/O, model or qualification.

Cache schema and causal/A formulas are extracted unchanged from features_002;
the only removed work is B count accumulation. Historical A42 qualification
requires separate actual vocab/ordinal/count/tensor/reference/score/flag proof.
"""
import numpy as np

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
        self.counts={key:np.zeros((len(vocab)+1,64),np.int64) for key in ('a_observed','a_changed')}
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



def iter_selected_snapshots(frames,builder,selected_ordinals):
    """Consume EVERY source frame; emit only exact selected source ordinals.

    Consume the iterator to exhaustion before using final counts. A selected
    predecessor is never substituted for the true immediately preceding frame.
    """
    selected=np.asarray(selected_ordinals)
    if selected.ndim!=1 or not np.issubdtype(selected.dtype,np.integer) or np.any((selected<0)|(selected>=len(frames))) or np.any(np.diff(selected)<=0) or builder.next_row!=0:raise ValueError('Sorted unique selected ordinals and fresh capture required')
    cursor=0
    for ordinal,frame in enumerate(frames):
        emit=cursor<len(selected) and ordinal==int(selected[cursor])
        snapshot=builder.observe(frame['timestamp'],frame['can_id'],frame['dlc'],frame['payload'],ordinal,emit=emit)
        if emit:cursor+=1;yield snapshot
    if cursor!=len(selected):raise ValueError('Every selected source ordinal must be emitted')
