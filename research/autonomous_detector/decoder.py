"""Restricted classic-CAN DBC parser, explicit external diagnostic provenance."""
import re
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Signal:
    name:str
    start:int
    width:int
    little:bool
    signed:bool
    factor:float=1.
    offset:float=0.
    def positions(self):
        if not 1<=self.width<=64 or not 0<=self.start<64:raise ValueError('Invalid field extent')
        if self.little:out=list(range(self.start,self.start+self.width))
        else:
            out=[];position=self.start
            for _ in range(self.width):out.append(position);position=position+15 if position%8==0 else position-1
        if any(p<0 or p>=64 for p in out):raise ValueError('Field exceeds classic-CAN payload')
        return out
    def decode(self,payload,dlc):
        payload=np.asarray(payload);dlc=np.asarray(dlc)
        if payload.ndim!=2 or payload.shape[1]!=8 or payload.dtype!=np.uint8 or dlc.shape!=(len(payload),):raise ValueError('Expected uint8 N by8 and DLC vector')
        positions=self.positions();valid=np.all(np.array(positions)[None,:]//8<dlc[:,None],axis=1);value=np.zeros(len(payload),np.uint64)
        for i,p in enumerate(positions):
            bit=((payload[:,p//8]>>(p%8))&1).astype(np.uint64)
            if self.little:value|=bit<<i
            else:value=(value<<1)|bit
        result=value.astype(np.float64)
        if self.signed:result=np.where(value&(np.uint64(1)<<np.uint64(self.width-1)),result-float(2**self.width),result)
        result=result*self.factor+self.offset;result[~valid]=np.nan
        return result,valid

def parse(text):
    messages={};current=None
    message=re.compile(r'^BO_\s+(\d+)\s+([^:]+):\s+(\d+)\s+\S+')
    signal=re.compile(r'^\s*SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s+\(([^,]+),([^\)]+)\)')
    for line in text.splitlines():
        m=message.match(line)
        if m:
            current=int(m[1]);length=int(m[3])
            if not 0<=current<=0x1fffffff or not 0<=length<=8 or current in messages:raise ValueError('Invalid/duplicate message')
            messages[current]=[];continue
        if line.lstrip().startswith('SG_ '):
            m=signal.match(line)
            if m is None or current is None:raise ValueError('Unsupported signal grammar/multiplexing')
            s=Signal(m[1],int(m[2]),int(m[3]),m[4]=='1',m[5]=='-',float(m[6]),float(m[7]));s.positions();messages[current].append(s)
    if not messages:raise ValueError('No message definitions')
    return messages

def decode_message(messages,can_id,payload,dlc):
    fields=messages.get(int(can_id),[])
    if not fields:return np.empty((len(payload),0)),np.empty((len(payload),0),bool)
    values,masks=zip(*(s.decode(payload,dlc) for s in fields))
    return np.column_stack(values),np.column_stack(masks)
