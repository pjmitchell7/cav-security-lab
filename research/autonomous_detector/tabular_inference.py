"""Unpromoted inference-only mixed-ID decoder prototype.

Use with the existing StreamingCapture. History, feature assembly, per-batch
normalization validation and cache lifetime are unchanged. No normalization is
bound or cached here. Metadata tables are constructor snapshots, like the
existing PackedLayout plans. Partial-DLC field behavior is intentionally retained.
"""
import numpy as np
from features import Layout


class TabularLayout(Layout):
    def __init__(self,messages,vocab,mode):
        super().__init__(messages,vocab,mode)
        shape=(len(self.vocab)+1,self.slots)
        self._present=np.zeros(shape,bool);self._little=np.ones(shape,bool)
        self._shift=np.zeros(shape,np.uint64);self._mask=np.zeros(shape,np.uint64)
        self._sign=np.zeros(shape,np.uint64);self._modulus=np.zeros(shape,np.float64)
        self._factor=np.ones(shape,np.float64);self._offset=np.zeros(shape,np.float64)
        self._required=np.zeros(shape,np.uint8)
        for code,ident in enumerate(self.vocab,1):
            for slot,(kind,definition) in enumerate(self._fields[int(ident)]):
                self._present[code,slot]=True
                if kind=='signal':
                    s=definition
                    self._little[code,slot]=s.little
                    self._shift[code,slot]=s.start if s.little else 56-8*(s.start//8)+(s.start%8)-s.width+1
                    self._mask[code,slot]=(1<<s.width)-1
                    self._sign[code,slot]=(1<<(s.width-1)) if s.signed else 0
                    self._modulus[code,slot]=float(2**s.width)
                    self._factor[code,slot]=s.factor;self._offset[code,slot]=s.offset
                    self._required[code,slot]=max(s.positions())//8+1
                else:
                    byte,mask=definition
                    self._shift[code,slot]=8*byte;self._mask[code,slot]=mask
                    self._required[code,slot]=byte+1
        for value in vars(self).values():
            if isinstance(value,np.ndarray) and value.shape==shape:value.flags.writeable=False

    def decode(self,frames):
        if frames.dtype.names is None or not {'payload','dlc','can_id'}.issubset(frames.dtype.names):raise ValueError('Missing payload columns')
        payload,dlc,ids=frames['payload'],frames['dlc'],frames['can_id']
        if payload.dtype!=np.uint8 or payload.shape!=(len(frames),8):raise ValueError('Expected padded uint8 payload')
        if not np.issubdtype(dlc.dtype,np.integer) or np.any((dlc<0)|(dlc>8)):raise ValueError('Invalid classic-CAN DLC')
        if not np.issubdtype(ids.dtype,np.integer) or np.any((ids<0)|(ids>0x1fffffff)):raise ValueError('Invalid CAN ID')
        code=self.codes(ids)
        active=self._present[code]&(dlc[:,None]>=self._required[code])
        packed=np.ascontiguousarray(payload)
        little=packed.view('<u8').reshape(-1).astype(np.uint64,copy=False)
        big=packed.view('>u8').reshape(-1).astype(np.uint64,copy=False)
        words=np.where(self._little[code],little[:,None],big[:,None])
        integer=(words>>self._shift[code])&self._mask[code]
        values=integer.astype(np.float64)
        values=np.where((integer&self._sign[code])!=0,values-self._modulus[code],values)
        values=values*self._factor[code]+self._offset[code]
        if not np.isfinite(values[active]).all():raise ValueError('Nonfinite active decoded field')
        values=np.where(active,values,0.)
        if not np.isfinite(values).all():raise ValueError('Decoded field exceeds float64 range')
        return values,active
