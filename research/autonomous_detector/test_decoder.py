import unittest
import numpy as np
from decoder import Signal,parse,decode_message
class Contracts(unittest.TestCase):
    def test_motorola_cross_byte(self):
        s=Signal('x',7,16,False,False);p=np.array([[0x12,0x34,0,0,0,0,0,0]],np.uint8);v,m=s.decode(p,np.array([2]));self.assertEqual(v[0],0x1234);self.assertTrue(m[0])
    def test_little_signed_scale(self):
        s=Signal('x',0,16,True,True,2,3);p=np.array([[0xfe,0xff,0,0,0,0,0,0]],np.uint8);v,m=s.decode(p,np.array([2]));self.assertEqual(v[0],-1)
    def test_motorola_signed_DLC(self):
        s=Signal('x',7,16,False,True);p=np.array([[0xff,0xfe,0,0,0,0,0,0]],np.uint8);v,m=s.decode(np.repeat(p,2,axis=0),np.array([2,1]));self.assertEqual(v[0],-2);self.assertTrue(np.isnan(v[1]));self.assertEqual(m.tolist(),[True,False])
    def test_first_last_and_unsupported(self):
        p=np.array([[128,0,0,0,0,0,0,1]],np.uint8)
        for start in (7,56):self.assertEqual(Signal('x',start,1,False,False).decode(p,np.array([8]))[0][0],1)
        with self.assertRaises(ValueError):Signal('x',63,9,True,False).positions()
        with self.assertRaises(ValueError):parse('BO_ 1 m: 8 X\n SG_ x M : 0|1@1+ (1,0) [0|1] "" X')
    def test_parse_and_unknown(self):
        m=parse('BO_ 1 m: 8 X\n SG_ x : 7|8@0+ (1,0) [0|255] "" X');p=np.zeros((2,8),np.uint8);self.assertEqual(decode_message(m,1,p,np.full(2,8))[0].shape,(2,1));self.assertEqual(decode_message(m,999,p,np.full(2,8))[0].shape,(2,0))
if __name__=='__main__':unittest.main()
