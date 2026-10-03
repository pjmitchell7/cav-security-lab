import tempfile, unittest
from pathlib import Path
import numpy as np
from cavlab.can_data import FRAME
from cavlab.road_timing_sources import decimal_timestamp_ticks, read_road_timestamp_ticks

class ExactRoadTimestampTests(unittest.TestCase):
    def setUp(self): self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.path=Path(self.temp.name)/'capture.log'
    def prepared(self, lines):
        rows=[]
        for line in lines:
            stamp, rest=line[1:].split(') ',1); iface, frame=rest.split(); identity, data=frame.split('#')
            payload=bytes.fromhex(data); arr=np.zeros(8,dtype=np.uint8);arr[:len(payload)]=list(payload)
            rows.append((float(stamp),int(identity,16),len(payload),arr,0,0.,0.))
        return np.array(rows,dtype=FRAME)
    def test_decimal_timestamp_is_converted_without_float_subtraction(self):
        self.assertEqual(decimal_timestamp_ticks('1030000000.011909'),1030000000011909)
        with self.assertRaisesRegex(ValueError,'more decimal places'):
            decimal_timestamp_ticks('1.0000001')
    def test_raw_and_prepared_rows_align_with_exact_tick_values(self):
        lines=['(1030000000.011908) can0 100#0102','(1030000000.011909) can0 100#0304','(1030000000.011910) can0 FFF#0000000000000000']
        self.path.write_text('\n'.join(lines)+'\n'); frames=self.prepared(lines)[1:]
        ticks=read_road_timestamp_ticks({'format':'candump'},self.path,frames,source_start_row=1)
        np.testing.assert_array_equal(ticks,[1030000000011909,1030000000011910])
    def test_alignment_mismatch_fails(self):
        lines=['(1030000000.011908) can0 100#0102']
        self.path.write_text('\n'.join(lines)+'\n'); frames=self.prepared(lines);frames[0]['can_id']=0x101
        with self.assertRaisesRegex(ValueError,'does not align'):
            read_road_timestamp_ticks({'format':'candump'},self.path,frames)
    def test_timestamp_must_match_the_project_parser(self):
        lines=['(1030000000.011908) can0 100#0102']
        self.path.write_text('\n'.join(lines)+'\n');frames=self.prepared(lines);frames[0]['timestamp']+=0.1
        with self.assertRaisesRegex(ValueError,'timestamp does not align'):
            read_road_timestamp_ticks({'format':'candump'},self.path,frames)

if __name__=='__main__': unittest.main()
