import json
import unittest
from window_trace_003 import WindowTrace, frame_peak, ABSENT, MAX_POSITION


class TraceTests(unittest.TestCase):
    def test_frame_ties_field_before_bit_and_absent_zero(self):
        self.assertEqual(frame_peak([None,(0.,9,0),(0.,2,63)]),(0.,2,63))
        self.assertEqual(frame_peak([(2.,4,8),(2.,4,2),(1.,1,0)]),(2.,4,2))
        self.assertIsNone(frame_peak([None]))

    def test_earliest_available_zero_and_all_absent(self):
        t=WindowTrace(6);result=None
        for row in range(64):
            result=t.observe(row,[None if row<10 else (0.,5,3)]+[None]*5)
        self.assertEqual(result['paths'][0]['identity'],(10,5,3))
        self.assertEqual(result['paths'][1],dict(score=0.,identity=ABSENT,available=False))

    def test_highest_score_then_earliest_row(self):
        t=WindowTrace(6)
        for row in range(64):
            out=t.observe(row,[(3.,8,63) if row==12 else (3.,1,0) if row==13 else (1.,1,-1)]*6)
        self.assertEqual(out['paths'][0]['identity'],(12,8,63))

    def test_json_resume_every_boundary_matches_independent_oracle(self):
        rows=[]
        for row in range(211):
            rows.append([None if (row+p)%7==0 else (float((row*3+p)%5), 1+(row+p)%11, -1 if p%2 else row%64) for p in range(18)])
        expected=[]
        for start in range(0,len(rows)-63,32):
            paths=[]
            for p in range(18):
                candidates=[(-rows[row][p][0],row,rows[row][p][1],rows[row][p][2]) for row in range(start,start+64) if rows[row][p] is not None]
                best=min(candidates)
                paths.append(dict(score=-best[0],identity=best[1:],available=True))
            expected.append(dict(start=start,end=start+63,paths=paths))
        t=WindowTrace(18);actual=[]
        for row,values in enumerate(rows):
            result=t.observe(row,values)
            if result is not None:actual.append(result)
            if row in (0,31,62,63,64,94,95,127,160,209):
                t=WindowTrace.restore(json.loads(json.dumps(t.export())))
                self.assertLessEqual(len(t.tail),63)
        self.assertEqual(actual,expected)

    def test_reject_invalid_scores_codes_and_noncontiguous_rows(self):
        for v in [(0.1,1,0),(float('nan'),1,0),(float('inf'),1,0),(-1.,1,0),(0.,0,0),(0.,65535,0),(0.,True,0),(0.,1,64),(0.,1,-2)]:
            with self.assertRaises(ValueError):frame_peak([v])
        t=WindowTrace(6)
        with self.assertRaises(ValueError):t.observe(1,[None]*6)
        t.observe(0,[None]*6)
        state=t.export();state['tail'][0]=(3,[None]*6)
        with self.assertRaises(ValueError):WindowTrace.restore(state)

    def test_int64_position_bounds_and_reserved_field_in_saved_state(self):
        def state(row):
            return dict(schema='can003-window-trace-state-v1',paths=6,next_row=row,
                        tail=[(i,[None]*6) for i in range(row-63,row)])
        for row in (MAX_POSITION+1,1<<100):
            with self.assertRaises(ValueError):WindowTrace.restore(state(row))
        t=WindowTrace.restore(state(MAX_POSITION))
        with self.assertRaises(ValueError):t.observe(MAX_POSITION,[None]*6)
        t=WindowTrace.restore(state(MAX_POSITION-1))
        t.observe(MAX_POSITION-1,[None]*6)
        self.assertEqual(t.export()['next_row'],MAX_POSITION)
        WindowTrace.restore(t.export())
        bad=state(63);bad['tail'][2]=(2,[(0.,0,0)]+[None]*5)
        with self.assertRaises(ValueError):WindowTrace.restore(bad)


if __name__=='__main__':unittest.main()
