"""Invented source-role, target masking and missing-parent composition checks."""
from dataclasses import replace
from coordinate_training_inputs_010 import selected_query_rows
from wire_coordinate_context_010 import CaptureContext, WireFrame


def run():
    vocabulary = (256, 512); snapshots=[]
    for capture in ('fit-a', 'fit-b'):
        context = CaptureContext(vocabulary, capture)
        frames = [
            WireFrame(capture, 0, 0., 256, 1, (0,)*8),
            WireFrame(capture, 1, .1, 512, 2, (3,4,0,0,0,0,0,0)),
            WireFrame(capture, 2, .2, 256, 2, (1,2,0,0,0,0,0,0)),
            WireFrame(capture, 3, 1.3, 256, 1, (5,0,0,0,0,0,0,0)),
        ]
        for frame in frames:
            snapshot=context.observe(frame)
            if frame.query==256: snapshots.append(snapshot)
    checked=0
    for partition in ('BYTE','WORD_LE','WORD_BE'):
        result=selected_query_rows(snapshots,('fit-a','fit-b'),256,partition)
        assert len(result.identities)==6 and len(set(result.identities))==6
        assert result==selected_query_rows(iter(snapshots),('fit-a','fit-b'),256,partition)
        assert all(f.query in vocabulary for f in result.candidates)
        for target in result.targets:
            view=result.for_target(target)
            assert len(view['identities'])+view['target_absent_rows']==6
            assert all(not (f.query==target.query and f.mask & target.mask) for f in view['candidates'])
            assert all(len(row)==len(view['candidates']) for row in view['parent_codes'])
            for identity,row in zip(view['identities'],view['parent_codes']):
                if identity[1] in (0,3):
                    assert all(value is None for f,value in zip(view['candidates'],row) if f.query==512)
            checked+=1
        assert any(0 in row for row in result.values), 'Real zero code retained'
    def rejects(fn):
        try: fn()
        except ValueError: return
        raise AssertionError('Expected input rejection')
    rejects(lambda:selected_query_rows(snapshots,('fit-a','other'),256,'BYTE'))
    rejects(lambda:selected_query_rows([snapshots[0],snapshots[0]],('fit-a','fit-b'),256,'BYTE'))
    rejects(lambda:selected_query_rows(snapshots[::-1],('fit-a','fit-b'),256,'BYTE'))
    rejects(lambda:selected_query_rows(snapshots,('fit-a','fit-b'),512,'BYTE'))
    rejects(lambda:selected_query_rows([],('fit-a','fit-b'),256,'BYTE'))
    many=[replace(snapshots[0],current=replace(snapshots[0].current,source_row=i)) for i in range(257)]
    rejects(lambda:selected_query_rows(many,('fit-a','fit-b'),256,'BYTE'))
    return dict(passed=True,invented_only=True,partitions=3,query_rows=6,
                target_views=checked,rejection_cases=6,
                scope='Supplied selected codec snapshots only; not raw/cache authentication or actual training')
