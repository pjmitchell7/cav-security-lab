"""Synthetic real-provider/full-controller transport, never actual CAN data."""
import math,os,tempfile
from pathlib import Path
from predictive_transport_journal_011 import QueryJournal,sha,wire
from coordinate_first_fold_provider_010_v2 import FirstFoldProvider, CaptureBinding, RawCapture
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import CaptureContext, WireFrame
from predictive_transport_population_011_v2 import evaluate_population, FIT
from predictive_transport_checkpoint_011 import dumps,loads,digest


def run(np, log_ndtr):
    from predictive_transport_accounting_011 import validate_continuation
    begin=dict(invocation=0,release_sha256='b'*64,identity=dict(pid=123),base_cpu=0.,base_wall=0.,slice_cpu=3600.,slice_wall=7200.)
    end=dict(invocation=0,release_sha256='b'*64,completed=False,cumulative_cpu_seconds=123.,cumulative_wall_seconds=456.)
    args=dict(invocation=1,base_cpu=123.,base_wall=456.,native_pid=123,native_release='b'*64)
    assert validate_continuation(begin,end,**args)['method']=='PRESERVED_TERMINAL_ACTUALS'
    for invalid in ((None,args),(end,dict(args,base_cpu=122.)),(dict(end,completed=True),args)):
        try:validate_continuation(begin,invalid[0],**invalid[1])
        except ValueError:pass
        else:raise AssertionError('Missing END/undercharge/completed invocation must not reset cumulative budget')
    assert validate_continuation(begin,None,**dict(args,base_cpu=3600.,base_wall=7200.))['method']=='FULL_ADMITTED_SLICE_MISSING_END'

    raws, snapshots, bindings = {}, {}, []
    vocabulary = (256,)
    states = {(256, bit, state): [0]*7 for bit in range(64) for state in (0, 1)}
    for ordinal, capture in enumerate(FIT, 3):
        raw = np.zeros(96, dtype=np.dtype(RAW_DTYPE))
        context = CaptureContext(vocabulary, capture)
        saved = []
        shift = (16, 8, 0, 4)[ordinal-3]
        for row in range(96):
            value = row % 32 + shift
            query = 999 if row == 95 else 256
            payload = (2*value+3, value, value+11, 11, 13, 17, 19, 23)
            raw[row]['timestamp'] = row / 100
            raw[row]['can_id'] = query
            raw[row]['dlc'] = 8
            raw[row]['payload'] = payload
            raw[row]['label'] = 255
            raw[row]['dt_bus'] = np.nan
            raw[row]['dt_id'] = np.inf
            snapshot = context.observe(WireFrame(capture, row, row/100, query, 8, payload))
            if query == 256:
                saved.append(snapshot)
                for bit in range(64):
                    states[(256, bit, (payload[bit//8] >> (bit%8)) & 1)][ordinal] += 1
        raw.flags.writeable = False
        raws[capture], snapshots[capture] = raw, tuple(saved)
        bindings.append(CaptureBinding(capture, ordinal, 96, str(ordinal)*64,
                                       'b'*64, 'c'*64, 95, ((256, 95),)))
    live = set()
    def raw_loader(binding):
        assert binding.capture not in live
        live.add(binding.capture)
        def close():
            live.remove(binding.capture)
        return RawCapture(binding.capture, binding.raw_sha256, raws[binding.capture], close)
    def selected_loader(binding, query):
        assert query == 256
        return iter(snapshots[binding.capture])
    provider = FirstFoldProvider(np, vocabulary, tuple(bindings), selected_loader, raw_loader,
                                state_counts={key: tuple(value) for key, value in states.items()},
                                state_census_sha256='d'*64)
    checkpoints = [];restored={};payloads={};temporary=tempfile.TemporaryDirectory();directory=Path(temporary.name);usage=[0.]
    def writer(name,data):
        with (directory/name).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    def measured():usage[0]+=1.;return usage[0],usage[0]*2.
    journal=QueryJournal(directory,provider,'a'*64,'b'*64,0,write_bytes=writer,check=lambda:None,usage=measured)
    def checkpoint(partition, query, records):
        assert query == 256 and tuple(record['capture'] for record in records) == FIT
        assert all(record['capture'] not in record['fitroles'] for record in records)
        checkpoints.append((partition, query));journal.checkpoint(partition,query,records)
        payload,receipt=dumps(provider,partition,query,records,binding_sha256='a'*64)
        decoded=loads(provider,payload,expected_sha256=receipt['sha256'],partition=partition,query=query,binding_sha256='a'*64)
        assert dumps(provider,partition,query,decoded,binding_sha256='a'*64)[0]==payload
        for old,new in zip(records,decoded):
            assert old['capture']==new['capture'] and old['fitroles']==new['fitroles']
            for a,b in zip(old['records'],new['records']):
                assert a['model']==b['model'] and a['losses']==b['losses']
                assert b['parent_selection']['reports_sha256']==digest(a['parent_selection']['reports'])
                assert b['population_provenance_sha256']==digest(a['population_provenance'])
        restored[(partition,query)]=decoded;payloads[(partition,query)]=(payload,receipt)
        try:loads(provider,payload,expected_sha256='0'*64,partition=partition,query=query,binding_sha256='a'*64)
        except ValueError:pass
        else:raise AssertionError('Wrong payload digest must reject')
    try:
        result = evaluate_population(np, provider, log_ndtr=log_ndtr, checkpoint=checkpoint)
        commits=tuple((f'c{i:03d}i00.json',sha(directory/f'c{i:03d}i00.json')) for i in range(3))
        continuation=QueryJournal(directory,provider,'a'*64,'c'*64,1,write_bytes=writer,check=lambda:None,usage=measured,restored_commits=commits,allowed_releases=('b'*64,'c'*64))
        assert continuation.previous==journal.previous and len(continuation.restored)==3
        assert continuation.remaining_bound(root_bytes=0,orphan_bytes=0)==192*1024+128*1024
        writer('orphan.partial',b'partial')
        assert continuation.remaining_bound(root_bytes=0,orphan_bytes=7)==192*1024+128*1024-7
        try:QueryJournal(directory,provider,'a'*64,'c'*64,1,write_bytes=writer,check=lambda:None,usage=measured,restored_commits=tuple(reversed(commits)),allowed_releases=('b'*64,'c'*64))
        except ValueError:pass
        else:raise AssertionError('Nonprefix/broken commit order must reject')
        try:QueryJournal(directory,provider,'a'*64,'c'*64,1,write_bytes=writer,check=lambda:None,usage=measured,restored_commits=((commits[0][0],'0'*64),),allowed_releases=('b'*64,'c'*64))
        except ValueError:pass
        else:raise AssertionError('Wrong complete commit hash must reject')
        import predictive_transport_population_011_v2 as population
        original=population.fit_bundle
        def forbidden(*args,**kwargs):raise AssertionError('Completed query must not refit')
        try:
            population.fit_bundle=forbidden
            replay=evaluate_population(np,provider,log_ndtr=log_ndtr,restored=continuation.restored)
            assert replay==result
        finally:population.fit_bundle=original
        wrong=dict(restored);key=next(iter(wrong));rows=list(wrong[key]);rows[0]=dict(rows[0],fitroles=FIT);wrong[key]=tuple(rows)
        try:evaluate_population(np,provider,log_ndtr=log_ndtr,restored=wrong)
        except ValueError:pass
        else:raise AssertionError('Heldout leakage in restore roles must reject')
    finally:
        provider.close();temporary.cleanup()
    assert not live and len(checkpoints) == 3 and len(result['classes']) == 3
    assert result['detector_target_verified'] is False
    assert result['operational_evidence_certified'] is False
    reports = 0
    range_available = 0
    for record in result['classes']:
        assert len(record['captures']) == 4
        for report in record['captures']:
            reports += 1
            assert report['raw_rows'] == 96 and report['raw_active_bits'] == 6144
            assert report['unknown_rows'] == 1 and report['unknown_active_bits'] == 64
            groups = report['groups']
            assert groups['full']['active_bits'] == 6144
            assert groups['count_floor_failure']['active_bits'] == 64
            assert all(value == 64*math.log(2.) for value in
                       groups['count_floor_failure']['total_nll'].values())
            assert all(math.isfinite(value) for value in groups['full']['total_nll'].values())
            range_available += groups['range_only_failure']['prediction_available_known_head_opportunities']
    assert range_available > 0
    return dict(passed=True, invented_only=True, real_provider_and_fitting=True,
                complete_capture_reports=reports, classes=3, rows_per_capture=96,
                unknown_frames_per_capture=1, unknown_bits_per_capture=64,
                range_rejected_prediction_opportunities=range_available,
                complete_query_checkpoints=3, all_raw_handles_closed=True,
                exact_codec_model_losses_roundtrip=True,rank_reports_digest_preserved=True,
                exclusive_query_payload_commit_chain=True,complete_prefix_restore=True,
                broken_chain_hash_rejected=True,global_orphan_allowance=True,
                explicit_restore_avoids_refitting=True,wrong_role_and_hash_rejected=True,
                no_detector_or_operational_verification_claim=True)
