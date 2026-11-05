"""014 single-cal-capture integration, without I/O/allocation/owner/cut authority.
Caller authenticates raw/model/binding/reference/sinks and closes fullsourceSHA.
Partial sink bytes remain on exception: caller MUST NOT commit or derivecuts.
After BOTH complete summaries, caller uses accepted derive_calibration_cutpoints.
"""
import hashlib
from single_field_capture_014_v2 import CaptureStream,RAW


def need(ok,message):
    if not ok:raise ValueError(message)


def _sink_hashes(np,scores,status,check):
    hs=hashlib.sha256();hu=hashlib.sha256()
    for start in range(0,len(scores),4096):
        check();hs.update(scores[start:start+4096].tobytes(order='C'));hu.update(status[start:start+4096].tobytes())
    return hs.hexdigest(),hu.hexdigest()


def process_capture(np,adapter,raw,binding,score_sink,status_sink,*,reference_flags=None,check=lambda:None):
    """Score exactraw4096slices, window exact512slices, valid-onlycallerownedF32sinks.
    binding: capture/raw_rows/geometric_windows/valid_windows/timestamp_f64_sha256/
    valid_u1_sha256. Suppliedbinding equality is NOT authentication of its origin.
    Returns summary only after all source/time/validity/sink extents+hashes close.
    """
    check();need(type(binding) is dict and all(k in binding for k in
        ('capture','raw_rows','geometric_windows','valid_windows','timestamp_f64_sha256','valid_u1_sha256')),'Explicitbindingfields')
    n=binding['raw_rows'];valid_n=binding['valid_windows'];geometric=binding['geometric_windows']
    need(type(n) is int and 0<n<2**31 and type(valid_n) is int and type(geometric) is int
         and geometric==max(0,(n-64)//32+1) and 0<=valid_n<=geometric,'Boundcompletecapturecounts')
    for key in ('timestamp_f64_sha256','valid_u1_sha256'):
        value=binding[key];need(type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value),'ExactlowercaseSHA256binding')
    need(isinstance(raw,np.ndarray) and raw.ndim==1 and raw.shape==(n,) and raw.dtype==np.dtype(RAW,align=False)
         and raw.dtype.itemsize==30 and not raw.flags.writeable,'Entirecaller-authenticatedreadonlycanonicalrawarray')
    need(isinstance(score_sink,np.ndarray) and score_sink.dtype==np.float32 and score_sink.shape==(valid_n,3)
         and score_sink.flags.writeable and score_sink.flags.c_contiguous,'ExactcallerpreallocatedwritablevalidF32scores')
    need(isinstance(status_sink,np.ndarray) and status_sink.dtype==np.uint8 and status_sink.shape==(valid_n,)
         and status_sink.flags.writeable and status_sink.flags.c_contiguous,'ExactcallerpreallocatedwritablevalidUstatus')
    need(not np.may_share_memory(raw,score_sink) and not np.may_share_memory(raw,status_sink)
         and not np.may_share_memory(score_sink,status_sink),'Rawandtwosinks distinctnonoverlappingstorage')
    need(getattr(adapter,'np',None) is np and callable(getattr(adapter,'forward',None)),'Oneinjectedbackendruntime; identitycaller-authenticated')
    # NumPyF32 must be the little-endian wireprecision frozen by the014 method.
    need(np.dtype(np.float32)==np.dtype('<f4'),'QualifiedlittleendianF32wire')
    capture=CaptureStream(np,binding['capture'],n,calibration=True,cuts=None,reference_flags=reference_flags)
    timestamps=hashlib.sha256();validity=hashlib.sha256();scores_hash=hashlib.sha256();status_hash=hashlib.sha256()
    raw_U=np.zeros(8,np.int64);all_window_U=np.zeros(8,np.int64);valid_window_U=np.zeros(8,np.int64);dlc=np.zeros(9,np.int64)
    written=0;backend_batches=0;source_slices=0
    for start in range(0,n,4096):
        check();stop=min(n,start+4096);block=raw[start:stop]
        need(not block.flags.writeable and not np.any(block['label']>0),'EVERYcalrawlabel0 includingnonwindowtail')
        need(np.all(block['can_id']<=0x1fffffff) and np.all(block['dlc']<=8),'WholecalrawCAN/DLCgrammar')
        timestamps.update(np.ascontiguousarray(block['timestamp']).tobytes(order='C'))
        dlc+=np.bincount(block['dlc'],minlength=9)
        outcome=adapter.forward(block,check)
        scores=outcome['frame_scores_f32'];u=outcome['frame_u'];causes=outcome['frame_u_causes']
        # Discard all other backend logp/logq/PMFworkingarrays immediately; this
        # integration retains only3F32+bool+u1 per4096frames, not fullprobabilities.
        del outcome
        count=stop-start
        need(isinstance(scores,np.ndarray) and scores.dtype==np.float32 and scores.shape==(count,3)
             and np.isfinite(scores).all() and isinstance(u,np.ndarray) and u.dtype==np.bool_ and u.shape==(count,)
             and isinstance(causes,np.ndarray) and causes.dtype==np.uint8 and causes.shape==(count,)
             and np.all(causes<=7) and np.array_equal(u,causes!=0),'Exactsource-alignedfinitebackendpacket')
        raw_U+=np.bincount(causes,minlength=8);backend_batches+=1
        for local in range(0,count,512):
            check();end=min(count,local+512)
            windows=capture.push(start+local,block[local:end],scores[local:end],u[local:end],causes[local:end],check)
            need(windows['resolved_alert'] is None and windows['nominal_cross'] is None
                 and windows['resolved_alert_scope']=='NOT_APPLICABLE_CALIBRATION_NO_CUT','No R/cutdecisionsinactualcalintegration')
            bits=windows['status_u1'];need(np.all(bits<=7),'CalibrationstatusONLYlow3Ucauses')
            flags=windows['valid'];validity.update(flags.astype(np.uint8).tobytes())
            all_window_U+=np.bincount(bits,minlength=8);valid_window_U+=np.bincount(bits[flags],minlength=8)
            take=int(flags.sum());need(written+take<=valid_n,'No validsinkextentoverrun')
            selected_scores=windows['scores'][flags];selected_status=bits[flags]
            score_sink[written:written+take]=selected_scores;status_sink[written:written+take]=selected_status
            scores_hash.update(selected_scores.tobytes(order='C'));status_hash.update(selected_status.tobytes())
            written+=take;source_slices+=1;check()
        del block,scores,u,causes
    summary=capture.finish(check)
    need(summary['raw_rows']==n and summary['geometric_windows']==geometric and summary['valid_windows']==valid_n
         and summary['labeled_positive_frames']==summary['all_geometric_positive_windows']==0
         and written==valid_n and int(raw_U.sum())==int(dlc.sum())==n
         and int(all_window_U.sum())==geometric and int(valid_window_U.sum())==valid_n,'Completecalrows/labels/geometry/Ucountclosure')
    time_digest=timestamps.hexdigest();valid_digest=validity.hexdigest()
    need(time_digest==binding['timestamp_f64_sha256'] and valid_digest==binding['valid_u1_sha256'],
         'FULLsourceF64timestampbytes andALLgeoposvalidityU1hashesexactbinding')
    expected_score=scores_hash.hexdigest();expected_status=status_hash.hexdigest()
    actual_score,actual_status=_sink_hashes(np,score_sink,status_sink,check)
    need((actual_score,actual_status)==(expected_score,expected_status),'ReadbackALLvalidsinkscore/statusbytehashes')
    check();return dict(capture=binding['capture'],complete=True,raw_rows=n,geometric_windows=geometric,valid_windows=valid_n,
        invalid_gap_windows=geometric-valid_n,raw_label_positive_frames=0,timestamp_f64_sha256=time_digest,valid_u1_sha256=valid_digest,
        valid_scores_f32_sha256=actual_score,valid_status_u1_sha256=actual_status,backend_batches_4096=backend_batches,
        capture_slices_512=source_slices,source_DLC_counts=dlc.tolist(),frame_U_joint_patterns=raw_U.tolist(),
        all_geometric_U_joint_patterns=all_window_U.tolist(),valid_U_joint_patterns=valid_window_U.tolist(),
        unresolved_fallback_valid_windows_included=True,raw_sha_or_model_provenance_authenticated=False,
        binding_authentication='CALLER_ONLY',cut_permission=False,calibration_acceptance=False,execution_permission=False,
        scope='Onecompletecalcapture numeric/window/hashassemblyonly. CallerretainsallpartialartifactsandMUSTNOTcommitonderivationfailure. No rawhistory/scoringpopulation/labelstreamsubstitution.')
