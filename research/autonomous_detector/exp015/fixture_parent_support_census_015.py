"""Invented fixed-tree counts/U algebra; injectedNumPy, no fitting or real input."""
from pathlib import Path
from types import SimpleNamespace
import json,tempfile
from parent_support_census_015 import RAW,validate_bank,selected_entries,count_training,frame_causes,lookup_capture,floors

def run(np):
    with tempfile.TemporaryDirectory(prefix='invented-parent015-') as directory:
        root=Path(directory);vocab=np.arange(1,107,dtype=np.uint32);parents=np.array([-1,7,0,0,0,0,0,0],np.int16);states=[]
        for c in range(107):
            marginal=np.zeros((8,256),np.int64)
            if c in (0,1):marginal[0,0]=7
            states.append(dict(parent=parents.copy(),marginal=marginal,totals=np.zeros((8,256),np.int64),edge=[(np.empty(0,np.uint16),np.empty(0,np.uint32)) for _ in range(8)]))
        dlc=np.zeros((107,9),np.int64);dlc[1,1]=7;dlc[1,8]=448;dlc[0]=dlc[1];ids=np.zeros(107,np.int64);ids[1]=455
        bank=SimpleNamespace(mode='byte',alpha=.5,vocab=vocab,states=states,dlc=dlc,id_counts=ids);p,S,m=validate_bank(np,bank)
        train=[];identities=[];originals=[]
        for c in range(7):
            raw=np.zeros(65,dtype=RAW);raw['timestamp']=np.arange(65)/100;raw['can_id']=1;raw['dlc']=8;raw['dlc'][0]=1;raw['payload'][:,0]=np.arange(65)%3;raw['payload'][:,7]=np.arange(65)%5
            path=root/(str(c)+'.npy');np.save(path,raw,allow_pickle=False);train.append(dict(capture='fit'+str(c),path=str(path),rows=65));identities.append(dict(capture='fit'+str(c),can_id=1,rows=[0]));originals.append(raw)
        identity=root/'FIT_ROWS.json';identity.write_text(json.dumps(identities));entries=selected_entries(np,identity,train,vocab,expected_selected=7)
        B,L,reports=count_training(np,train,entries,vocab,p,S,m,bank,expected_rows=455,expected_selected=7)
        referenceB=np.zeros_like(B);referenceL=np.zeros_like(L)
        for c,raw in enumerate(originals):
            for row in raw:
                for category in (0,1):
                    for j,parent in enumerate(parents):
                        if j>=int(row['dlc']):continue
                        referenceL[c,category,j]+=1
                        if parent>=0 and parent<int(row['dlc']):referenceB[c,category,j,int(row['payload'][parent])]+=1
        assert np.array_equal(B,referenceB) and np.array_equal(L,referenceL) and sum(x['selected_rows'] for x in reports)==7
        fullB=B.sum(axis=0,dtype=np.uint64);fullL=L.sum(axis=0,dtype=np.uint64);mt=m.sum(axis=2,dtype=np.uint64)
        raw=np.zeros(129,dtype=RAW);raw['timestamp']=np.arange(129)/100;raw['can_id']=1;raw['dlc']=8;raw['payload'][:,0]=1;raw['payload'][:,7]=1;raw['dlc'][0]=0;raw['dlc'][32]=2;raw['can_id'][64]=2;raw['can_id'][96]=999
        path=root/'lookup.npy';np.save(path,raw,allow_pickle=False);causes=frame_causes(np,raw,vocab,p,S,mt,fullB,fullL)
        assert causes[1].tolist()==[6,2,0] and causes[32].tolist()==[2,2,0] and causes[96,2]&1
        expected=[]
        for start in (0,32,64):expected.append(tuple(int(np.bitwise_or.reduce(causes[start:start+64,a])) for a in range(3)))
        meta=dict(capture='lookup',path=str(path),rows=129,valid_windows=3,cohort='clean_test');result=lookup_capture(np,meta,vocab,p,S,mt,fullB,fullL,bytes(x[0] for x in expected),bytes([0x11,0x01]))
        assert result['residual_valid_U_windows']==dict(old=3,parent_only=3,complete_support=2)
        assert result['joint_old_parent_complete_reason_count']==[list(k)+[expected.count(k)] for k in sorted(set(expected))]
        rare=raw[:1].copy();rare['dlc']=1;rare['payload'][:,0]=255;rare['can_id']=1
        assert frame_causes(np,rare,vocab,p,S,mt,fullB,fullL).tolist()==[[0,0,0]]  # rarechild is notzeroactiveTOTAL
        bad=bytearray(x[0] for x in expected);bad[0]^=4
        try:lookup_capture(np,meta,vocab,p,S,mt,fullB,fullL,bytes(bad),bytes([0x11,0x01]))
        except ValueError:pass
        else:raise AssertionError('OldU mismatch accepted')
        # Original fallback concatenates vocabulary first, then captures, not FIT_ROWS entry order.
        large_train=[dict(capture='g'+str(c),rows=3000) for c in range(7)];objects=[dict(capture=x['capture'],can_id=q,rows=list(range(1500))) for x in large_train for q in (1,2)];gp=root/'global.json';gp.write_text(json.dumps(objects))
        ge=selected_entries(np,gp,large_train,vocab,expected_selected=21000);ordered=[(c,q,k) for q in (1,2) for c in range(7) for k in range(1500)];chosen=np.linspace(0,20999,16384,dtype=int);expected_set={ordered[int(k)] for k in chosen};actual_set={(c,q,int(k)) for (c,q),e in ge.items() for k in e['global_rows']}
        assert expected_set==actual_set and len(actual_set)==16384
        # Samefield recovery is insufficient when anotherfield/unknown remains in a window.
        assert result['residual_valid_U_windows']['complete_support']>0 and result['residual_valid_U_windows']['parent_only']>result['residual_valid_U_windows']['complete_support']
        summaries=[dict(result,capture=str(i)) for i in range(3)];assert floors(summaries)['bounds']['complete_support']['residual_clean_U_windows']==6
        gap=raw.copy();gap['timestamp'][60:]+=2;gap_path=root/'gap.npy';np.save(gap_path,gap,allow_pickle=False)
        # Only start64 window is gap-valid; ALL source slots still retained.
        gr=lookup_capture(np,dict(meta,path=str(gap_path),valid_windows=1),vocab,p,S,mt,fullB,fullL,bytes([expected[2][0]]),bytes([0,1]))
        assert gr['geometric_windows']==3 and gr['valid_windows']==1
        return dict(passed=True,train_rows=455,train_captures=7,selected_known=7,all_model_states=107,global_order_test_rows=21000,global_selected16384=True,lookup_rows=129,old_U_reproduction=True,full_counter_scalar_exact=True,unknown_retained=True,raw_or_model_actual_read=False,model_fitted=False)
