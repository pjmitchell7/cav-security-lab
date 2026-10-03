"""Saved-score family, clean-negative, and OOV audit for completed CAN LOSO runs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
import numpy as np

VARIANTS=("dense","sequence","id","timing","combined")
SEEDS=(42,43,44)
TARGETS={"2016":"2016 Chevrolet Silverado","2017":"2017 Subaru Forester","2011":"2011 Chevrolet Traverse"}
SCORE_KEYS={"score","label","capture","family","start_s","end_s","flagged"}
BINS=((0.0,0.0,"zero OOV"),(0.0,0.25,"(0, 0.25]"),(0.25,0.50,"(0.25, 0.50]"),(0.50,0.75,"(0.50, 0.75]"),(0.75,1.0,"(0.75, 1.00]"))


def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()
def save_csv(path, rows):
    if not rows: raise ValueError("empty table: "+str(path))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
def metric(y,p):
    y=np.asarray(y,dtype=bool); p=np.asarray(p,dtype=bool)
    tp=int(np.count_nonzero(y&p)); fp=int(np.count_nonzero(~y&p)); tn=int(np.count_nonzero(~y&~p)); fn=int(np.count_nonzero(y&~p))
    return {"windows":len(y),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,
            "fpr":fp/(fp+tn) if fp+tn else None}
def average_precision(pos,neg):
    pos=np.asarray(pos,dtype=np.float64); neg=np.asarray(neg,dtype=np.float64)
    if not len(pos) or not len(neg): return None
    y=np.r_[np.ones(len(pos),dtype=np.int8),np.zeros(len(neg),dtype=np.int8)]
    s=np.r_[pos,neg]; order=np.argsort(-s,kind="mergesort"); y=y[order]; s=s[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    tp=np.cumsum(y,dtype=np.int64)[ends]; rank=ends+1
    rec=tp/len(pos); prec=tp/rank
    return float(np.sum(prec*np.diff(np.r_[0.0,rec])))
def roc_auc(pos,neg):
    pos=np.asarray(pos,dtype=np.float64); neg=np.asarray(neg,dtype=np.float64)
    if not len(pos) or not len(neg): return None
    values,inv=np.unique(np.r_[pos,neg],return_inverse=True)
    cp=np.bincount(inv[:len(pos)],minlength=len(values)); cn=np.bincount(inv[len(pos):],minlength=len(values))
    below=0; rank_sum=0.0
    for p,n in zip(cp,cn):
        group=int(p+n); rank_sum+=int(p)*(below+(group+1)/2); below+=group
    return float((rank_sum-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))
def oov_mask(frac,lo,hi,name):
    if name=="zero OOV": return frac==0
    return (frac>lo)&(frac<=hi)
def make_expected(meta,data,vocab):
    w=int(meta["window"]); hop=int(meta["hop"]); parts=[]; ev={}; exposure={}
    for seg in meta["segments"]:
        if seg["split"]!="test": continue
        frames=np.load(data/seg["file"],mmap_mode="r",allow_pickle=False)
        count=max(0,(len(frames)-w)//hop+1); starts=np.arange(count,dtype=np.int64)*hop
        labels=frames["label"].astype(bool)
        prefix=np.empty(len(frames)+1,dtype=np.int64); prefix[0]=0; np.cumsum(labels,dtype=np.int64,out=prefix[1:])
        ids=frames["can_id"].astype(np.uint32); where=np.searchsorted(vocab,ids); clip=np.minimum(where,len(vocab)-1)
        known=(where<len(vocab))&(vocab[clip]==ids); unknown=(~known).astype(np.int64)
        op=np.empty(len(frames)+1,dtype=np.int64); op[0]=0; np.cumsum(unknown,dtype=np.int64,out=op[1:])
        n_unknown=op[starts+w]-op[starts]
        p_frac=(prefix[starts+w]-prefix[starts])/float(w)
        if seg["role"]=="attack":
            t=frames["timestamp"][labels].astype(np.float64)
            ev[seg["capture"]]=np.split(t,np.flatnonzero(np.diff(t)>1.0)+1) if len(t) else []
        ts=frames["timestamp"]
        exposure[seg["capture"]]=float(ts[-1]-ts[0]) if len(ts)>1 else 0.0
        parts.append({"capture":np.full(count,seg["capture"],dtype="U96"),
                      "family":np.full(count,seg["family"],dtype="U96"),
                      "label":prefix[starts+w]>prefix[starts],
                      "start_s":ts[starts].astype(np.float64),
                      "end_s":ts[starts+w-1].astype(np.float64),
                      "oov_fraction":n_unknown/float(w),"attack_frame_fraction":p_frac})
    if not parts: raise ValueError("no prepared target test segments")
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]},ev,exposure

def verify_scores(z,expected,path):
    if set(z.files)!=SCORE_KEYS: raise ValueError("unexpected score schema: "+str(path))
    x={k:z[k] for k in z.files}; n=len(expected["label"])
    if any(x[k].ndim!=1 or len(x[k])!=n for k in x): raise ValueError("score arrays do not match test-window count: "+str(path))
    if not np.array_equal(x["capture"].astype(str),expected["capture"]): raise ValueError("capture row alignment failed: "+str(path))
    if not np.array_equal(x["family"].astype(str),expected["family"]): raise ValueError("family row alignment failed: "+str(path))
    if not np.array_equal(x["label"].astype(bool),expected["label"]): raise ValueError("label row alignment failed: "+str(path))
    for k in ("start_s","end_s"):
        if not np.allclose(x[k],expected[k],rtol=0,atol=1e-7): raise ValueError(k+" row alignment failed: "+str(path))
    if not np.all(np.isfinite(x["score"])): raise ValueError("nonfinite scores: "+str(path))
    return x

def merge_intervals(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]: result[-1]=(result[-1][0],max(result[-1][1],b))
        else: result.append((a,b))
    return result

def episode_metrics(scores,pred,events,capture):
    ids=scores["capture"].astype(str); ix=np.flatnonzero((ids==capture)&pred)
    order=np.argsort(scores["start_s"][ix],kind="stable"); ix=ix[order]
    a=scores["start_s"][ix].astype(float); b=scores["end_s"][ix].astype(float)
    n=hit=0; delays=[]
    for group in events.get(capture,[]):
        if not len(group): continue
        n+=1; first=float(group[0]); good=np.searchsorted(group,a,side="left"); ok=good<len(group)
        ok &= group[np.minimum(good,len(group)-1)]<=b
        if np.any(ok): hit+=1; delays.append(max(0.0,float(b[ok].min()-first)))
    return n,hit,delays

def alert_episodes(scores,pred,capture,exposure):
    ids=scores["capture"].astype(str); ix=np.flatnonzero((ids==capture)&pred)
    intervals=merge_intervals(zip(scores["start_s"][ix].astype(float),scores["end_s"][ix].astype(float)))
    duration=float(exposure.get(capture,0.0))
    return len(intervals),len(intervals)/(duration/3600) if duration>0 else None

def run(root,out,prior_path):
    root=Path(root).resolve(); out=Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())): raise ValueError("output must be new or empty: "+str(out))
    prior=read(prior_path)
    if prior.get("state")!="verified_completed" or prior.get("run_count")!=45 or prior.get("summary_count")!=15: raise ValueError("prior LOSO verification is incomplete")
    orch=read(root/"orchestrator.json")
    if orch.get("state") not in {"completed","completed_after_recovery"} or len(orch.get("folds",[]))!=3: raise ValueError("orchestrator is incomplete")
    outputs=[]; family_rows=[]; oov_rows=[]; run_rows=[]; folds=[]
    for fold in orch["folds"]:
        target=fold["target_vehicle"]; year=target[:4]
        if TARGETS.get(year)!=target: raise ValueError("unexpected target vehicle")
        base=root/year; data=base/"prepared"; study=Path(fold.get("study_dir") or base/"study")
        manifest_path=Path(fold.get("manifest") or base/"manifest.json"); manifest=read(manifest_path); meta=read(data/"metadata.json")
        if manifest["provenance"]["fold_target_vehicle"]!=target: raise ValueError("manifest target mismatch")
        expected,events,exposure=make_expected(meta,data,np.load(data/"vocabulary.npy",allow_pickle=False))
        specs={s["id"]:s for s in manifest["captures"]}
        clean=sorted(k for k,s in specs.items() if s.get("vehicle")==target and s.get("role")=="benign")
        attack_specs={k:s for k,s in specs.items() if s.get("vehicle")==target and s.get("role")=="attack"}
        if len(clean)!=2 or not attack_specs: raise ValueError("target capture inventory is incomplete")
        ledger=read(study/"results"/"study.json")
        if ledger.get("state")!="completed" or len(ledger.get("runs",[]))!=15 or len(ledger.get("summaries",[]))!=5: raise ValueError("fold ledger is incomplete")
        fold_inv=prior["folds"][target]["run_artifacts"]
        score_hashes=[]; seen=set()
        for rec in ledger["runs"]:
            variant=str(rec["variant"]); seed=int(rec["seed"]); run_key=f"{variant}/seed-{seed}"
            pair=(variant,seed)
            if rec.get("state")!="completed" or variant not in VARIANTS or seed not in SEEDS or pair in seen: raise ValueError("missing, failed, or duplicate run")
            seen.add(pair); run_dir=Path(rec["run_dir"]); sp=run_dir/"test_scores.npz"
            expected_sha=fold_inv[run_key]["test_scores.npz"]["sha256"]
            if sha(sp)!=expected_sha: raise ValueError("score hash differs from verified inventory: "+str(sp))
            with np.load(sp,allow_pickle=False) as z: scores=verify_scores(z,expected,sp)
            calibration=read(run_dir/"calibration.json"); source_threshold=float(calibration["threshold"])
            with np.load(run_dir/"calibration_scores.npz",allow_pickle=False) as z:
                source_s=z["score"].astype(np.float64); source_y=z["label"].astype(bool)
            if source_y.any() or not np.all(np.isfinite(source_s)): raise ValueError("source calibration is not benign-only")
            if not np.isclose(source_threshold,np.quantile(source_s,.99,method="higher"),rtol=0,atol=1e-7): raise ValueError("source q99 does not reproduce")
            if not np.array_equal(scores["flagged"].astype(bool),scores["score"]>source_threshold): raise ValueError("original predictions disagree with frozen threshold")
            score_hashes.append({"path":str(sp),"sha256":expected_sha}); caps=scores["capture"].astype(str); y=scores["label"].astype(bool); s=scores["score"].astype(np.float64); family=scores["family"].astype(str)
            attack_ids=set(attack_specs)
            for cal_id,clean_id in ((clean[0],clean[1]),(clean[1],clean[0])):
                cal_mask=caps==cal_id; clean_mask=caps==clean_id; attack_mask=np.isin(caps,list(attack_ids))
                if not cal_mask.any() or not clean_mask.any() or not attack_mask.any() or y[cal_mask].any() or y[clean_mask].any(): raise ValueError("invalid reciprocal calibration/test population")
                target_threshold=float(np.quantile(s[cal_mask],.99,method="higher"))
                for mode,threshold in (("source_threshold",source_threshold),("target_clean_q99",target_threshold)):
                    pred=s>threshold; cm=metric(y[cal_mask],pred[cal_mask]); hm=metric(y[clean_mask],pred[clean_mask]); am=metric(y[attack_mask],pred[attack_mask])
                    fampos=attack_mask&y
                    ap_all=average_precision(s[fampos],s[clean_mask]); auc_all=roc_auc(s[fampos],s[clean_mask])
                    clean_eps,clean_rate=alert_episodes(scores,pred,clean_id,exposure)
                    ev_n=ev_hit=0; delays=[]
                    for c in attack_ids:
                        n,h,d=episode_metrics(scores,pred,events,c); ev_n+=n; ev_hit+=h; delays.extend(d)
                    run_rows.append({"target_vehicle":target,"variant":variant,"seed":seed,"threshold_mode":mode,
                                     "calibration_capture":cal_id,"clean_test_capture":clean_id,
                                     "threshold":threshold,"calibration_fpr_in_sample":cm["fpr"],
                                     "clean_test_windows":hm["windows"],"clean_test_fp":hm["fp"],"clean_test_fpr":hm["fpr"],
                                     "attack_windows":am["windows"],"attack_tp":am["tp"],"attack_fp":am["fp"],"attack_fn":am["fn"],
                                     "attack_window_recall":am["recall"],"attack_context_fpr":am["fpr"],
                                     "attack_positive_windows":int(fampos.sum()),"attack_positive_prevalence_vs_clean":int(fampos.sum())/(int(fampos.sum())+hm["windows"]),
                                     "attack_vs_clean_ap":ap_all,"attack_vs_clean_roc_auc":auc_all,
                                     "attack_events":ev_n,"attack_events_detected":ev_hit,"attack_event_recall":ev_hit/ev_n if ev_n else None,
                                     "detected_event_delay_median_s":float(np.median(delays)) if delays else None,
                                     "clean_false_alert_episodes":clean_eps,"clean_false_alert_episodes_per_hour":clean_rate})
                    families=sorted({str(specs[c].get("family","unknown")) for c in attack_ids})
                    for fam in families:
                        fcap={c for c in attack_ids if str(specs[c].get("family","unknown"))==fam}
                        fmask=attack_mask&np.isin(caps,list(fcap)); pos=fmask&y; neg=clean_mask
                        context_neg=fmask&~y; fm=metric(y[fmask],pred[fmask]); group_n=group_h=0; fdelays=[]
                        for c in fcap:
                            n,h,d=episode_metrics(scores,pred,events,c); group_n+=n; group_h+=h; fdelays.extend(d)
                        common={"target_vehicle":target,"variant":variant,"seed":seed,"threshold_mode":mode,
                                "calibration_capture":cal_id,"clean_test_capture":clean_id,"family":fam,
                                "attack_captures":len(fcap),"positive_attack_windows":int(pos.sum()),
                                "clean_negative_windows":int(neg.sum()),"positive_prevalence":int(pos.sum())/(int(pos.sum())+int(neg.sum())),
                                "family_attack_window_recall":float(np.mean(pred[pos])) if pos.any() else None,
                                "clean_test_fpr":hm["fpr"],"attack_context_negative_windows":int(context_neg.sum()),
                                "attack_context_fpr":float(np.mean(pred[context_neg])) if context_neg.any() else None,
                                "family_vs_clean_ap":average_precision(s[pos],s[neg]),"family_vs_clean_roc_auc":roc_auc(s[pos],s[neg]),
                                "attack_events":group_n,"attack_events_detected":group_h,
                                "attack_event_recall":group_h/group_n if group_n else None,
                                "detected_event_delay_median_s":float(np.median(fdelays)) if fdelays else None}
                        family_rows.append(common)
                        for lo,hi,bname in BINS:
                            pb=pos&oov_mask(expected["oov_fraction"],lo,hi,bname); nb=neg&oov_mask(expected["oov_fraction"],lo,hi,bname)
                            family_rows.append({**common,"oov_bin":bname,"positive_windows_in_bin":int(pb.sum()),
                                                "clean_windows_in_bin":int(nb.sum()),
                                                "positive_prevalence_in_bin":int(pb.sum())/(int(pb.sum())+int(nb.sum())) if (pb.sum()+nb.sum()) else None,
                                                "family_vs_clean_ap_in_bin":average_precision(s[pb],s[nb]),
                                                "family_vs_clean_roc_auc_in_bin":roc_auc(s[pb],s[nb]),
                                                "family_recall_in_bin":float(np.mean(pred[pb])) if pb.any() else None,
                                                "clean_fpr_in_bin":float(np.mean(pred[nb])) if nb.any() else None})
                    for cap in sorted(set(caps)&(attack_ids|{cal_id,clean_id})):
                        capmask=caps==cap
                        for lo,hi,bname in BINS:
                            mask=capmask&oov_mask(expected["oov_fraction"],lo,hi,bname)
                            if not mask.any(): continue
                            m=metric(y[mask],pred[mask])
                            oov_rows.append({"target_vehicle":target,"variant":variant,"seed":seed,"threshold_mode":mode,
                                             "calibration_capture":cal_id,"clean_test_capture":clean_id,"capture":cap,
                                             "capture_role":specs[cap].get("role"),"family":specs[cap].get("family"),
                                             "oov_bin":bname,"windows":m["windows"],"positive_windows":m["tp"]+m["fn"],
                                             "negative_windows":m["fp"]+m["tn"],"mean_oov_fraction":float(np.mean(expected["oov_fraction"][mask])),
                                             "mean_attack_frame_fraction":float(np.mean(expected["attack_frame_fraction"][mask])),
                                             "median_score":float(np.median(s[mask])),"recall":m["recall"],"fpr":m["fpr"]})
        if len(seen)!=15: raise ValueError("fold does not contain all 15 unique variant/seed runs")
        folds.append({"target_vehicle":target,"manifest_sha256":sha(manifest_path),"metadata_sha256":sha(data/"metadata.json"),
                      "ledger_sha256":sha(study/"results"/"study.json"),"saved_score_count":len(score_hashes),"score_hashes":score_hashes})
    if sum(f["saved_score_count"] for f in folds)!=45: raise ValueError("expected 45 score archives")
    groups=defaultdict(list)
    stats=("clean_test_fpr","attack_window_recall","attack_context_fpr","attack_vs_clean_ap","attack_vs_clean_roc_auc","attack_event_recall","clean_false_alert_episodes_per_hour")
    for r in run_rows:
        k=(r["target_vehicle"],r["variant"],r["threshold_mode"]); groups[k].append(r)
    summary=[]
    for key,rows in sorted(groups.items()):
        outrow=dict(zip(("target_vehicle","variant","threshold_mode"),key)); outrow["seed_direction_rows"]=len(rows)
        for k in stats:
            x=[float(r[k]) for r in rows if r[k] is not None]
            outrow[k+"_mean"]=mean(x) if x else None
            outrow[k+"_sample_sd"]=stdev(x) if len(x)>1 else None
        summary.append(outrow)
    if len(run_rows)!=180 or len(summary)!=30 or not family_rows or not oov_rows: raise ValueError("unexpected output row counts")
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out/"run_metrics.csv",run_rows); save_csv(out/"family_clean_metrics.csv",family_rows); save_csv(out/"oov_capture_metrics.csv",oov_rows); save_csv(out/"summary.csv",summary)
    report={"schema_version":1,"state":"completed","created_at":datetime.now(timezone.utc).isoformat(),
            "method":"frozen scores; each original and target benign-only q99 cutoff; attack family positives versus reciprocal target-clean negatives",
            "attack_labels_used_for_threshold":False,"test_clean_scores_used_for_threshold":False,
            "rows":{"runs":len(run_rows),"family_clean_and_oov":len(family_rows),"capture_oov":len(oov_rows),"summary":len(summary)},
            "oov_bins":[b[2] for b in BINS],"folds":folds,
            "limitations":["Previously inspected public development captures; reciprocal directions reuse the same two files and do not imply independent drives.",
                           "64-frame windows overlap by 32 frames and are correlated.",
                           "AP depends on the explicit family-positive/clean-negative case mix; it is descriptive, not deployment precision.",
                           "OOV strata show association only; unseen CAN IDs are not attack labels and numeric IDs do not guarantee semantic equivalence.",
                           "No live hardware, CARLA, safety, or fleet validation. The 1% calibration quantile is not an operational requirement."]}
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Saved-score family and unfamiliar-ID diagnostic","",
           "This report reuses verified frozen LOSO scores. It performs no fitting. Original source benign q99 and one target clean-file q99 are recalculated from benign calibration populations; attack labels and reciprocal clean-test scores never select thresholds.","",
           "Family ranking compares attack-positive windows with normal windows from the reciprocal clean target capture. Reported prevalence is the positive share of that chosen pooled case mix; AP is not deployment precision. The existing attack-context FPR is retained separately. OOV bins use the target-fold training vocabulary and describe association only.","",
           "| Vehicle | Variant | Threshold | Clean FPR | Attack window recall | Attack event recall | Family vs clean AP |","| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append("| {} | {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.3f} |".format(
            r["target_vehicle"],r["variant"],r["threshold_mode"],100*r["clean_test_fpr_mean"],
            100*r["attack_window_recall_mean"],100*r["attack_event_recall_mean"],r["attack_vs_clean_ap_mean"]))
    lines += ["","Detailed rows: `run_metrics.csv` (one row per seed, direction, and threshold), `family_clean_metrics.csv` (each family against clean negatives, plus within-bin rows), `oov_capture_metrics.csv` (capture scores and outcomes by OOV bin), `summary.csv` (macro means across 3 seeds and 2 reciprocal directions), `checksums.sha256`.","",
              "Attack events group positive prepared-frame timestamps separated by more than one second. A detected event has at least one flagged window covering a positive timestamp. Alert episodes merge flagged-window time intervals. These are offline conventions, not a live alert-state machine.","",
              "The source files do not establish independent drives. This is exploratory analysis of previously inspected public captures; no online, hardware, CARLA, vehicle-safety, or fleet claim is supported."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.sha256")
    (out/"checksums.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files),encoding="utf-8")
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--verified-report",type=Path,default=Path("runs/reports/can-train-test-set01-loso-v1-20260925/summary.json"))
    a=ap.parse_args(); r=run(a.root,a.out,a.verified_report)
    print("state={} runs={} families={} oov={} report={}".format(r["state"],r["rows"]["runs"],r["rows"]["family_clean_and_oov"],r["rows"]["capture_oov"],a.out.resolve()/"summary.md"))
if __name__=="__main__": main()
