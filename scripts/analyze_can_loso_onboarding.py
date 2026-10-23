"""Analyze vehicle-specific benign threshold onboarding on completed LOSO scores."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
import numpy as np

VARIANTS = ("dense", "sequence", "id", "timing", "combined")
SEEDS = (42, 43, 44)
TARGETS = {"2016":"2016 Chevrolet Silverado",
           "2017":"2017 Subaru Forester",
           "2011":"2011 Chevrolet Traverse"}
KEYS = {"score","label","capture","family","start_s","end_s","flagged"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def metrics(y, pred):
    y=np.asarray(y,dtype=bool); pred=np.asarray(pred,dtype=bool)
    tp=int(np.count_nonzero(y&pred)); fp=int(np.count_nonzero(~y&pred))
    tn=int(np.count_nonzero(~y&~pred)); fn=int(np.count_nonzero(y&~pred))
    return {"windows":len(y),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,
            "fpr":fp/(fp+tn) if fp+tn else None}


def ap(y, s):
    y=np.asarray(y,dtype=bool); s=np.asarray(s,dtype=np.float64)
    n=int(y.sum())
    if not n:return None
    ix=np.argsort(-s,kind="stable"); ss=s[ix]; tp=np.cumsum(y[ix],dtype=np.int64)
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ix)-1]
    return float(np.sum((tp[ends]/(ends+1))*np.diff(np.r_[0.,tp[ends]/n])))


def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(out[-1][1],b))
        else: out.append((a,b))
    return out


def events(scores, pred, groups):
    ids=scores["_codes"]; code_map=scores["_code_map"]
    total=hit=0; delays=[]
    for capture, attack_groups in groups.items():
        ix=np.flatnonzero(ids==code_map[capture]); ix=ix[pred[ix]]
        starts=scores["start_s"][ix].astype(float); ends=scores["end_s"][ix].astype(float)
        order=np.argsort(starts,kind="stable"); starts,ends=starts[order],ends[order]
        for group in attack_groups:
            if not len(group):continue
            total+=1; first,last=float(group[0]),float(group[-1])
            use=(starts<=last)&(ends>=first); a,b=starts[use],ends[use]
            if not len(a):continue
            pos=np.searchsorted(group,a,side="left"); ok=pos<len(group)
            ok &= group[np.minimum(pos,len(group)-1)]<=b
            if np.any(ok): hit+=1; delays.append(max(0.,float(b[ok].min())-first))
    return {"attack_episodes":total,"detected_attack_episodes":hit,
            "attack_episode_recall":hit/total if total else None,
            "attack_episode_delay_median_s":float(np.median(delays)) if delays else None}


def evaluate(scores, threshold, cal_id, clean_id, attack_ids, family_map, groups, exposure):
    s=scores["score"].astype(np.float64); y=scores["label"].astype(bool)
    ids=scores["_codes"]; code=scores["_code_map"]; pred=s>threshold
    cal=ids==code[cal_id]; clean=ids==code[clean_id]
    attack=np.isin(ids,[code[c] for c in attack_ids])
    if not cal.any() or not clean.any() or not attack.any() or y[cal].any() or y[clean].any():
        raise ValueError("invalid onboarding partition or positive benign labels")
    cm=metrics(y[cal],pred[cal]); hm=metrics(y[clean],pred[clean]); am=metrics(y[attack],pred[attack])
    ix=np.flatnonzero(clean&pred)
    intervals=merge([(float(scores["start_s"][i]),float(scores["end_s"][i])) for i in ix])
    duration=exposure[clean_id]
    covered=sum(max(0.,b-a) for a,b in intervals)
    row={"calibration_capture":cal_id,"clean_test_capture":clean_id,
         "calibration_capture_windows":cm["windows"],"calibration_capture_fp":cm["fp"],
         "calibration_capture_fpr":cm["fpr"],"clean_test_windows":hm["windows"],
         "clean_test_fp":hm["fp"],"clean_test_tn":hm["tn"],"clean_test_fpr":hm["fpr"],
         "clean_exposure_s":duration,"false_alert_episodes":len(intervals),
         "false_alert_episodes_per_hour":len(intervals)/(duration/3600) if duration>0 else None,
         "flagged_window_coverage_s":covered,
         "flagged_window_coverage_fraction":covered/duration if duration>0 else None,
         "attack_context_windows":am["windows"],"attack_context_tp":am["tp"],
         "attack_context_fp":am["fp"],"attack_context_tn":am["tn"],
         "attack_context_fn":am["fn"],"attack_context_precision":am["precision"],
         "attack_context_recall":am["recall"],"attack_context_fpr":am["fpr"],
         "attack_average_precision":ap(y[attack],s[attack]),
         **events(scores,pred,groups),"threshold":float(threshold)}
    families=[]
    for family in sorted({family_map[c] for c in attack_ids}):
        capids=[code[c] for c in attack_ids if family_map[c]==family]
        mask=np.isin(ids,capids); m=metrics(y[mask],pred[mask])
        families.append({"family":family,"captures":len(capids),**m,
                         "positive_windows":m["tp"]+m["fn"]})
    captures=[]
    for capture in sorted(attack_ids|{cal_id,clean_id}):
        mask=ids==code[capture]; m=metrics(y[mask],pred[mask])
        captures.append({"capture":capture,"role":"attack" if capture in attack_ids else "benign",
                         "family":family_map[capture],**m})
    return row,families,captures


def write_csv(path, rows):
    if not rows:raise ValueError("empty report table: "+str(path))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def summarize(rows):
    keys=("target_vehicle","variant","threshold_mode","calibration_capture","clean_test_capture")
    stats=("calibration_capture_fpr","clean_test_fpr","false_alert_episodes_per_hour",
           "flagged_window_coverage_fraction","attack_context_precision","attack_context_recall",
           "attack_context_fpr","attack_episode_recall","attack_average_precision",
           "attack_episode_delay_median_s")
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for key, values in sorted(groups.items()):
        row=dict(zip(keys,key)); row["seeds"]=len(values)
        row["threshold_mean"]=mean(r["threshold"] for r in values)
        row["threshold_sample_sd"]=stdev(r["threshold"] for r in values)
        for k in stats:
            v=[r[k] for r in values if r[k] is not None]
            row[k+"_mean"]=mean(v) if v else None
            row[k+"_sample_sd"]=stdev(v) if len(v)>1 else None
        result.append(row)
    return result


def run(root,out,prior_path):
    root=root.resolve(); out=out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("report output must be new or empty: "+str(out))
    prior=read(prior_path)
    if prior.get("state")!="verified_completed" or prior.get("run_count")!=45 or prior.get("summary_count")!=15:
        raise ValueError("verified LOSO report does not cover all 45 runs and 15 summaries")
    orch=read(root/"orchestrator.json")
    if orch.get("state")!="completed" or len(orch.get("folds",[]))!=3:
        raise ValueError("LOSO orchestrator is incomplete")
    out.mkdir(parents=True,exist_ok=True)
    run_rows=[]; family_rows=[]; capture_rows=[]; fold_rows=[]
    for fold in orch["folds"]:
        year=str(fold["target_vehicle"])[:4]; target=TARGETS.get(year)
        if fold["target_vehicle"]!=target:raise ValueError("unexpected target fold")
        base=root/year; manifest_path=Path(fold.get("manifest") or base/"manifest.json")
        prepared=base/"prepared"; study_dir=Path(fold.get("study_dir") or base/"study")
        manifest=read(manifest_path); meta=read(prepared/"metadata.json")
        if manifest["provenance"]["fold_target_vehicle"]!=target:raise ValueError("manifest target mismatch")
        specs={x["id"]:x for x in manifest["captures"]}
        clean=sorted(k for k,x in specs.items() if x.get("vehicle")==target and x.get("role")=="benign")
        attacks={k for k,x in specs.items() if x.get("vehicle")==target and x.get("role")=="attack"}
        pinned=manifest["provenance"]["selected_source_hashes"]
        if len(clean)!=2 or not attacks:raise ValueError("target needs two clean captures and attacks")
        if not pinned.get(specs[clean[0]]["source_path"]) or pinned.get(specs[clean[0]]["source_path"])==pinned.get(specs[clean[1]]["source_path"]):
            raise ValueError("clean captures lack distinct pinned source hashes")
        exposure={}; groups={}
        segments=[x for x in meta["segments"] if x["split"]=="test"]
        for seg in segments:
            frames=np.load(prepared/seg["file"],mmap_mode="r",allow_pickle=False)
            exposure[seg["capture"]]=float(frames["timestamp"][-1]-frames["timestamp"][0])
            if seg["capture"] in attacks:
                t=frames["timestamp"][frames["label"]>0].astype(np.float64)
                groups[seg["capture"]]=np.split(t,np.flatnonzero(np.diff(t)>1.0)+1) if len(t) else []
        ledger_path=Path(fold.get("study_dir") or base/"study")/"results"/"study.json"
        ledger=read(ledger_path)
        if ledger.get("state")!="completed" or len(ledger.get("runs",[]))!=15 or len(ledger.get("summaries",[]))!=5:
            raise ValueError("fold lacks all completed runs and summaries")
        verified_fold=prior["folds"][target]["run_artifacts"]
        score_hashes=[]; family_map={k:str(v.get("family","normal")) for k,v in specs.items()}
        for rec in ledger["runs"]:
            variant,seed=rec["variant"],int(rec["seed"])
            if variant not in VARIANTS or seed not in SEEDS or rec.get("state")!="completed":raise ValueError("incomplete run record")
            run_dir=Path(rec["run_dir"]); run_key="{}/seed-{}".format(variant,seed)
            expected_hash=verified_fold[run_key]["test_scores.npz"]["sha256"]
            score_path=run_dir/"test_scores.npz"
            if digest(score_path)!=expected_hash:raise ValueError("test-score hash differs from verified LOSO report")
            with np.load(score_path,allow_pickle=False) as z:
                if set(z.files)!=KEYS:raise ValueError("unexpected test score archive schema")
                scores={k:z[k] for k in z.files}
            if not np.all(np.isfinite(scores["score"])):raise ValueError("nonfinite model score")
            names,codes=np.unique(scores["capture"].astype(str),return_inverse=True)
            scores["_codes"]=codes.astype(np.int16)
            scores["_code_map"]={str(n):int(i) for i,n in enumerate(names)}
            ids=set(scores["_code_map"])
            if not (set(clean)|attacks).issubset(ids):raise ValueError("target captures missing in scores")
            cal=read(run_dir/"calibration.json"); source=float(cal["threshold"])
            with np.load(run_dir/"calibration_scores.npz",allow_pickle=False) as z:
                source_scores=z["score"].astype(float); source_labels=z["label"].astype(bool)
            if source_labels.any() or not np.all(np.isfinite(source_scores)):raise ValueError("source cutoff is not benign-only")
            if not math.isclose(source,float(np.quantile(source_scores,.99,method="higher")),rel_tol=0,abs_tol=1e-7):
                raise ValueError("source threshold failed reproduction")
            if not np.array_equal(scores["flagged"].astype(bool),scores["score"]>source):
                raise ValueError("saved original flags do not match source threshold")
            score_hashes.append({"path":str(score_path),"sha256":expected_hash})
            for cal_id,clean_id in ((clean[0],clean[1]),(clean[1],clean[0])):
                cm=scores["_codes"]==scores["_code_map"][cal_id]
                y=scores["label"].astype(bool)
                if not cm.any() or y[cm].any():raise ValueError("target calibration is empty or positive")
                target_threshold=float(np.quantile(scores["score"][cm],.99,method="higher"))
                for mode,threshold in (("source_threshold",source),("target_clean_q99",target_threshold)):
                    m,fr,cr=evaluate(scores,threshold,cal_id,clean_id,attacks,family_map,groups,exposure)
                    run_rows.append({"target_vehicle":target,"variant":variant,"seed":seed,
                                     "threshold_mode":mode,**m})
                    family_rows.extend({"target_vehicle":target,"variant":variant,"seed":seed,
                                        "threshold_mode":mode,"calibration_capture":cal_id,
                                        "clean_test_capture":clean_id,**r} for r in fr)
                    capture_rows.extend({"target_vehicle":target,"variant":variant,"seed":seed,
                                         "threshold_mode":mode,"calibration_capture":cal_id,
                                         "clean_test_capture":clean_id,**r} for r in cr)
        fold_rows.append({"target_vehicle":target,"manifest_sha256":digest(manifest_path),
                          "metadata_sha256":digest(prepared/"metadata.json"),
                          "study_sha256":digest(ledger_path),"score_hashes":score_hashes})
    summary=summarize(run_rows)
    write_csv(out/"run_metrics.csv",run_rows); write_csv(out/"family_metrics.csv",family_rows)
    write_csv(out/"capture_metrics.csv",capture_rows); write_csv(out/"summary.csv",summary)
    report={"schema_version":1,"state":"completed","created_at":datetime.now(timezone.utc).isoformat(),
            "study":"retrospective target-clean-capture threshold onboarding comparison",
            "method":{"weights_scaler_vocabulary":"fixed LOSO artifacts; no retraining",
                      "source_threshold":"existing benign-source higher-method q99",
                      "target_threshold":"higher-method q99 from one whole target clean capture",
                      "decision":"score > threshold","attack_labels_used_for_threshold":False,
                      "directions":"both reciprocal whole-capture directions; kept separate"},
            "limitations":["Previously inspected public development data; not untouched confirmation.",
                           "Two clean files per target; trip/session independence undocumented.",
                           "64-frame windows overlap at 32-frame hop and are correlated.",
                           "Attack captures contain repeated normal prefixes noted in LOSO report.",
                           "Only threshold changes; model, vocabulary, and scaler remain fixed.",
                           "Offline analysis is not live monitoring or vehicle-safety validation."],
            "folds":fold_rows,"run_rows":len(run_rows),"family_rows":len(family_rows),
            "capture_rows":len(capture_rows)}
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# CAN vehicle-onboarding threshold comparison","",
           "This reuses the completed LOSO model scores and retrains nothing. One clean target capture sets a higher-method 99th-percentile cutoff; the other clean capture and all target attack captures are evaluated with score greater than threshold. The source-trained cutoff is the paired baseline. Attack labels do not set thresholds.","",
           "| Target | Variant | Calibration to clean test | Cutoff | Clean test FPR | Attack recall | Attack-context FPR | AP |",
           "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append("| {} | {} | {} to {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.3f} |".format(
            r["target_vehicle"],r["variant"],r["calibration_capture"],r["clean_test_capture"],
            r["threshold_mode"],100*r["clean_test_fpr_mean"],100*r["attack_context_recall_mean"],
            100*r["attack_context_fpr_mean"],r["attack_average_precision_mean"]))
    lines += ["","Family results are in family_metrics.csv. Capture detail is in capture_metrics.csv; seeds are in run_metrics.csv.",
              "Calibration-capture FPR is in-sample. Flagged-window coverage and merged episodes describe offline windows, not a live alarm policy.",
              "This is retrospective development evidence on previously inspected public captures. Each target has two clean files with undocumented session independence; reciprocal directions are sensitivity checks, not independent drive replication. Windows overlap. Threshold-only adaptation leaves model weights and preprocessing unchanged. It does not establish hardware, CARLA, live-monitor, safety, or fleet performance."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files=[p for p in sorted(out.iterdir()) if p.is_file() and p.name!="checksums.sha256"]
    (out/"checksums.sha256").write_text("".join("{}  {}\n".format(digest(p),p.name) for p in files),encoding="utf-8")
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--verified-report",type=Path,default=Path("runs/reports/can-train-test-set01-loso-v1-20260925/summary.json"))
    a=ap.parse_args(); result=run(a.root,a.out,a.verified_report)
    print("state={} rows={} report={}".format(result["state"],result["run_rows"],a.out.resolve()/"summary.json"))

if __name__=="__main__":main()