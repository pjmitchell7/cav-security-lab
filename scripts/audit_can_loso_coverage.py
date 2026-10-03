"""Read-only frame/window CAN-ID coverage audit for frozen LOSO and GEM reports."""
from __future__ import annotations
import argparse, csv, hashlib, json, subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

TARGETS = {"2016":"2016 Chevrolet Silverado","2017":"2017 Subaru Forester","2011":"2011 Chevrolet Traverse"}
BINS = ((0.0,0.0,"zero OOV"),(0.0,0.25,"(0, 0.25]"),(0.25,0.50,"(0.25, 0.50]"),(0.50,0.75,"(0.50, 0.75]"),(0.75,1.0,"(0.75, 1.00]"))
FRAME_FIELDS = ("total_frames","attack_frames","benign_frames","unknown_id_frames","known_id_frames","unknown_attack_frames","known_attack_frames","unknown_benign_frames","known_benign_frames")
WINDOW_FIELDS = ("total_windows","attack_labeled_windows","benign_windows","attack_windows_unknown_attack_frame","attack_windows_unknown_benign_only","attack_windows_no_unknown_anywhere","attack_windows_without_unknown_attack_frame","benign_windows_unknown_id","benign_windows_no_unknown_id","zero_oov_windows","all_oov_windows","oov_0_to_0_25_windows","oov_0_25_to_0_50_windows","oov_0_50_to_0_75_windows","oov_0_75_to_1_00_windows")

def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def write_csv(p,rows):
    if not rows: raise ValueError("empty table: "+str(p))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def hash_row(rows,role,p,expected=None):
    p=Path(p).resolve(); actual=sha(p)
    rows.append({"artifact_role":role,"path":str(p),"sha256":actual,"bytes":p.stat().st_size,
                 "frozen_expected_sha256":expected or "",
                 "matches_frozen_inventory":actual==expected if expected else ""})
    return actual
def prefix(x):
    out=np.empty(len(x)+1,dtype=np.int64);out[0]=0
    np.cumsum(np.asarray(x,dtype=np.int64),dtype=np.int64,out=out[1:])
    return out
def unknown_ids(ids,vocab):
    ix=np.searchsorted(vocab,ids); clipped=np.minimum(ix,len(vocab)-1)
    return ~((ix<len(vocab))&(vocab[clipped]==ids))
def aggregate(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for k,items in sorted(groups.items(),key=lambda x:tuple(map(str,x[0]))):
        row=dict(zip(keys,k));row["capture_count"]=len({x["capture"] for x in items})
        row["captures"]=";".join(sorted({x["capture"] for x in items}))
        for f in fields: row[f]=sum(int(x[f]) for x in items)
        out.append(row)
    return out
def verify_signal_checksums(d):
    checked=[]
    for line in (d/"checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected,name=line.split("  ",1)
        if sha(d/name)!=expected: raise ValueError("signal report checksum mismatch: "+name)
        checked.append(name)
    if not checked: raise ValueError("prior signal report has no checksums")
    return checked

def window_metrics(labels,unknown_attack,unknown_benign,w,h):
    n=max(0,(len(labels)-w)//h+1); starts=np.arange(n,dtype=np.int64)*h
    if n==0:
        values={k:0 for k in WINDOW_FIELDS}; values["total_windows"]=0
        return values,[],starts
    lp=prefix(labels); uap=prefix(unknown_attack);ubp=prefix(unknown_benign)
    a=lp[starts+w]-lp[starts];ua=uap[starts+w]-uap[starts];ub=ubp[starts+w]-ubp[starts]
    pos=a>0; hasua=ua>0;hasub=ub>0;total=ua+ub
    cats=(pos&hasua,pos&~hasua&hasub,pos&~hasua&~hasub,~pos&hasub,~pos&~hasub)
    assert sum(int(x.sum()) for x in cats)==n
    assert int(pos.sum())==int(cats[0].sum()+cats[1].sum()+cats[2].sum())
    frac=total/float(w)
    values={
      "total_windows":n,"attack_labeled_windows":int(pos.sum()),"benign_windows":int((~pos).sum()),
      "attack_windows_unknown_attack_frame":int(cats[0].sum()),
      "attack_windows_unknown_benign_only":int(cats[1].sum()),
      "attack_windows_no_unknown_anywhere":int(cats[2].sum()),
      "attack_windows_without_unknown_attack_frame":int((pos&~hasua).sum()),
      "benign_windows_unknown_id":int(cats[3].sum()),"benign_windows_no_unknown_id":int(cats[4].sum()),
      "zero_oov_windows":int((total==0).sum()),"all_oov_windows":int((total==w).sum()),
      "oov_0_to_0_25_windows":int(((frac>0)&(frac<=.25)).sum()),
      "oov_0_25_to_0_50_windows":int(((frac>.25)&(frac<=.5)).sum()),
      "oov_0_50_to_0_75_windows":int(((frac>.5)&(frac<=.75)).sum()),
      "oov_0_75_to_1_00_windows":int(((frac>.75)&(frac<=1)).sum())}
    assert sum(values[k] for k in ("zero_oov_windows","oov_0_to_0_25_windows","oov_0_25_to_0_50_windows","oov_0_50_to_0_75_windows","oov_0_75_to_1_00_windows"))==n
    bins=[]
    for lo,hi,name in BINS:
        mask=(frac==0) if name=="zero OOV" else ((frac>lo)&(frac<=hi))
        bins.append({"oov_bin":name,"windows":int(mask.sum()),"attack_labeled_windows":int((mask&pos).sum()),
          "benign_windows":int((mask&~pos).sum()),"attack_windows_with_unknown_attack_frame":int((mask&cats[0]).sum()),
          "attack_windows_unknown_benign_only":int((mask&cats[1]).sum()),
          "mean_oov_fraction":float(frac[mask].mean()) if mask.any() else None})
    return values,bins,starts

def analyze_fold(fold,root,prior,hashes,config_rows):
    target=fold["target_vehicle"];year=target[:4]
    if TARGETS.get(year)!=target: raise ValueError("unexpected target "+target)
    base=root/year;data=base/"prepared";manifest_path=Path(fold.get("manifest") or base/"manifest.json").resolve()
    study=Path(fold.get("study_dir") or base/"study").resolve();ledger_path=study/"results"/"study.json"
    meta_path=data/"metadata.json";vocab_path=data/"vocabulary.npy"
    manifest=readj(manifest_path);meta=readj(meta_path);ledger=readj(ledger_path)
    if ledger.get("state")!="completed" or len(ledger.get("runs",[]))!=15: raise ValueError("incomplete fold ledger "+target)
    if manifest.get("provenance",{}).get("fold_target_vehicle")!=target: raise ValueError("manifest target mismatch")
    msha=hash_row(hashes,"LOSO fold manifest",manifest_path);dsha=hash_row(hashes,"LOSO prepared metadata",meta_path)
    hash_row(hashes,"LOSO fold study ledger",ledger_path)
    pf=prior["folds"][target]
    if msha!=pf["source_manifest_sha256"] or dsha!=pf["prepared_metadata_sha256"]: raise ValueError("fold differs from verified inventory")
    w=int(meta["window"]);h=int(meta["hop"])
    if (w,h)!=(64,32): raise ValueError("unexpected window protocol")
    vocab=np.load(vocab_path,allow_pickle=False)
    if vocab.ndim!=1 or not len(vocab) or np.any(vocab[1:]<=vocab[:-1]): raise ValueError("vocabulary not sorted and unique")
    vsha=hash_row(hashes,"LOSO frozen source vocabulary",vocab_path)

    cfgs=[]
    for rec in ledger["runs"]:
        if rec.get("state")!="completed": raise ValueError("unfinished LOSO run")
        cp=Path(rec["run_dir"])/"config.json";cfg=readj(cp);csha=hash_row(hashes,"LOSO frozen run config",cp)
        inv=cfg.get("dataset_artifacts_sha256")
        if not isinstance(inv,dict): raise ValueError("frozen config has no dataset artifact inventory")
        cfgs.append((rec,cfg,cp,csha,inv))
    ref=cfgs[0][4]
    if any(x[4]!=ref for x in cfgs[1:]): raise ValueError("fold run configs disagree on data inventory")
    if ref.get(vocab_path.name)!=vsha: raise ValueError("vocabulary does not match frozen run config")
    for rec,cfg,cp,csha,_ in cfgs:
        if cfg.get("dataset_metadata_sha256")!=dsha or cfg.get("data_manifest_sha256")!=msha: raise ValueError("run config metadata/manifest mismatch")
        config_rows.append({"target_vehicle":target,"variant":rec["variant"],"seed":rec["seed"],"config_path":str(cp.resolve()),
          "config_sha256":csha,"git_revision":cfg.get("git_revision",""),"dataset_inventory_files":len(ref),"inventory_consistent":True})

    specs={x["id"]:x for x in manifest["captures"]}
    target_specs={c:s for c,s in specs.items() if s.get("vehicle")==target and s.get("role") in {"benign","attack"}}
    clean=sorted(c for c,s in target_specs.items() if s["role"]=="benign")
    if len(clean)!=2: raise ValueError("expected two target benign captures")
    segments=[s for s in meta["segments"] if s.get("split")=="test" and s.get("capture") in target_specs]
    if len(segments)!=len(target_specs) or {s["capture"] for s in segments}!=set(target_specs): raise ValueError("target test segments differ from manifest")
    if len({s["capture"] for s in segments})!=len(segments): raise ValueError("duplicate target prepared segment")
    frame_rows=[];window_rows=[];bin_rows=[];prepared_rows=[]
    for seg in sorted(segments,key=lambda x:x["capture"]):
        cap=seg["capture"];spec=target_specs[cap];fam=str(spec.get("family","unknown"));role=spec["role"]
        if seg.get("family")!=fam or seg.get("role")!=role: raise ValueError("manifest/metadata family-role mismatch: "+cap)
        filename=seg["file"]
        if Path(filename).name!=filename: raise ValueError("unsafe prepared segment name")
        path=data/filename;expected=ref.get(filename)
        if not expected: raise ValueError("prepared array absent from frozen run inventory: "+filename)
        actual=hash_row(hashes,"LOSO prepared target test segment",path,expected)
        if actual!=expected: raise ValueError("prepared array SHA differs from frozen run config: "+filename)
        frames=np.load(path,mmap_mode="r",allow_pickle=False)
        if len(frames)!=int(seg.get("rows",len(frames))) or not {"label","can_id"}.issubset(frames.dtype.names or ()): raise ValueError("prepared array schema/count mismatch")
        labels=np.asarray(frames["label"],dtype=bool);unknown=unknown_ids(frames["can_id"],vocab)
        attack_unknown=unknown&labels;benign_unknown=unknown&~labels
        n=len(labels);an=int(labels.sum());un=int(unknown.sum());uan=int(attack_unknown.sum());ubn=int(benign_unknown.sum())
        if role=="benign" and an: raise ValueError("benign capture has attack labels: "+cap)
        fvals={"total_frames":n,"attack_frames":an,"benign_frames":n-an,"unknown_id_frames":un,"known_id_frames":n-un,
          "unknown_attack_frames":uan,"known_attack_frames":an-uan,"unknown_benign_frames":ubn,"known_benign_frames":n-an-ubn}
        assert fvals["unknown_attack_frames"]+fvals["known_attack_frames"]==an
        assert fvals["unknown_benign_frames"]+fvals["known_benign_frames"]==n-an
        frame_rows.append({"target_vehicle":target,"capture_vehicle":spec.get("vehicle",""),"capture_role":role,"family":fam,"capture":cap,
          "prepared_segment":filename,"frame_identity_scheme":"capture ID + prepared frame index","first_prepared_frame_index":0 if n else "",
          "last_prepared_frame_index":n-1 if n else "",**fvals,
          "unknown_id_frame_fraction":un/n if n else None,"unknown_attack_frame_fraction":uan/an if an else None,
          "unknown_benign_frame_fraction":ubn/(n-an) if n-an else None,"prepared_array_sha256":actual})
        wvals,pbins,starts=window_metrics(labels,attack_unknown,benign_unknown,w,h)
        window_rows.append({"target_vehicle":target,"capture_vehicle":spec.get("vehicle",""),"capture_role":role,"family":fam,"capture":cap,
          "prepared_segment":filename,"window_frames":w,"hop_frames":h,"window_identity_scheme":"capture ID + zero-based window index",
          "first_window_index":0 if len(starts) else "","last_window_index":len(starts)-1 if len(starts) else "",
          "window_start_frame_first":int(starts[0]) if len(starts) else "","window_start_frame_last":int(starts[-1]) if len(starts) else "",**wvals})
        for row in pbins: bin_rows.append({"target_vehicle":target,"capture_vehicle":spec.get("vehicle",""),"capture_role":role,
          "family":fam,"capture":cap,"window_frames":w,"hop_frames":h,**row})
        prepared_rows.append({"target_vehicle":target,"capture":cap,"family":fam,"role":role,"prepared_path":str(path.resolve()),
          "sha256":actual,"frozen_config_sha256":expected,"matches_frozen_config":True,"frame_count":n})
        del frames,labels,unknown,attack_unknown,benign_unknown
    return frame_rows,window_rows,bin_rows,prepared_rows

def gem_audit(root,hashes):
    result_path=root/"gem-can-family-results"/"results.json";summary_path=root/"gem-can-family-results"/"summary.md";ledger_path=root/"study.json"
    results=readj(result_path);ledger=readj(ledger_path)
    result_sha=hash_row(hashes,"GEM saved family results",result_path)
    hash_row(hashes,"GEM saved family summary",summary_path);hash_row(hashes,"GEM study ledger",ledger_path)
    if results.get("study_state")!="completed" or results.get("run_count")!=15 or ledger.get("state")!="completed" or len(ledger.get("runs",[]))!=15: raise ValueError("GEM study incomplete")
    lr={(r["variant"],int(r["seed"])):r for r in ledger["runs"]};seen=set();rows=[]
    for variant,v in results["variants"].items():
        if len(v.get("runs",[]))!=3: raise ValueError("GEM variant missing runs")
        for r in v["runs"]:
            key=(variant,int(r["seed"]))
            if key in seen or r.get("run_state")!="completed" or key not in lr or lr[key].get("state")!="completed": raise ValueError("GEM result/ledger mismatch")
            seen.add(key);br=r["attack_families"]["Brake Tampering"];st=r["attack_families"]["Steering Tampering"]
            if (br["positive_windows_without_dos"],br["detected_windows_without_dos"],st["positive_windows_without_dos"],st["detected_windows_without_dos"])!=(48,0,48,0): raise ValueError("GEM saved no-DoS result differs")
            score=Path(lr[key]["run_dir"])/"test_scores.npz";expected=r.get("hashes",{}).get("test_scores_sha256")
            if not expected or hash_row(hashes,"GEM saved test score archive",score,expected)!=expected: raise ValueError("GEM score hash mismatch")
            rows.append({"variant":variant,"seed":int(r["seed"]),"unique_joint_brake_steering_no_dos_windows":48,
              "brake_windows_without_dos":48,"brake_detected_without_dos":0,"brake_missed_without_dos":48,
              "steering_windows_without_dos":48,"steering_detected_without_dos":0,"steering_missed_without_dos":48,
              "test_scores_sha256":expected,"score_hash_matches_results_inventory":True})
    if len(seen)!=15 or set(lr)!=seen: raise ValueError("GEM run inventory is not exactly 15")
    return rows,result_sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--loso-root",type=Path,default=Path("runs/can/can-train-test-set01-loso-v1-20260925"))
    p.add_argument("--verified-report",type=Path,default=Path("runs/reports/can-train-test-set01-loso-v1-20260925/summary.json"))
    p.add_argument("--signal-report-dir",type=Path,default=Path("runs/reports/can-loso-signal-audit-v1-20260929"))
    p.add_argument("--gem-root",type=Path,default=Path("runs/can/gem-can-v3-comparison-20260924"))
    p.add_argument("--out",type=Path,default=Path("runs/reports/can-loso-signal-audit-supplement-v1-20260929"))
    a=p.parse_args();root=a.loso_root.resolve();out=a.out.resolve();sig=a.signal_report_dir.resolve();gemroot=a.gem_root.resolve()
    if out.exists(): raise ValueError("supplement output already exists; refusing overwrite: "+str(out))
    prior=readj(a.verified_report)
    if prior.get("state")!="verified_completed" or prior.get("run_count")!=45 or prior.get("summary_count")!=15: raise ValueError("verified LOSO report incomplete")
    signal=readj(sig/"summary.json")
    if signal.get("state")!="completed": raise ValueError("prior signal report incomplete")
    signal_checks=verify_signal_checksums(sig)
    orchpath=root/"orchestrator.json";orch=readj(orchpath)
    if orch.get("state") not in {"completed","completed_after_recovery"} or len(orch.get("folds",[]))!=3: raise ValueError("LOSO orchestrator incomplete")
    hashes=[];script_hash=hash_row(hashes,"Supplement analysis script",Path(__file__))
    verified_hash=hash_row(hashes,"Original verified LOSO report",a.verified_report)
    for x in sorted(q for q in sig.iterdir() if q.is_file()): hash_row(hashes,"Prior signal report file",x)
    hash_row(hashes,"Prior signal audit script",Path("scripts/analyze_can_loso_signals.py"))
    hash_row(hashes,"LOSO orchestrator",orchpath)
    fr=[];wr=[];br=[];pr=[];cr=[]
    for fold in orch["folds"]:
        f,w,b,prows=analyze_fold(fold,root,prior,hashes,cr);fr.extend(f);wr.extend(w);br.extend(b);pr.extend(prows)
    ff=aggregate(fr,("target_vehicle","capture_vehicle","capture_role","family"),FRAME_FIELDS)
    wf=aggregate(wr,("target_vehicle","capture_vehicle","capture_role","family"),WINDOW_FIELDS)
    bf=aggregate(br,("target_vehicle","capture_vehicle","capture_role","family","oov_bin"),
      ("windows","attack_labeled_windows","benign_windows","attack_windows_with_unknown_attack_frame","attack_windows_unknown_benign_only"))
    gem,gemsha=gem_audit(gemroot,hashes)
    silver=[r for r in br if r["target_vehicle"]==TARGETS["2016"] and r["capture_role"]=="benign" and r["oov_bin"]=="(0.50, 0.75]"]
    n_high=sum(int(r["windows"]) for r in silver)
    if n_high!=1: raise ValueError("expected one unique Silverado clean window in (0.50,0.75]")
    try: head=subprocess.run(["git","rev-parse","HEAD"],cwd=Path(__file__).resolve().parent.parent,check=True,capture_output=True,text=True).stdout.strip()
    except (OSError,subprocess.CalledProcessError): head="unavailable"
    out.mkdir(parents=True)
    write_csv(out/"frame_coverage_by_capture.csv",fr);write_csv(out/"frame_coverage_by_family.csv",ff)
    write_csv(out/"window_coverage_by_capture.csv",wr);write_csv(out/"window_coverage_by_family.csv",wf)
    write_csv(out/"window_oov_bins_by_capture.csv",br);write_csv(out/"window_oov_bins_by_family.csv",bf)
    write_csv(out/"prepared_hashes.csv",pr);write_csv(out/"run_config_inventories.csv",cr)
    write_csv(out/"gem_no_dos_by_run.csv",gem);write_csv(out/"input_hashes.csv",hashes)
    summary={"schema_version":1,"state":"completed","created_at":datetime.now(timezone.utc).isoformat(),
      "method":"read-only exact counts from frozen target-fold prepared arrays; no scoring or training",
      "repo_head":head,"window_frames":64,"hop_frames":32,
      "frame_identity":"capture ID + prepared frame index","window_identity":"capture ID + zero-based window index; start=index*32; end exclusive=start+64",
      "window_categories":{"attack_windows_unknown_attack_frame":"positive window; at least one OOV ID on an attack-labeled frame",
        "attack_windows_unknown_benign_only":"positive window; no OOV attack frame, but an OOV benign-labeled background frame",
        "attack_windows_no_unknown_anywhere":"positive window; no OOV ID anywhere",
        "benign_windows_unknown_id":"negative window with at least one OOV ID",
        "benign_windows_no_unknown_id":"negative window with no OOV ID"},
      "unique_silverado_clean_windows_in_0_50_to_0_75_oov_bin":n_high,
      "silverado_high_oov_capture_counts":[{"capture":r["capture"],"unique_windows":int(r["windows"])} for r in silver],
      "target_capture_count":len(fr),"window_oov_bin_rows":len(br),"frame_family_rows":len(ff),"window_family_rows":len(wf),
      "gem":{"results_sha256":gemsha,"verified_completed_runs":len(gem),
        "all_15_saved_test_score_hashes_match_results_inventory":all(r["score_hash_matches_results_inventory"] for r in gem),
        "unique_joint_brake_steering_without_dos_windows_per_run":48,
        "brake_tampering_without_dos":"0 detections / 48 windows per saved run",
        "steering_tampering_without_dos":"0 detections / 48 windows per saved run",
        "same_48_windows_note":"Brake and steering labels overlap; do not add the two 48-window denominators."},
      "provenance":{"supplement_script_sha256":script_hash,"verified_loso_report_sha256":verified_hash,
        "prior_signal_report_checksum_files_verified":signal_checks,"prepared_arrays_and_vocabulary_historically_pinned":True,
        "prepared_hashes_matched_all_15_run_configs_per_fold":True,"run_configs_checked":len(cr),
        "input_hashes_csv":"input_hashes.csv","prepared_hashes_csv":"prepared_hashes.csv","run_config_inventories_csv":"run_config_inventories.csv"},
      "limits":["Prepared frames/windows are exact counts, not independent samples; 64/32 windows overlap.",
        "OOV means ID absent from fold training vocabulary and does not prove signal semantics or causality.",
        "GEM counts are copied from saved per-run results after matching all 15 test-score hashes; this is not a new GEM evaluation.",
        "GEM's 48 no-DoS windows contain both brake and steering labels and do not isolate either actuator."]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# CAN LOSO coverage supplement","",
      "Read-only supplemental counts from frozen target-fold prepared test arrays. No model scores were recomputed and no models were trained.","",
      "Frames are identified by capture ID plus prepared-frame index. Windows are identified by capture ID plus zero-based window index (64 frames, 32-frame hop). The five window categories are exhaustive and nonoverlapping.","",
      "Every target test-array and vocabulary SHA-256 matched the dataset-artifact inventory in all 45 frozen run configs. Exact hashes and paths are in prepared_hashes.csv, run_config_inventories.csv, and input_hashes.csv.","",
      "## Silverado clean-window correction","","There is exactly one unique Silverado clean window in the (0.50, 0.75] OOV bin, in silverado_benign_4; silverado_benign_3 has none. The prior capture/OOV CSV repeats that same window across runs and reciprocal directions; it is not six unique windows.","",
      "| Capture | Unique windows | Zero OOV | (0.25, 0.50] | (0.50, 0.75] | (0.75, 1.00] |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted([x for x in wr if x["target_vehicle"]==TARGETS["2016"] and x["capture_role"]=="benign"],key=lambda x:x["capture"]):
        lines.append("| {} | {} | {} | {} | {} | {} |".format(r["capture"],r["total_windows"],r["zero_oov_windows"],r["oov_0_25_to_0_50_windows"],r["oov_0_50_to_0_75_windows"],r["oov_0_75_to_1_00_windows"]))
    lines += ["","## Attack-frame novelty","","The frame and window tables separate OOV IDs on attack-labeled frames from OOV IDs on benign background frames. An attack-labeled window can therefore be OOV because the attack frame itself uses an unfamiliar ID, because only benign background frames do, or not at all.","",
      "## GEM no-DoS tampering","","All 15 saved GEM runs were joined to the study ledger and their test-score SHA-256 values matched results.json. Each reports 0/48 detections for brake tampering without DoS and 0/48 for steering tampering without DoS. These are the same 48 jointly labeled windows, not 96 unique windows. See gem_no_dos_by_run.csv.","",
      "## Tables","","- frame_coverage_by_capture.csv and frame_coverage_by_family.csv: frame totals and known/unknown-ID intersections.",
      "- window_coverage_by_capture.csv and window_coverage_by_family.csv: exhaustive attack/benign categories, plus zero/all-OOV counts.",
      "- window_oov_bins_by_capture.csv and window_oov_bins_by_family.csv: exact unique-window denominators by existing OOV bins.",
      "- gem_no_dos_by_run.csv: saved GEM no-DoS metrics by variant and seed.",
      "- prepared_hashes.csv, run_config_inventories.csv, and input_hashes.csv: provenance.",
      "","Previously inspected public development captures only; overlap and capture/session dependence remain. No new validation or operational claim is made."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files=sorted(x for x in out.iterdir() if x.is_file() and x.name!="checksums.sha256")
    (out/"checksums.sha256").write_text("".join(f"{sha(x)}  {x.name}\n" for x in files),encoding="utf-8")
    print("state=completed captures={} windows={} oov_bin_rows={} gem_runs={} output={}".format(len(fr),len(wr),len(br),len(gem),out))
if __name__=="__main__": main()
