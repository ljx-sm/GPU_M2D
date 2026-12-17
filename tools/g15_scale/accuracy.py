"""Audit Fig. 9 accuracy over valid 10k-image trials, with explicit denominators."""
import argparse
import csv
import json
import statistics
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from report import require
from clean import ROOT, MANIFEST, PROJECT, MODELS, g11, sha
sys.path.insert(0,str(PROJECT/"tools/g5_faultinj"))
import fault_model as fm

BASES = {
    "mobilenetv3_large_100": "MobileNetV3-L",
    "efficientnet_b0": "EfficientNet-B0",
    "vit_base_patch16_224": "ViT-B",
    "swin_tiny_patch4_window7_224": "Swin-T",
}


def rows(file):
    with file.open() as handle:
        return list(csv.DictReader(handle))


def point(name, run, ber, ref=None):
    original = name in BASES
    workload = ("g7v2_imagenet1k_" if original else "g11_imagenet1k_")+name
    s = json.loads((run/"summary.json").read_text())
    fm.assert_frozen_levels(workload)
    level = fm.level_by_name(s["level"], workload)
    require(s["status"]=="G5_CAMPAIGN_VERIFIED" and not s["failures"] and s["workload"]==workload
            and s["fault_mode"]=="dram_sram" and s["seed"]==7 and not s["lost_event_count"]
            and s["g8_cache_ber_frozen"] and s["g8_cache_rho"]==10 and s["g8_cache_ber"]==10*ber
            and level["ber"]==ber and s["trials_requested"]==100 and s["images_per_trial"]==10000,
            f"Unexpected protocol for {run}")
    folder = (Path("/data1/luojx/g7_models") if original else MODELS)/name
    baseline = json.loads((folder/"eval/clean_summary.json").read_text())
    require(sha(folder/"clean.engine")==s["engine_sha256"]==baseline["int8"]["engine_sha256"], "Changed engine")
    for stem, field in (("clean_pass","clean_pass"),("trial_result","trial_result"),("image_detail","image_detail")):
        require(sha(run/f"g1_5_g5_{stem}.csv")==s[field+"_sha256"], f"Changed {stem}")
    clean = rows(run/"g1_5_g5_clean_pass.csv")
    require(len(clean)==10000 and all(int(r["image_index"])==i and r["path"]==target["path"]
            and r["label"]==target["label"] for i,(r,target) in enumerate(zip(clean, rows(g11.EVAL_CSV),strict=True))),
            "Changed evaluation images")
    labels=np.array([int(r["label"]) for r in clean])
    clean_class=np.array([int(r["clean_class"]) for r in clean])
    require(abs((labels==clean_class).mean()-baseline["int8"]["top1_accuracy"])<1e-10,"Clean mismatch")
    trials=rows(run/"g1_5_g5_trial_result.csv")
    fatal=set(s.get("process_fatal_trials",[]))
    by_id={int(r["trial_index"]):r for r in trials}
    require(len(fatal)==s["process_fatal_count"] and len(trials)==len(by_id)==s["trials_completed"]
            and not fatal.intersection(by_id) and fatal.union(by_id)==set(range(100)),"Missing trials")
    due={i for i,r in by_id.items() if r["injected_outcome"]=="DUE_INVALID_OUTPUT"}
    valid=set(by_id)-due
    require(all(int(by_id[i]["images_evaluated"])==10000 for i in valid)
            and all(r["sanity_matches_clean"]=="1" for r in trials),"Incomplete valid trial")
    seen=np.zeros(1000000,dtype=bool)
    hits=np.zeros(100,dtype=np.int64)
    valid_mask=np.array([i in valid for i in range(100)])
    for df in pd.read_csv(run/"g1_5_g5_image_detail.csv",chunksize=200000,
                          usecols=["trial_index","image_index","clean_class","injected_class","evaluated"]):
        t,x=df.trial_index.to_numpy(),df.image_index.to_numpy()
        require(set(t)<=by_id.keys() and np.all((x>=0)&(x<10000)),"Unknown image or trial")
        pos=t*10000+x
        require(not seen[pos].any() and np.unique(pos).size==len(pos),"Duplicate image")
        seen[pos]=True
        mask=valid_mask[t]
        y=df.injected_class.to_numpy()
        require(np.all(df.clean_class.to_numpy()==clean_class[x]) and np.all(df.evaluated.to_numpy()[mask]==1)
                and np.all((y[mask]>=0)&(y[mask]<1000)&(y[mask]%1==0)), "Invalid valid-trial output")
        hits+=np.bincount(t[mask & (labels[x]==y)],minlength=100)
    require(all(seen.reshape(100,10000)[i].all() for i in valid),"Missing valid images")
    mean=statistics.mean([int(hits[i])/100 for i in valid]) if valid else None
    if ref:
        old=next(r for r in rows(PROJECT/f"artifacts/g8/rho10/fig/{name}_threeway_points.csv")
                 if r["mode"]=="dram_sram" and float(r["ber"])==ber)
        require(abs(mean-float(old["acc_pct"]))<=0.000051 and abs(mean-float(ref["top1_pct"]))<=0.00501
                and (len(valid),len(due),len(fatal))==tuple(int(ref[k]) for k in
                ("trials_averaged","due_trials","crash_trials")),f"Historical mismatch {name} {ber}")
    return dict(model=BASES[name] if original else MANIFEST[name]["display"],dram_ber=ber,l2_ber=10*ber,
                top1_pct=mean,valid=len(valid),due=len(due),crash=len(fatal),engine_sha256=s["engine_sha256"],
                surface_excludes=",".join(fm.WORKLOADS[workload].get("surface_excludes",[])),source=str(run))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-only",action="store_true")
    args=parser.parse_args()
    old=rows(PROJECT/"docs/G8_T4_RHO10_RESULTS.csv")
    results=[]
    for name in list(BASES)+([] if args.original_only else list(MANIFEST)):
        for i,ber in enumerate(g11.BERS,1):
            ref=None
            if name in BASES:
                ref,=[r for r in old if r["mode"]=="dram_sram" and r["model"]==BASES[name] and float(r["ber"])==ber]
                run=PROJECT/ref["run_dir"]
            else:
                run,=[p.parent for p in (ROOT/"formal"/name).glob(f"run_L{i}_*/summary.json")
                      if json.loads(p.read_text()).get("status")=="G5_CAMPAIGN_VERIFIED"]
            results.append(point(name,run,ber,ref))
        print("Audited",name,[round(r["top1_pct"],2) if r["top1_pct"] is not None else None
                              for r in results[-7:]],flush=True)
    out=ROOT/"reports"/("original_four_accuracy.csv" if args.original_only else "four_families_accuracy.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    main()
