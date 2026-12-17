#!/usr/bin/env python3
"""Reuse verified rho=1 results; prepare/run missing rho=1/100 joint GPU trials."""
from __future__ import annotations
import argparse
import csv
import fcntl
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import protocol as p
from storage import compact_closed_level
import idle_resume


def reuse_record(ref, rho):
    if rho != 1:
        return None
    manifest = p.ROOT / "reuse_rho1.json"
    if not manifest.exists():
        return None
    records = [r for r in p.read(manifest)["records"] if r["model"] == ref["model"] and r["ber"] == ref["level"]["ber"]]
    assert len(records) <= 1
    if not records:
        return None
    record = records[0]
    assert p.sha(record["summary_path"]) == record["summary_sha256"]
    return record


def campaign(ref, rho, phase, trials, device, dry=False):
    if phase == "formal" and trials == 100 and (record := reuse_record(ref, rho)):
        print(f"REUSE rho={rho} {ref['label']} {ref['level']['level']}: {record['summary_path']}", flush=True)
        return Path(record["summary_path"])
    root = p.ROOT / f"rho{rho}" / phase / ref["model"]
    directories = list(root.glob(f"run_{ref['level']['level']}_gpu*"))
    resume = None
    if directories:
        assert len(directories) == 1, directories
        path = directories[0] / "summary.json"
        assert path.exists(), f"Incomplete attempt: {path.parent}; inspect before retrying"
        if phase == "formal" and idle_resume.eligible(p.read(path)):
            resume = path.parent
            print(f"RESUME reviewed idle-probe refusal: {resume}; retained slots will be reverified",flush=True)
        else:
            p.validate_result(path, ref, trials, rho, device)
            if phase == "formal":
                compact_closed_level(path.parent, p.atomic)
            print(f"SKIP verified rho={rho} {path}", flush=True)
            return path
    cmd = p.command(ref, root, rho, device, trials)
    if resume is not None:
        cmd.extend(["--resume-run",str(resume)])
    print(shlex.join(cmd), flush=True)
    if dry:
        return None
    # Create all campaign parents as the researcher before invoking the
    # root observer; its dispatcher only chowns the leaf output root.
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(p.ROOT).free
    if free < 40 * 2**30:
        raise RuntimeError(f"Only {free/2**30:.1f} GiB free; need 40 GiB before starting a level")
    logdir = p.ROOT / "driver_logs"
    logdir.mkdir(exist_ok=True)
    log = logdir / f"rho{rho}_{ref['model']}_{phase}_{ref['level']['level']}_{time.time_ns()}.log"
    print(f"START rho={rho} {phase} {ref['label']} {ref['level']['level']}; log={log}", flush=True)
    started = time.monotonic()
    with log.open("w") as out:
        process = subprocess.run(cmd, cwd=p.PROJECT, stdout=out, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Campaign exit={process.returncode}; inspect {log}")
    paths = list(root.glob(f"run_{ref['level']['level']}_gpu*/summary.json"))
    assert len(paths) == 1
    summary, _ = p.validate_result(paths[0], ref, trials, rho, device)
    if phase == "formal":
        compact_closed_level(paths[0].parent, p.atomic)
    print(f"PASS rho={rho} {ref['label']} {ref['level']['level']}: "
          f"{summary['trial_outcome_histogram']} crash={summary['process_fatal_count']} "
          f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    return paths[0]


def prepare(refs, models, rhos, device):
    p.audit_reuse(refs)
    budgets = []
    for rho in rhos:
        for model in models:
            rr = refs[model]
            for ref in rr:
                l = ref["level"]
                assert p.fm.cache_ber_for(l,rho) == rho*l["ber"]
                budgets.append(dict(model=ref["label"], rho=rho, level=l["level"],
                    dram_ber=l["ber"], sram_ber=rho*l["ber"], dram_bits=l["bits"],
                    sbu_events=l["s"], two_bit_events=l["d"], three_bit_events=l["t"],
                    reused=bool(reuse_record(ref,rho))))
            if all(reuse_record(ref,rho) for ref in rr):
                checks = []
                status = "HISTORICAL_FORMAL_RESULTS_REUSED"
            else:
                checks = [campaign(rr[i],rho,"checkpoints",1,device) for i in (0,-1)]
                status = "READY_FOR_FORMAL"
            p.atomic(p.ROOT/f"rho{rho}"/"readiness"/f"{model}.json", dict(status=status,
                model=model, rho=rho, device=device, checkpoints=list(map(str,checks)),
                fingerprints=p.fingerprints(refs)))
            print(f"{status} rho={rho} {p.MODELS[model]}", flush=True)
    with (p.ROOT/"fault_budgets.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(budgets[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(budgets)


def model_groups(refs, models, defer_deit_high_levels=False):
    if not defer_deit_high_levels:
        return [(m,refs[m]) for m in models]
    deit,vit='deit_small_patch16_224','vit_base_patch16_224'
    assert deit in models and vit in models and models.index(deit)<models.index(vit)
    groups=[]
    for model in models:
        groups.append((model,refs[model][:5] if model==deit else refs[model]))
        if model==vit:
            groups.append((deit,refs[deit][5:]))
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--formal-only",action="store_true")
    mode.add_argument("--status",action="store_true")
    mode.add_argument("--bounded-checks-only",action="store_true",
                      help="one new highest-BER diagnostic per model, outside formal trials")
    parser.add_argument("--models",nargs="+",choices=p.MODELS,default=list(p.MODELS))
    parser.add_argument("--rhos",nargs="+",type=int,choices=(1,100),default=[1,100])
    parser.add_argument("--device",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--defer-deit-high-levels",action="store_true",
                        help="formal order: DeiT through L5, ViT all levels, then DeiT L6/L7")
    args=parser.parse_args()
    p.ROOT.mkdir(parents=True,exist_ok=True)
    lock=(p.ROOT/"run.lock").open("a")
    if not args.status:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit("Another rho driver holds the run lock")
    refs=p.references()
    if args.bounded_checks_only:
        for model in args.models:
            campaign(refs[model][-1],100,"bounded_checkpoints",1,args.device,args.dry_run)
        return
    if args.prepare_only:
        assert not args.dry_run
        prepare(refs,args.models,args.rhos,args.device)
        return
    if args.defer_deit_high_levels:
        assert args.formal_only,"Deferred scheduling is for formal execution only"
    for rho in args.rhos:
        for model,rr in model_groups(refs,args.models,args.defer_deit_high_levels):
            if args.status:
                reused=sum(reuse_record(ref,rho) is not None for ref in rr)
                summaries=[p.read(path) for path in (p.ROOT/f"rho{rho}"/"formal"/model).glob("run_*/summary.json")]
                done=[s for s in summaries if s["status"]=="G5_CAMPAIGN_VERIFIED"]
                print(f"rho={rho} {p.MODELS[model]}: reused={reused}/7; new verified={len(done)}/7; "
                      f"resolved={100*reused+sum(s['trials_completed']+s['process_fatal_count'] for s in done)}/700")
                continue
            if not args.dry_run:
                ready=p.read(p.ROOT/f"rho{rho}"/"readiness"/f"{model}.json")
                assert ready["device"]==args.device and ready["rho"]==rho
                assert ready["fingerprints"]==p.fingerprints(refs),"Prepared code or asset changed"
            for ref in rr:
                campaign(ref,rho,"formal",100,args.device,args.dry_run)


if __name__=="__main__":
    main()
