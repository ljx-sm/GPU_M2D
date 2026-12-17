"""Reuse the Fig. 9 protocol for the additional scales on GPU 0.

--plan is offline and does not register workloads. --bootstrap-only measures
allocation identities, without any flips. Injection is a separate invocation.
"""
import argparse
import fcntl
import csv
import json
from pathlib import Path
import sys
from report import audit, require
from clean import MANIFEST, ROOT, MODELS, HERE, g11, splits, sha

# Bind the original G11 helpers to this campaign in this interpreter only.
# G5 accepts the existing g11_imagenet1k_* scale namespace.
g11.ROOT = ROOT
g11.MODELS_ROOT = MODELS
g11.MODELS = {k: (s["display"], s["checkpoint"]) for k, s in MANIFEST.items()}
import protocol as p
import run as driver

MOBILE = "mobilenetv3_large_150d"
# The host moved from the frozen 6.8.0-136 kernel to 6.8.0-149. This contract
# came from tools/g14_l1/derive_g2_contract.py: same driver source, identical
# probe instructions and relocations, loaded module build IDs verified.
CONTRACT = ROOT / "pte_contract_6.8.0-149-generic.json"
_command = driver.command


def contract_command(*args, **kwargs):
    return _command(*args, **kwargs) + ["--contract", str(CONTRACT)]


driver.command = contract_command

# User decision 2026-12-16: B4's 303,104-byte execution-context control pool
# caused nearly every crash (13-17 % fatal per L2 flip), so it is held out of
# the surface as MobileNetV3-L's control pools were in G7. The frozen R and
# levels then follow the scoped surface; other models keep the full surface.
SURFACE_EXCLUDES = {"efficientnet_b4": ["trt-internal-5"]}
_freeze, _add_classes = p.freeze, p.add_classes


def active_sizes(bootstrap_path):
    with (Path(bootstrap_path).parent / "g1_5_allocations.csv").open() as handle:
        return {r["allocation_id"]: int(r["size_bytes"]) for r in csv.DictReader(handle)
                if r["active_at_injection"] == "1"}


def scoped_freeze(model, bootstrap_path):
    excludes = SURFACE_EXCLUDES.get(model)
    if not excludes:
        return _freeze(model, bootstrap_path)
    fm = p.fault_model()
    old = p.read(ROOT / "original_workloads.json")
    require(json.loads(json.dumps({k: fm.WORKLOADS[k] for k in old})) == old, "Historical workloads changed")
    boot = p.read(bootstrap_path)
    _, build, _ = p.baseline(model)
    sizes = active_sizes(bootstrap_path)
    require(boot["schema_version"] == "gpu-m2d.g5.bootstrap.v1" and boot["workload"] == g11.workload(model)
            and boot["engine_sha256"] == build["engine_sha256"] and sum(sizes.values()) == boot["resident_bytes"]
            and set(excludes) <= set(sizes), f"{model}: bootstrap does not match the scoped surface")
    p.validate_golden(model, Path(bootstrap_path).parent)
    nominal = boot["resident_bytes"] - sum(sizes[a] for a in excludes)
    levels = []
    for i, ber in enumerate(g11.BERS, 1):
        bits = round(ber * nominal * 8)
        comp = fm.resolve_composition(bits, exhaustive_limit=10**9)
        require(comp == fm.resolve_composition(bits), "Composition solvers disagree")
        levels.append(dict(level=f"L{i}", ber=ber, bits=bits, s=comp[0], d=comp[1], t=comp[2]))
    scoped = dict(resident_bytes_nominal=nominal, levels=levels, surface_excludes=excludes,
                  full_injection_surface=False)
    specs = p.read(p.SPEC)
    entry = specs[g11.workload(model)]
    require(entry["engine_sha256"] == build["engine_sha256"], "Changed engine")
    if entry.get("surface_excludes") != excludes:
        # One-time migration from the earlier full-surface freeze; its runs
        # were moved to artifacts/g15_scale/superseded/ first.
        entry.update(scoped)
        if entry.get("cache_alloc_classes"):
            entry["cache_alloc_classes"] = {k: [a for a in v if a not in excludes]
                                            for k, v in entry["cache_alloc_classes"].items()}
        p.atomic(p.SPEC, specs)
    require(all(entry[k] == v for k, v in scoped.items()), "Refusing to change the frozen scoped workload")
    p.fault_model().assert_frozen_levels(g11.workload(model))


def scoped_add_classes(model, bootstrap_path):
    excludes = SURFACE_EXCLUDES.get(model)
    if not excludes:
        return _add_classes(model, bootstrap_path)
    sys.path.insert(0, str(g11.PROJECT / "tools/g8_cache"))
    import derive_alloc_classes as dac
    data = dac.collect(ROOT / "evidence" / model)
    key = g11.workload(model)
    if key not in data["evidence"]:
        raise p.MissingAllocationEvidence(f"No VERIFIED DRAM-only restore evidence: {model}")
    classes = dac.classify(data["evidence"][key], data["labels"][key])
    classes = {k: sorted(a for a in v if a.startswith("trt-internal-") and a not in excludes)
               for k, v in classes.items()}
    internal = {a for a in active_sizes(bootstrap_path) if a.startswith("trt-internal-")} - set(excludes)
    missing = internal - set(classes["read_only"]) - set(classes["engine_written"])
    if missing:
        raise p.MissingAllocationEvidence(f"No restore evidence for {model}: {sorted(missing)}")
    specs = p.read(p.SPEC)
    entry = specs[key]
    if entry.get("cache_alloc_classes") is None:
        entry["cache_alloc_classes"] = classes
        entry["cache_class_evidence"] = data["runs"][key]
        p.atomic(p.SPEC, specs)
    require(entry["cache_alloc_classes"] == classes, "Refusing to change frozen lifetime classes")
    p.atomic(ROOT / "validation" / f"{model}_allocation_classes.json", dict(
        model=model, classes=classes, runs=data["runs"][key], surface_excludes=excludes,
        evidence={a: dict(c) for a, c in data["evidence"][key].items()},
        all_internal_allocations_classified=True))


p.freeze, p.add_classes = scoped_freeze, scoped_add_classes


def plan():
    prev = p.read(g11.PROJECT / "artifacts/g11_scale/protocol_manifest.json")
    require(list(g11.BERS) == prev["dram_bers"] and prev["rho"] == 10 and prev["seed"] == 7
            and prev["images_per_completed_trial"] == 10000 and prev["trials_per_level"] == 100,
            "Historical protocol changed")
    return dict(scope=prev["scope"], seed=7, rho=10, device=0, trials_per_level=100,
                images_per_completed_trial=10000, formal_trials_total=100*len(g11.BERS)*len(MANIFEST),
                accuracy="Mean Top-1 over valid 10000-image trials. Exclude DUE and crashes.",
                evaluation_manifest_sha256=sha(g11.EVAL_CSV), calibration_manifest_sha256=sha(g11.CALIB_CSV),
                dram_bers=list(g11.BERS), cache_bers=[10*b for b in g11.BERS],
                models=[dict(model=m, workload=g11.workload(m), **s) for m,s in MANIFEST.items()])


def register(names):
    specs = p.read(p.SPEC)
    original = ROOT / "original_workloads.json"
    full = p.fault_model().WORKLOADS
    if not original.exists():
        require(not any(g11.workload(m) in specs for m in MANIFEST), "Missing historical snapshot")
        p.atomic(original, full)
    before = p.read(original)
    import json
    require(before == json.loads(json.dumps({k: full[k] for k in before})), "Historical workload changed")
    for name in names:
        specs.setdefault(g11.workload(name), dict(resident_bytes_nominal=0, levels=[]))
    if specs != p.read(p.SPEC):
        p.atomic(p.SPEC, specs)


def bootstrap(name):
    path = p.bootstrap(name)
    if not path:
        driver.launch(driver.command(name, ROOT/"bootstrap"/name, 0), name + "_bootstrap")
        path = p.bootstrap(name)
    require(path and p.read(path)["device"] == 0, "Missing GPU 0 allocation measurement")
    p.validate_golden(name, path.parent)
    if name == MOBILE:
        prior = (g11.PROJECT / "artifacts/g7/campaign/run_bootstrap_gpu0_1790566515139607618/bootstrap.json")
        p.atomic(ROOT/"validation"/"mobile_surface.json", dict(
            original=layout(prior), extension=layout(path),
            comparison="Historical control exclusions apply only to the original engine. "
                       "Use full Fig. 9 scope for the new engine and inspect diagnostic outcomes."))
    print("Measured", name, path, flush=True)
    return path


def layout(path):
    data = p.read(path)
    raw = path.parent/"g1_5_allocations.csv"
    require(sha(raw) == data["snapshot_manifest"]["inputs"]["allocations_sha256"], "Changed allocation list")
    with raw.open() as handle:
        rows = [dict(allocation=r["allocation_id"], phase=r["allocation_phase"], size=int(r["size_bytes"]))
                for r in csv.DictReader(handle) if r["active_at_injection"] == "1"]
    require(sum(r["size"] for r in rows) == data["resident_bytes"], "Allocation sizes do not reconcile")
    spec = p.fault_model().WORKLOADS[data["workload"]]
    return dict(bootstrap_sha256=sha(path), engine_sha256=data["engine_sha256"],
                allocations=rows, exclusions=list(spec.get("surface_excludes", ())))


def identity(name):
    return dict(g11=p.fingerprints(name), contract=sha(CONTRACT), extension={f:sha(HERE/f) for f in
                ("campaign.py", "weights.json", "report.py", "clean.py", "fetch.py")})


def run(args):
    splits()
    manifest = plan()
    p.atomic(ROOT / "protocol_manifest.json", manifest)
    if args.plan:
        print("GPU 0, DRAM + L2, rho=10, seed 7,",manifest["formal_trials_total"],"formal trials")
        for model in manifest["models"]:
            print(model["display"], model["workload"], "7 x 100")
        return
    if not __debug__:
        raise RuntimeError("G11 validation requires Python assertions")
    require(len(set(args.models)) == len(args.models), "Repeated model")
    with (ROOT/"run.lock").open("a") as lock, (ROOT/"clean.lock").open("a") as clean_lock:
        for fd in (lock, clean_lock):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in args.models:
            audit(name)
            p.baseline(name)
        if args.bootstrap_only:
            register(args.models)
            for name in args.models:
                bootstrap(name)
            return
        for name in args.models:
            require(p.bootstrap(name), f"{name}: bootstrap required before injection")
            if name == MOBILE:
                scope = p.read(ROOT/"validation"/"mobile_surface.json")
                require(scope["extension"] == layout(p.bootstrap(name)) and not scope["extension"]["exclusions"],
                        "MobileNet allocation evidence differs from measured Fig. 9 surface")
        for name in args.models:
            ready = ROOT/"readiness"/(name+".json")
            if args.prepare_only:
                driver.prepare(name, 0)
                p.atomic(ready, dict(status="READY_FOR_FORMAL", device=0, model=name,
                                     fingerprints=identity(name)))
            else:
                data = p.read(ready)
                require(data["status"] == "READY_FOR_FORMAL" and data["device"] == 0
                        and data["fingerprints"] == identity(name), "Readiness fingerprints changed")
                for i in range(1,8):
                    driver.campaign(name,"formal",f"L{i}",100,0,dry=args.dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("plan","bootstrap-only","prepare-only","formal-only"):
        mode.add_argument("--"+option,action="store_true")
    parser.add_argument("--models",nargs="+",choices=list(MANIFEST),default=list(MANIFEST))
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if args.dry_run and not args.formal_only:
        parser.error("--dry-run applies only to formal commands")
    run(args)
