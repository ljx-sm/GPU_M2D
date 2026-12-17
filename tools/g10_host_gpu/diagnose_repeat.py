#!/usr/bin/env python3
"""Independent no-fault/no-probe repeats; never changes the formal GPU runner."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

from capture import assert_idle
from common import (DEFAULT_ROOT, MODELS, PROJECT, atomic_json, library_environment,
                    logged, read_json, require, rows, sha)
from performance import runner_options, validated_runtime
from host import materialize_candidate

REPEAT_BLOCK = r'''
        if (!options.l2_probe_out.empty()) {
            // Diagnostic only: repeat without constructing or invoking any L2 prober.
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<Prediction> repeated;
                for (std::size_t image = 0; image < campaign_samples.size(); ++image) {
                    Prediction got{};
                    if (mode == 0) {
                        const auto outcome = run_campaign_image(
                            *context, binding_pointers, input_binding.index,
                            &campaign_input[image * input_binding.element_count],
                            input_binding.size_bytes, probability_binding.index,
                            class_binding.index, stream, options.class_count,
                            binding_pointers[input_binding.index], input_binding.size_bytes, {},
                            binding_pointers[probability_binding.index], probability_binding.size_bytes, {},
                            binding_pointers[class_binding.index], class_binding.size_bytes, {});
                        got = Prediction{outcome.probability, outcome.class_index};
                    } else {
                        check_cuda(cudaMemcpyAsync(binding_pointers[input_binding.index],
                            &campaign_input[image * input_binding.element_count], input_binding.size_bytes,
                            cudaMemcpyHostToDevice, stream.get()), "diagnostic input");
                        if (!enqueue_inference(*context, binding_pointers, stream.get())) {
                            throw std::runtime_error("diagnostic enqueue returned false");
                        }
                        check_cuda(cudaMemcpyAsync(&got.probability,
                            binding_pointers[probability_binding.index], sizeof(got.probability),
                            cudaMemcpyDeviceToHost, stream.get()), "diagnostic probability");
                        check_cuda(cudaMemcpyAsync(&got.class_index,
                            binding_pointers[class_binding.index], sizeof(got.class_index),
                            cudaMemcpyDeviceToHost, stream.get()), "diagnostic class");
                        check_cuda(cudaStreamSynchronize(stream.get()), "diagnostic synchronize");
                    }
                    repeated.push_back(got);
                }
                write_g5_clean_pass(options.output_prefix +
                    (mode == 0 ? "_repeat_sync.csv" : "_repeat_async.csv"), campaign_samples, repeated);
            }
            return 0;
        }
'''


def build(directory: Path, original_runner: str) -> Path:
    source = PROJECT / "apps/resnet50_int8_g1_5.cpp"
    text = source.read_text()
    begin = text.index('        if (!options.l2_probe_out.empty()) {\n', text.index('observer.event("CLEAN_PASS_END")'))
    end = text.index('        Prediction injected;', begin)
    patched = text[:begin] + REPEAT_BLOCK + "\n" + text[end:]
    # All preprocessing code is the same source. Bind its cache key to the
    # unchanged preprocessing runner, so this diagnostic can reuse its checked
    # 5.6-GiB input cache instead of decoding the same images again.
    cache_identity = '''sha256_file(std::string(self_path, static_cast<std::size_t>(
                                                          self_length)),
                                 "runner binary")'''
    require(patched.count(cache_identity) == 1, "Diagnostic cache identity anchor changed")
    patched = patched.replace(cache_identity,
        'sha256_file(' + json.dumps(original_runner) + ', "original preprocessing runner")')
    cpp = directory / "repeat_diagnostic.cpp"
    cpp.write_text(patched)
    build_dir = Path(original_runner).resolve().parent
    flags = (build_dir / "CMakeFiles/gpu_m2d_resnet50_int8_g1_5.dir/flags.make").read_text()
    options = dict(line.split(" = ", 1) for line in flags.splitlines() if " = " in line)
    obj = directory / "repeat_diagnostic.o"
    command = ["/usr/bin/c++", *shlex.split(options["CXX_FLAGS"]),
               *shlex.split(options.get("CXX_DEFINES", "")),
               *shlex.split(options["CXX_INCLUDES"]), "-c", str(cpp), "-o", str(obj)]
    require(logged(command, directory / "compile.log") == 0, "Diagnostic compile failed")
    link = shlex.split((build_dir / "CMakeFiles/gpu_m2d_resnet50_int8_g1_5.dir/link.txt").read_text())
    binary = directory / "repeat_diagnostic"
    link = [str(obj) if part.endswith("/apps/resnet50_int8_g1_5.cpp.o") else part for part in link]
    link[link.index("-o") + 1] = str(binary)
    with (directory / "link.log").open("w") as log:
        code = subprocess.run(link, cwd=build_dir, env=library_environment(),
                              stdout=log, stderr=subprocess.STDOUT).returncode
    require(code == 0, "Diagnostic link failed")
    atomic_json(directory / "build.json", dict(parent_source_sha256=sha(source),
        diagnostic_source_sha256=sha(cpp), diagnostic_binary_sha256=sha(binary),
        cache_identity_runner=str(original_runner), cache_identity_runner_sha256=sha(Path(original_runner)),
        compile_defines=options.get("CXX_DEFINES", ""),
        formal_runner_modified=False, gpu_faults_injected=False, l2_prober_invoked=False))
    return binary


def diagnose(root: Path, model: str, level: str, index: int, device: int, runtime=None) -> tuple[Path, dict]:
    started = time.monotonic()
    asset = read_json(root / "assets.json")["models"][model]
    trial = root / "trials" / model / level / f"t{index:03d}"
    host = read_json(trial / "host.json")
    directory = trial / "repeat_diagnostic"
    result_path = directory / "diagnostic.json"
    if result_path.exists():
        result = read_json(result_path)
        require(result["candidate_sha256"] == host["candidate_sha256"], "Diagnostic Engine identity changed")
        for file, digest in result["evidence_sha256"].items():
            require(sha(Path(file)) == digest, "Diagnostic evidence changed")
        return result_path, result
    directory.mkdir(parents=True, exist_ok=True)
    candidate = Path(host["candidate"])
    require(sha(candidate) == host["candidate_sha256"], "Candidate Engine differs")
    original_runner, passthrough = runner_options(asset, runtime)
    binary = build(directory, original_runner)
    results = []
    for kind, engine in (("pristine", Path(asset["engine"])), ("host_candidate", candidate)):
        out = directory / kind
        out.mkdir(exist_ok=True)
        assert_idle(device)
        command = [str(binary), "--engine", str(engine), "--sample-csv", read_json(root / "assets.json")["samples"],
            "--output-prefix", str(out / "pass"), "--device", str(device),
            "--l2-probe-out", str(out / "unused_probe"), "--l2-probe-threshold", "440",
            *passthrough]
        require(logged(command, out / "console.log") == 0, f"Repeat diagnostic failed: {out}")
        baseline = rows(out / "pass_g5_clean_pass.csv")
        require(len(baseline) == 10000, "Diagnostic baseline is incomplete")
        if kind == "pristine":
            require(baseline == rows(Path(asset["golden_pass"])),
                    "Diagnostic preprocessing/predictions differ from the pristine reference")
        for mode in ("sync", "async"):
            path = out / f"pass_repeat_{mode}.csv"
            repeated = rows(path)
            require(len(repeated) == 10000, "Diagnostic repeat is incomplete")
            results.append(dict(engine=kind, mode=mode,
                different_classes=sum(a["clean_class"] != b["clean_class"] for a,b in zip(baseline,repeated)),
                different_probabilities=sum(a["clean_probability"] != b["clean_probability"] for a,b in zip(baseline,repeated))))
        print(json.dumps(results[-2:]), flush=True)
    pristine_stable = all(r["different_classes"] == r["different_probabilities"] == 0
                          for r in results if r["engine"] == "pristine")
    candidate_unstable = any(r["different_classes"] or r["different_probabilities"]
                             for r in results if r["engine"] == "host_candidate")
    evidence = [p for p in directory.rglob("*") if p.is_file() and p != result_path]
    result = dict(results=results,
        status="HOST_INSTABILITY_CONFIRMED" if pristine_stable and candidate_unstable else
               "NO_HOST_INSTABILITY_CONFIRMED",
        candidate_sha256=host["candidate_sha256"], original_sha256=asset["engine_sha256"],
        gpu_faults_injected=False, l2_prober_invoked=False,
        elapsed_seconds=time.monotonic() - started,
        evidence_sha256={str(p): sha(p) for p in evidence})
    atomic_json(result_path, result)
    return result_path, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--level", choices=[f"L{i}" for i in range(1, 8)], default="L7")
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = validated_runtime(root)
        asset = read_json(root / "assets.json")["models"][args.model]
        host = read_json(root / "trials" / args.model / args.level / f"t{args.trial_index:03d}/host.json")
        materialize_candidate(root, Path(asset["engine"]).read_bytes(), host)
        diagnose(root, args.model, args.level, args.trial_index, args.device, runtime=runtime)


if __name__ == "__main__":
    main()
