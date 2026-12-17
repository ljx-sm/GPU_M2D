"""Derive an opt-in G2 contract when the installed probe ABIs match the frozen build."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess


def command(*args):
    return subprocess.check_output(args, text=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def insist(condition, message):
    if not condition:
        raise RuntimeError(message)


def probe_code(module, symbol, symbols):
    lines = [line.split() for line in symbols if line.split()[-1:] == [symbol]]
    insist(len(lines) == 1 and len(lines[0]) == 4, f"invalid function symbol {symbol}")
    first, size = (int(value, 16) for value in lines[0][:2])
    insist(size > 0, f"zero-length probe symbol {symbol}")
    result = command("objdump", "-dr", "-j", ".text", f"--start-address={first}",
                     f"--stop-address={first + size}", str(module))
    body = result.split("Disassembly of section .text:", 1)[1]
    insist(f"<{symbol}>:" in body, f"missing disassembly for {symbol}")
    return body.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    original = project / "tools/g2_observer/pte_contract.json"
    data = json.loads(original.read_text())
    release = platform.release()
    insist(release != data["kernel_release"], "current kernel already matches frozen contract")
    insist(data["architecture"] == platform.machine(), "architecture changed")
    for source, fingerprint in data["source_hashes"].items():
        insist(sha(Path(source)) == fingerprint, f"source changed: {source}")
    module_evidence = {}
    for name in ("nvidia", "nvidia_uvm"):
        old = Path(data[f"{name}_module_path"])
        current = Path(command("modinfo", "-n", name).strip())
        insist(sha(old) == data[f"{name}_module_sha256"], f"frozen module mismatch: {name}")
        for module in (old, current):
            insist(command("modinfo", "-F", "version", str(module)).strip() == data["driver_version"],
                   f"source tag changed: {module}")
        srcversion = command("modinfo", "-F", "srcversion", str(old)).strip()
        insist(srcversion and srcversion == command("modinfo", "-F", "srcversion", str(current)).strip(),
               f"module source fingerprints differ: {name}")
        vermagic = command("modinfo", "-F", "vermagic", str(current)).split()[0]
        insist(vermagic == release, f"vermagic differs from running kernel: {current}")
        build_id = re.search(r"Build ID: ([0-9a-f]+)", command("readelf", "-n", str(current)))
        loaded_note = (Path("/sys/module") / name / "notes/.note.gnu.build-id").read_bytes()
        insist(build_id and loaded_note[16:].hex() == build_id.group(1),
               f"running module build ID differs from installed module: {name}")
        old_symbols = command("nm", "-S", "--defined-only", str(old)).splitlines()
        new_symbols = command("nm", "-S", "--defined-only", str(current)).splitlines()
        compared = {}
        for probe in data["probe_symbols"]:
            if probe["module"] == name:
                symbol = probe["name"]
                a = probe_code(old, symbol, old_symbols)
                b = probe_code(current, symbol, new_symbols)
                insist(a == b, f"probe instruction bytes or relocations changed: {symbol}")
                compared[symbol] = hashlib.sha256(b).hexdigest()
        insist(bool(compared), f"no reviewed probes for module {name}")
        module_evidence[name] = {"srcversion": srcversion, "loaded_build_id": build_id.group(1),
                                 "probe_disassembly_sha256": compared}
        data[f"{name}_module_path"] = str(current)
        data[f"{name}_module_sha256"] = sha(current)
    data["kernel_release"] = release
    data["provenance"]["kernel_revalidation"] = {
        "derived_from": str(original), "original_sha256": sha(original),
        "checked_modules": module_evidence,
    }
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
