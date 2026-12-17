"""Keep in-flight GPU evidence in durable staging until verified publication."""
import os
from pathlib import Path
import shutil
import time

from common import atomic_json, require, sha

RESULT_RESERVE = 32 << 30


def wait_for_space(path: Path, minimum: int = RESULT_RESERVE) -> None:
    probe = path.resolve()
    while not probe.exists():
        probe = probe.parent
    while shutil.disk_usage(probe).free < minimum:
        free = shutil.disk_usage(probe).free
        print(f"G10_STORAGE_WAIT path={probe} free_gib={free / 2**30:.2f} "
              f"required_gib={minimum / 2**30:.2f}; keeping the same trial/seed", flush=True)
        time.sleep(30)


def spool_target(root: Path, gpu_root: Path) -> Path:
    relative = gpu_root.relative_to(root)
    require(relative.parts[0] == "trials" and relative.parts[-1] == "gpu",
            "Only a trial's GPU outputs may be spooled")
    # /tmp is cleared at boot. Unlike derived image/candidate caches, raw GPU
    # measurements must survive a reboot even before result.json is published.
    return root / "gpu_spool" / relative


def prepare_gpu_output(root: Path, gpu_root: Path) -> None:
    target = spool_target(root, gpu_root)
    if gpu_root.is_symlink():
        require(gpu_root.resolve() == target, "Unexpected GPU output link")
        require(target.exists(), "In-flight GPU scratch was removed; preserve the attempt for inspection")
        return
    if gpu_root.exists():
        return  # Existing evidence keeps its original physical directory.
    wait_for_space(root)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    gpu_root.parent.mkdir(parents=True, exist_ok=True)
    gpu_root.symlink_to(target, target_is_directory=True)
    atomic_json(gpu_root.parent / "gpu_storage.json", dict(status="IN_FLIGHT_ON_DURABLE_STORAGE",
        logical_directory=str(gpu_root), scratch_directory=str(target),
        reboot_durable=True))


def commit_gpu_output(root: Path, gpu_root: Path) -> None:
    """Hash-verify a closed attempt before promoting its original logical path."""
    if not gpu_root.is_symlink():
        return
    target = spool_target(root, gpu_root)
    require(gpu_root.resolve() == target and target.is_dir(), "GPU spool identity changed")
    files = sorted(path for path in target.rglob("*") if path.is_file())
    require(all(not path.is_symlink() for path in target.rglob("*")), "Unexpected link inside GPU spool")
    # G5 already hard-links the single-segment log/CSVs into the merged
    # view. Preserve those links instead of doubling their physical storage.
    unique = {(path.stat().st_dev, path.stat().st_ino): path.stat().st_size for path in files}
    size = sum(unique.values())
    wait_for_space(root, RESULT_RESERVE + size)
    stage = gpu_root.with_name("gpu.commit_pending")
    stage.mkdir(exist_ok=True)
    digests = {}
    linked = {}
    for source in files:
        relative = source.relative_to(target)
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(source)
        inode = (source.stat().st_dev, source.stat().st_ino)
        if inode in linked:
            destination.unlink(missing_ok=True)
            os.link(linked[inode], destination)
        else:
            while True:
                try:
                    shutil.copy2(source, destination)
                    break
                except OSError as error:
                    if error.errno != 28:
                        raise
                    wait_for_space(root, RESULT_RESERVE + size)
            linked[inode] = destination
        require(sha(destination) == digest, f"GPU evidence copy changed: {relative}")
        digests[str(relative)] = digest
    require({str(path.relative_to(stage)) for path in stage.rglob("*") if path.is_file()} == set(digests),
            "Unexpected files in interrupted GPU commit")
    # No GPU process is running at this point. If interrupted in this tiny
    # gap, prepare_gpu_output reconnects the untouched scratch directory.
    gpu_root.unlink()
    try:
        stage.rename(gpu_root)
    except BaseException:
        gpu_root.symlink_to(target, target_is_directory=True)
        raise
    atomic_json(gpu_root.parent / "gpu_storage.json", dict(status="COMMITTED_TO_PROJECT",
        logical_directory=str(gpu_root), scratch_directory=str(target),
        bytes=size, file_sha256=digests, full_byte_identity_verified=True))
    # This is the second, verified copy of files now present at their original
    # project path. Removing it does not discard any scientific evidence.
    try:
        shutil.rmtree(target)
    except PermissionError as error:
        # Publication already succeeded. A root-owned diagnostic directory
        # must not turn a verified measurement into another failed attempt.
        atomic_json(gpu_root.parent / "scratch_cleanup.json", dict(
            status="DEFERRED_PERMISSION_CLEANUP", scratch_directory=str(target),
            error=str(error), scientific_evidence_committed=True))

