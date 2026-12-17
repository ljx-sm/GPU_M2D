"""Archive large closed-level cache artifacts; keep accuracy CSVs directly readable."""
import collections
from pathlib import Path
import artifact_compression as ac


def compact_closed_level(run, atomic):
    manifest = run / "compression_manifest.json"
    if manifest.exists():
        return
    groups = collections.defaultdict(list)
    for name in ("harness.log", "cache_work.csv", "g1_5_g8_cache_site_result.csv"):
        for path in run.rglob(name):
            if path.is_file():
                st = path.stat()
                groups[(st.st_dev, st.st_ino)].append(path)
    records = []
    for paths in groups.values():
        paths.sort()
        record = ac.compress_losslessly(paths[0])
        archive = Path(record["archive_path"]).resolve()
        for path in paths[1:]:
            alias = path.with_name(path.name + ".gz")
            if alias.exists():
                with ac.gzip.open(alias, "rb") as source:
                    assert ac.digest_stream(source) == record["original_sha256"]
            else:
                alias.symlink_to(archive)
            path.unlink()
        record["original_hardlink_paths"] = list(map(str, paths))
        records.append(record)
    atomic(manifest, dict(status="PASS", lossless=True, records=records,
        original_unique_bytes=sum(r["original_bytes"] for r in records),
        archived_unique_bytes=sum(r["archive_bytes"] for r in records),
        accuracy_trial_clean_site_csvs_unchanged=True))
