"""Disk-backed campaign data, preserving the existing samplers and checks.

The raw CUDA work CSV and stdout bytes remain authoritative. Python retains
one cache trial at a time; large logs are never decoded into one giant string.
"""
from __future__ import annotations
import csv
import gzip
import itertools
import json
from pathlib import Path

CACHE_NAMES = {"CACHE_FLIPPED", "CACHE_REMOVED"}
CACHE_PREFIXES = tuple(f"GPU_M2D_EVENT,event={n},".encode() for n in CACHE_NAMES)
BEGIN = b"GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index="
END = b"GPU_M2D_EVENT,event=TRIAL_END,trial_index="


def release_unused_dram_tail(segment):
    """Drop only RAM copies of never-executed work after verified teardown.

    The original full work files remain on disk. Existing restart rules
    already resample these slots with the next segment's unchanged seed.
    """
    if segment.get("fatal"):
        raise RuntimeError("cannot compact an unverified segment")
    consumed = segment["completed"] + (segment["crashed_trial"] is not None)
    del segment["campaign"][consumed:]


class FileLogText:
    def __init__(self, path, control_path=None, bounds=None, start=0, end=None, pending=b"", suffix=b""):
        self.path = Path(path)
        self.control_path = Path(control_path) if control_path else None
        self.bounds = bounds or {}
        self.start, self.end = start, end
        self.pending,self.suffix = pending,suffix

    def iter_lines(self):
        with self.path.open("rb") as f:
            f.seek(self.start)
            position = self.start
            while self.end is None or position < self.end:
                line = f.readline()
                if not line:
                    break
                position += len(line)
                yield line.decode("utf-8", errors="replace").rstrip("\r\n")
        if self.suffix:
            yield self.suffix.decode("utf-8",errors="replace").rstrip("\r\n")

    def splitlines(self):
        return self.iter_lines()

    def control_text(self):
        suffix = self.pending if not self.pending.startswith(CACHE_PREFIXES) else b""
        return FileLogText(self.control_path,suffix=suffix) if self.control_path else self

    def trial_text(self, trial):
        if trial not in self.bounds:
            raise RuntimeError(f"log has no TRIAL_BEGIN for trial {trial}")
        start, end = self.bounds[trial]
        return FileLogText(self.path, start=start, end=end)

    def __contains__(self, needle):
        # Failure signatures are plain ASCII and never reside in cache
        # event fields; the control journal retains every non-cache line.
        path = self.control_path or self.path
        pattern = needle.encode("utf-8")
        with path.open("rb") as f:
            tail = b""
            for chunk in iter(lambda: f.read(1 << 20), b""):
                data = tail + chunk
                if pattern in data:
                    return True
                tail = data[-len(pattern):] if pattern else b""
        return pattern in self.pending or pattern in self.suffix or not pattern


class JournaledOutput:
    """Full stdout on disk, bounded tail and trial offsets in memory."""
    def __init__(self, path):
        self.path = Path(path)
        self.control_path = self.path.with_name("harness_control.log")
        self.stream = self.path.open("wb", buffering=0)
        self.control = self.control_path.open("wb", buffering=0)
        self.size, self.line_offset = 0, 0
        self.pending = b""
        self.tail = b""
        self.bounds = {}
        self.current = None
        self.bracket_errors = []

    def _line(self, line):
        if not line.startswith(CACHE_PREFIXES):
            self.control.write(line)
        for prefix, beginning in ((BEGIN, True), (END, False)):
            if line.startswith(prefix):
                trial = int(line[len(prefix):].partition(b",")[0])
                if beginning:
                    if trial in self.bounds and len(self.bracket_errors) < 10:
                        self.bracket_errors.append(f"duplicate TRIAL_BEGIN {trial}")
                    self.bounds[trial] = [self.line_offset, None]
                    self.current = trial
                else:
                    if trial not in self.bounds:
                        if len(self.bracket_errors) < 10:
                            self.bracket_errors.append(f"TRIAL_END without begin {trial}")
                    else:
                        self.bounds[trial][1] = self.line_offset + len(line)
                    self.current = None
        if line.startswith(CACHE_PREFIXES):
            prefix = next(x for x in CACHE_PREFIXES if line.startswith(x))
            first = line[len(prefix):].partition(b",")[0]
            if first != f"trial_index={self.current}".encode() and len(self.bracket_errors) < 10:
                self.bracket_errors.append("cache event outside its declared trial bracket")
        self.line_offset += len(line)

    def extend(self, data):
        self.stream.write(data)
        self.size += len(data)
        self.tail = (self.tail + data)[-(128 << 10):]
        data = self.pending + data
        complete = data.split(b"\n")
        self.pending = complete.pop()
        for line in complete:
            self._line(line + b"\n")

    def __len__(self):
        return self.size

    def __getitem__(self, item):
        if not isinstance(item, slice):
            raise TypeError("stdout journal supports slices only")
        start, stop, step = item.indices(self.size)
        with self.path.open("rb") as f:
            f.seek(start)
            return f.read(max(0, stop-start))[::step]

    def splitlines(self):
        with self.path.open("rb") as f:
            yield from (line.rstrip(b"\r\n") for line in f)

    def endswith(self, value):
        return self.tail.endswith(value)

    def decode(self, *args, **kwargs):
        return FileLogText(self.path, self.control_path, {t:list(v) for t,v in self.bounds.items()},pending=self.pending)

    def close(self):
        if not self.stream.closed:
            if self.pending:
                self._line(self.pending)
                self.pending = b""
            self.stream.close()
            self.control.close()


class IndexedCacheWork:
    def __init__(self, path, offsets, fields):
        self.path, self.offsets, self.fields = Path(path), offsets, fields

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, trial):
        if not 0 <= trial < len(self):
            raise IndexError(trial)
        start, end = self.offsets[trial:trial+2]
        result = []
        with self.path.open("rb") as f:
            f.seek(start)
            while f.tell() < end:
                values = next(csv.reader([f.readline().decode("utf-8")]))
                row = dict(zip(self.fields, values))
                if len(values) != len(self.fields) or int(row["trial_index"]) != trial:
                    raise RuntimeError("indexed cache work has invalid row or trial identity")
                for key in ("trial_index","cache_index","byte_offset","bit_in_byte","start_image","last_image"):
                    row[key] = int(row[key])
                row["expected_gpu_va"] = int(row["expected_gpu_va"],16)
                result.append(row)
        return result

    @classmethod
    def existing(cls, path, trials, fields):
        starts = [None]*trials
        offset = 0
        last = -1
        with Path(path).open("rb") as f:
            for line in f:
                if line.strip() and not line.startswith((b"#",b"trial_index,")):
                    trial = int(line.partition(b",")[0])
                    if not 0 <= trial < trials or trial < last:
                        raise RuntimeError("cache CSV trial order invalid")
                    last = trial
                    if starts[trial] is None:
                        starts[trial] = offset
                offset += len(line)
        for i in range(trials-1,-1,-1):
            if starts[i] is None:
                starts[i] = starts[i+1] if i+1<trials else offset
        return cls(path,starts+[offset],fields)


def sample_cache_to_disk(model, rmap, classes, ber, trials, seed, live_bases, path):
    sampler = model.CacheSampler(rmap,classes)
    n = model.n_cache_for(rmap,ber)
    offsets = []
    with Path(path).open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(model.CACHE_WORK_FIELDS)
        for trial in range(trials):
            sites = model.sample_trial(sampler,n,trial,seed,live_bases)
            failures = model.verify_cache_work(rmap,classes,n,[sites])
            if failures:
                raise RuntimeError("cache sampling verification failed: "+"; ".join(failures[:10]))
            offsets.append(f.tell())
            for s in sites:
                writer.writerow([s["trial_index"],s["cache_index"],s["target_id"],s["allocation_id"],
                    s["byte_offset"],s["bit_in_byte"],f"{s['expected_gpu_va']:#x}",s["start_image"],s["last_image"],s["cache_class"]])
            del sites
        offsets.append(f.tell())
    index = Path(path).with_name("cache_work_index.json")
    index.write_text(json.dumps(dict(schema="gpu-m2d.cache-work-index.v1",trials=trials,
        n_cache=n,offsets=offsets))+"\n")
    return n,IndexedCacheWork(path,offsets,model.CACHE_WORK_FIELDS)


def iter_dict_rows(path, fields):
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise RuntimeError(f"unexpected CSV header: {path}")
        yield from reader


class OneTrial:
    def __init__(self, trial, sites):
        self.trial,self.sites = trial,sites
    def __len__(self):
        return self.trial+1
    def __getitem__(self, t):
        return self.sites if t==self.trial else []


def verify_cache_file(campaign, path, trial_rows, log, fields, verify_rows, verify_events, progress=None):
    """Use the existing per-site/lifetime/replay checks one trial at a time."""
    groups = itertools.groupby(iter_dict_rows(path,fields),lambda r:int(r["trial_index"]))
    current = next(groups,None)
    failures,removals,count = [],{},0
    for trow in sorted(trial_rows,key=lambda r:int(r["trial_index"])):
        t = int(trow["trial_index"])
        if current is not None and current[0] < t:
            raise RuntimeError("cache result trial order invalid or orphaned rows")
        got = list(current[1]) if current is not None and current[0]==t else []
        sites = campaign[t]
        failures.extend(verify_rows(OneTrial(t,sites),got,[trow]))
        if verify_events is not None:
            if log is None:
                raise RuntimeError("full cache verification requires the original event log")
            failures.extend(verify_events(log.trial_text(t),got))
        count += len(got)
        for row in got:
            removals[row["removal"]] = removals.get(row["removal"],0)+1
        del got,sites
        if current is not None and current[0]==t:
            current = next(groups,None)
        if progress:
            progress(t,count)
    if current is not None:
        raise RuntimeError("cache rows without a completed trial")
    return failures,dict(cache_rows=count,removal_counts=removals)
