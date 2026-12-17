"""Remove completed, unregistered VA epochs from the G14 ledger inputs."""
from collections import defaultdict


def retired_epoch_rows(rows, allocated):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if row["map_base"]:
            key = (row["tgid"], row["address_space_id"], row["map_base"], row["map_length"])
            groups[key].append(index)
    intervals = [(int(event["base_va"], 16), int(event["size_bytes"]),
                  int(event["monotonic_ns"])) for event in allocated]
    retired = set()
    skipped = []
    for key, members in groups.items():
        maps = [rows[i] for i in members if rows[i]["event_type"] == "MAP_RETURN"]
        frees = [rows[i] for i in members if rows[i]["event_type"] == "FREE_RETURN"]
        if len(maps) != 1 or len(frees) != 1 or int(maps[0]["status"]) or int(frees[0]["status"]):
            continue
        mapped, freed = (int(row["timestamp_ns"]) for row in (maps[0], frees[0]))
        if mapped >= freed:
            continue
        base, end = int(key[2], 16), int(key[2], 16) + int(key[3])
        relevant = [(lo, lo + size, at) for lo, size, at in intervals
                    if lo < end and base < lo + size]
        if any(mapped <= at <= freed for _, _, at in relevant):
            continue
        reused = any(base <= lo and hi <= end and freed < at for lo, hi, at in relevant)
        if not reused or any(int(rows[i]["timestamp_ns"]) > freed for i in members):
            continue
        # A shorter replacement has a different key. The existing ledger
        # still requires its own complete, valid PTEs and teardown event.
        retired.update(members)
        skipped.append(dict(map_base=key[2], map_length=key[3], mapped_at_ns=mapped,
                            unmapped_at_ns=freed, excluded_event_count=len(members)))
    return [row for index, row in enumerate(rows) if index not in retired], skipped
