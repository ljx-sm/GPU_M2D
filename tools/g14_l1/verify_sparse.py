"""Verify ordered sparse L1 deliveries against the immutable segment work."""
import json


def verify_sparse(work, lines, finished_trials):
    schedule = json.loads((work / "l1_schedule.json").read_text())
    planned = [(row["trial"], row["image"]) for row in schedule["sources"]
               if row["trial"] < finished_trials]
    evaluated = {}
    reports = []
    pending = None
    for line in lines:
        if line.startswith("GPU_M2D_EVENT,event=TRIAL_INJECTED_END,"):
            event = dict(field.split("=", 1) for field in line.split(",")[1:])
            trial = int(event["trial_index"])
            if trial < finished_trials:
                if trial in evaluated:
                    raise ValueError("duplicate inference-end record")
                evaluated[trial] = int(event["evaluated"])
            continue
        label, _, fields = line.partition(" ")
        if label not in ("M2D_L1_DELIVERY_BEGIN", "M2D_L1_REPLAY_VERIFIED"):
            continue
        values = dict(field.split("=", 1) for field in fields.split())
        if label == "M2D_L1_DELIVERY_BEGIN":
            pending_trial = int(values["trial"])
            if pending_trial >= finished_trials:
                break
            if pending is not None:
                raise ValueError("L1 attempt started before the prior delivery was verified")
            pending = (pending_trial, int(values["image"]))
        else:
            if pending is None:
                raise ValueError("L1 delivery had no matching start")
            reports.append((pending, int(values["changed_loads"])))
            pending = None
    if set(evaluated) != set(range(finished_trials)):
        raise ValueError("missing completed-trial inference counts")
    expected = [pair for pair in planned if pair[1] < evaluated[pair[0]]]
    if pending is not None or [pair for pair, _ in reports] != expected:
        raise ValueError("verified L1 source identities do not match the schedule")
    visible = sum(changed > 0 for _, changed in reports)
    return dict(source_bits_per_trial=schedule["source_bits"], ber=schedule["ber"],
                estimated_effective_bits=schedule["estimated_effective_bits"],
                scheduled_sources=len(planned), reached_sources=len(expected),
                visible_sources=visible, unreached_sources=len(planned) - len(expected),
                invisible_sources=len(expected) - visible,
                changed_loads=sum(changed for _, changed in reports))
