"""Explicit user-selected execution scope and unexecuted cancellations."""
from common import MODELS, read_json, require


def active_models(root):
    path = root / "watchdog/execution_scope.json"
    if not path.exists():
        return list(MODELS)
    scope = read_json(path)
    models = scope.get("active_models", [])
    require(scope.get("user_authorized") is True and bool(models) and
            len(models) == len(set(models)) and all(m in MODELS for m in models), "Invalid execution scope")
    return models


def cancelled_identities(root):
    path = root / "cancellations.json"
    if not path.exists():
        return set()
    data = read_json(path)
    require(data.get("user_authorized") is True, "Cancellations require explicit user authorization")
    result = set()
    for r in data["identities"]:
        key = (r["model"], r["level"], r["trial_index"])
        require(key[0] in MODELS and key[1] in {f"L{i}" for i in range(1, 8)} and
                type(key[2]) is int and 0 <= key[2] < 100 and key not in result,
                "Invalid or duplicate cancelled identity")
        result.add(key)
    return result
