"""Small, dependency-free ML residual model; never a correctness/safety oracle.

Ridge regression predicts log(measured / analytical). Group-disjoint training,
calibration, and final evaluation prevent repeated measurements from leaking.
The split-conformal interval is conditional on exchangeable in-domain groups;
it is withdrawn for OOD input, environment drift, or weak held-out performance.
"""
from __future__ import annotations
import hashlib
import math
import statistics
from .io import InputError, digest
from .ir import fields, name, number, integer

FEATURES = ("predicted", "total_work", "total_transfer_bytes", "operation_count")


def environment_key(item):
    return digest({"environment": item["environment"], "profile_hash": item["profile_hash"], "unit": item["unit"]})


def vector(item):
    return [math.log1p(number(item[k], k, positive=(k in ("predicted", "operation_count")))) for k in FEATURES]


def _solve(matrix, target):
    """Pivoted Gaussian elimination; only tiny ridge systems (<=5 dimensions)."""
    n = len(target)
    a = [list(row) + [target[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise InputError("singular calibration system")
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        a[col] = [x / divisor for x in a[col]]
        for row in range(n):
            if row != col:
                factor = a[row][col]
                a[row] = [x - factor * y for x, y in zip(a[row], a[col])]
    return [row[-1] for row in a]


def _estimate(model, item):
    x = vector(item)
    z = [1.0] + [(a - b) / c for a, b, c in zip(x, model["means"], model["scales"])]
    log_ratio = sum(a * b for a, b in zip(z, model["coefficients"]))
    # Bound catastrophic extrapolation even before the explicit OOD check.
    return item["predicted"] * math.exp(max(-math.log(10), min(math.log(10), log_ratio)))


def fit(records, *, allow_synthetic=False, coverage=0.9, ridge=1.0):
    number(coverage, "coverage", positive=True)
    if not 0.5 <= coverage < 1:
        raise InputError("coverage must be in [0.5, 1)")
    number(ridge, "ridge", positive=True)
    if not isinstance(records, list) or not 30 <= len(records) <= 100000:
        raise InputError("need 30..100000 records with at least 30 independent groups")
    ids, sources, environments, groups, program_groups = set(), set(), set(), {}, {}
    for row in records:
        fields(row, ("id", "group", "program_hash", "profile_hash", "environment", "unit", "predicted",
                     "total_work", "total_transfer_bytes", "operation_count", "measured", "source"), where="measurement")
        identifier = name(row["id"], "measurement id")
        group = name(row["group"], "group")
        if identifier in ids:
            raise InputError("duplicate measurement id")
        ids.add(identifier)
        name(row["program_hash"], "program_hash")
        name(row["profile_hash"], "profile_hash")
        if not isinstance(row["environment"], dict) or not row["environment"]:
            raise InputError("measurement environment must be nonempty")
        for key, value in row["environment"].items():
            name(key, "environment key")
            name(value, "environment value")
        required_env = {"device", "compiler", "sdk", "firmware", "scope", "clock_policy"}
        if not required_env <= row["environment"].keys():
            raise InputError("measurement environment lacks execution scope/version/clock identifiers")
        if row["unit"] not in ("ns", "cycles"):
            raise InputError("invalid measurement unit")
        vector(row)
        number(row["measured"], "measured", positive=True)
        if row["source"] not in ("hardware", "synthetic"):
            raise InputError("prediction/compiler estimates are NOT ground-truth labels")
        sources.add(row["source"])
        environments.add(environment_key(row))
        if row["program_hash"] in program_groups and program_groups[row["program_hash"]] != group:
            raise InputError("same program is assigned to different groups: leakage")
        program_groups[row["program_hash"]] = group
        groups.setdefault(group, []).append(row)
    if len(sources) != 1 or len(environments) != 1:
        raise InputError("do not mix sources, units, environments, or profiles in one calibration model")
    if sources == {"synthetic"} and not allow_synthetic:
        raise InputError("synthetic labels require allow_synthetic=True; not NPU calibration")
    if len(groups) < 30:
        raise InputError("need at least 30 independent groups, not 30 repetitions")
    ordered = sorted(groups, key=lambda g: hashlib.sha256(("tplmachine-v1:" + g).encode()).hexdigest())
    ncal = max(math.ceil(1 / (1 - coverage)) - 1, math.ceil(0.2 * len(ordered)))
    ntest = max(5, math.ceil(0.2 * len(ordered)))
    ntrain = len(ordered) - ncal - ntest
    if ntrain < 8:
        raise InputError("not enough groups for requested coverage and independent final evaluation")
    train_groups = ordered[:ntrain]
    cal_groups = ordered[ntrain:ntrain + ncal]
    test_groups = ordered[ntrain + ncal:]
    # One median observation per group stops heavily repeated groups dominating.
    representatives = {}
    for g, rows in groups.items():
        first = rows[0]
        if any(any(r[k] != first[k] for k in FEATURES) or r["program_hash"] != first["program_hash"] for r in rows):
            raise InputError("one group must describe repeats of the same program/features")
        representatives[g] = {**first, "measured": statistics.median(r["measured"] for r in rows)}
    train = [representatives[g] for g in train_groups]
    xs = [vector(r) for r in train]
    means = [statistics.mean(x[j] for x in xs) for j in range(len(FEATURES))]
    scales = [max(statistics.pstdev(x[j] for x in xs), 1e-6) for j in range(len(FEATURES))]
    z = [[1.0] + [(v - m) / s for v, m, s in zip(x, means, scales)] for x in xs]
    y = [math.log(r["measured"] / r["predicted"]) for r in train]
    dim = len(FEATURES) + 1
    gram = [[sum(x[i] * x[j] for x in z) + (ridge if i == j and i else 0.0)
             for j in range(dim)] for i in range(dim)]
    rhs = [sum(x[i] * yi for x, yi in zip(z, y)) for i in range(dim)]
    model = {"schema": "tplmachine.calibration.v1", "features": list(FEATURES),
             "means": means, "scales": scales, "coefficients": _solve(gram, rhs),
             "ranges": [[min(x[i] for x in xs), max(x[i] for x in xs)] for i in range(len(FEATURES))],
             "environment_key": next(iter(environments)), "source": next(iter(sources)),
             "unit": records[0]["unit"], "coverage": coverage, "ridge": ridge,
             "partition": {"train": train_groups, "calibration": cal_groups, "test": test_groups},
             "data_hash": digest(sorted(records, key=lambda r: r["id"])), "records": len(records),
             "assumptions": "exchangeable in-domain groups; no coverage guarantee under drift; labels are caller-declared"}
    residuals = sorted(abs(math.log(representatives[g]["measured"] / _estimate(model, representatives[g]))) for g in cal_groups)
    rank = math.ceil((len(residuals) + 1) * coverage)
    if rank > len(residuals):
        raise InputError("insufficient calibration groups for finite interval")
    model["log_error_quantile"] = residuals[rank - 1]
    test = [representatives[g] for g in test_groups]
    baseline = statistics.mean(abs(r["predicted"] / r["measured"] - 1) for r in test)
    error = statistics.mean(abs(_estimate(model, r) / r["measured"] - 1) for r in test)
    model["heldout"] = {"groups": len(test), "baseline_mape": baseline, "model_mape": error,
        "interval_coverage": statistics.mean(abs(math.log(r["measured"] / _estimate(model, r))) <= model["log_error_quantile"] for r in test)}
    model["recommended"] = error <= baseline
    return model


def validate_model(model):
    if not isinstance(model, dict) or model.get("schema") != "tplmachine.calibration.v1" or model.get("features") != list(FEATURES):
        raise InputError("unsupported calibration model")
    for key, n in (("means", 4), ("scales", 4), ("coefficients", 5)):
        value = model.get(key)
        if not isinstance(value, list) or len(value) != n:
            raise InputError(f"invalid model {key}")
        for x in value:
            if type(x) not in (int, float) or not math.isfinite(x) or (key == "scales" and x <= 0):
                raise InputError(f"invalid model {key}")
    if not isinstance(model.get("ranges"), list) or len(model["ranges"]) != 4:
        raise InputError("invalid model ranges")
    for item in model["ranges"]:
        if not isinstance(item, list) or len(item) != 2:
            raise InputError("invalid range")
        lo, hi = (number(x, "range") for x in item)
        if lo > hi:
            raise InputError("invalid ordered range")
    q = number(model.get("log_error_quantile"), "log_error_quantile")
    if q > 100:
        raise InputError("unusable calibration interval")
    if model.get("source") not in ("hardware", "synthetic") or type(model.get("recommended")) is not bool:
        raise InputError("invalid model evidence")
    name(model.get("environment_key"), "environment_key")
    if model.get("unit") not in ("ns", "cycles"):
        raise InputError("invalid calibration unit")
    coverage = number(model.get("coverage"), "coverage", positive=True)
    if not 0.5 <= coverage < 1:
        raise InputError("invalid nominal coverage")


def predict(model, report):
    validate_model(model)
    row = {**report, "predicted": report["makespan"]}
    if environment_key(row) != model["environment_key"]:
        raise InputError("calibration environment/profile/unit mismatch")
    x = vector(row)
    reasons = []
    for key, value, (lo, hi) in zip(FEATURES, x, model["ranges"]):
        margin = max(0.05 * (hi - lo), 1e-9)
        if not lo - margin <= value <= hi + margin:
            reasons.append(f"out_of_domain:{key}")
    if not model["recommended"]:
        reasons.append("heldout_model_worse_than_baseline")
    estimate = _estimate(model, row)
    q = model["log_error_quantile"]
    return {"estimate": estimate, "unit": model["unit"], "source": model["source"],
            "usable_for_ranking": not reasons,
            "prediction_interval": None if reasons else [estimate * math.exp(-q), estimate * math.exp(q)],
            "nominal_coverage": model["coverage"] if not reasons else None,
            "warnings": reasons, "hardware_measured": False,
            "correctness_authority": False, "safety_authority": False}
