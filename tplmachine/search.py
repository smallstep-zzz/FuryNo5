"""Bounded legal placement search. No graph rewrites or binary patching."""
from __future__ import annotations
from dataclasses import replace
import itertools
import math
from .io import InputError, digest
from .ir import Program, Profile, fields, integer
from .simulate import simulate
from .validate import validate


def tune(program: Program, profile: Profile, space, *, model=None, max_candidates=256, strategies=("critical", "source")):
    fields(space, ("schema", "offsets"), where="search space")
    if space["schema"] != "tplmachine.placement-space.v1" or not isinstance(space["offsets"], dict):
        raise InputError("unsupported placement search space")
    integer(max_candidates, "max_candidates", 1)
    if max_candidates > 10000:
        raise InputError("maximum search budget is 10000")
    if not strategies or any(s not in ("critical", "source") for s in strategies):
        raise InputError("invalid strategies")
    known = {b.id for b in program.buffers}
    keys = sorted(space["offsets"])
    options = []
    for key in keys:
        values = space["offsets"][key]
        if key not in known or not isinstance(values, list) or not values or len(values) > 256:
            raise InputError("unknown buffer or invalid offset choices")
        values = list(dict.fromkeys(integer(v, "offset choice") for v in values))
        options.append(values)
    total = math.prod(len(v) for v in options) * len(strategies)
    if total > max_candidates:
        raise InputError(f"search contains {total} candidates, exceeding explicit budget {max_candidates}")
    candidates, rejected, seen = [], [], set()
    for offsets in itertools.product(*options):
        changes = dict(zip(keys, offsets))
        candidate = replace(program, buffers=tuple(replace(b, offset=changes.get(b.id, b.offset)) for b in program.buffers))
        if candidate.semantic_fingerprint != program.semantic_fingerprint:
            raise InputError("placement search changed graph semantics")
        check = validate(candidate, profile)
        if not check.valid:
            rejected.append({"offsets": changes, "issues": [x.code for x in check.issues]})
            continue
        for strategy in strategies:
            identifier = digest({"program": candidate.fingerprint, "profile": profile.fingerprint, "strategy": strategy})
            if identifier in seen:
                continue
            seen.add(identifier)
            prediction = simulate(candidate, profile, strategy)
            corrected = None
            score = prediction["sensitivity_interval"][1]
            if model is not None:
                from .calibration import predict
                corrected = predict(model, prediction)
                if corrected["usable_for_ranking"]:
                    score = corrected["prediction_interval"][1]
            candidates.append({"candidate_id": identifier, "offsets": changes, "strategy": strategy,
                "score": score, "prediction": prediction, "calibration": corrected,
                "program": candidate.to_dict(), "compiler_rebuild_required": True,
                "numerical_validation_required": True, "hardware_validation_required": True,
                "deployable": False})
    # Keep scoring comparable: use calibrated scores only when every candidate is
    # in-domain; otherwise rank ALL candidates by the common analytical policy.
    if model is not None and any(not c["calibration"]["usable_for_ranking"] for c in candidates):
        for c in candidates:
            c["score"] = c["prediction"]["sensitivity_interval"][1]
        score_policy = "analytical_all_candidates_due_to_ood_or_model_quality"
    else:
        score_policy = "calibrated_upper_interval" if model is not None else "declared_sensitivity_upper"
    candidates.sort(key=lambda c: (c["score"], c["candidate_id"]))
    return {"schema": "tplmachine.search.v1", "semantic_hash": program.semantic_fingerprint,
            "profile_hash": profile.fingerprint, "enumerated": total, "accepted": len(candidates),
            "rejected_placements": rejected, "score_policy": score_policy,
            "best": candidates[0] if candidates else None, "candidates": candidates,
            "hardware_optimality_claim": False,
            "scope": "bounded same-region offset and list-scheduling search; no deployable code generation"}
