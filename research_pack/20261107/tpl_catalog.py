"""Read-only, ID-based queries for the supplied TPL research pack (Python 3.10+).

    from tpl_catalog import Catalog
    catalog = Catalog()  # JSON files next to this module; no third-party packages
    catalog.get("F01")
    catalog.find("candidate", where={"priority": "P0"}, limit=3)
    catalog.card("F01", scenario_id="R01")

JSON files are read and indexed by Python, not sent to an LLM. The research
report is opened ONLY by reference(). This module never executes source code,
fetches URLs, modifies files, or validates a kernel on an NPU.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


class CatalogError(ValueError):
    """Bad pack, unknown ID/field, invalid filter, or out-of-range query."""


FILES = {
    "candidate": ("02_TPL_CANDIDATE_CATALOG.json", "tplmachine.research_catalog.v1", "candidates"),
    "scenario": ("03_REALISTIC_SCENARIOS.json", "tplmachine.scenario_catalog.v1", "scenarios"),
    "source": ("05_SOURCE_LOCK_AND_EVIDENCE.json", "tplmachine.source_evidence.v1", "sources"),
    "seed": ("06_FURIOSA_UPSTREAM_SEEDS.json", "tplmachine.upstream_seed_configs.v1", None),
}
BRIEF = {
    "candidate": ("id", "title", "priority", "kind", "state", "source_ids", "scenario_ids"),
    "scenario": ("id", "name", "priority", "domain", "state", "candidate_ids"),
    "source": ("id", "kind", "repo", "commit", "path", "symbols", "url"),
    "seed": ("seed_id", "candidate_id", "seed_type", "source_id", "input", "output", "rows", "routing", "half"),
}
SEED_PARAMS = {
    "contraction": ("input", "output", "parts", "blocks", "passes", "routing", "rows", "chunk", "block"),
    "row_tile": ("input", "output", "half", "parts", "kept", "passes"),
}
CANDIDATE_CARD = (
    "id", "title", "priority", "kind", "semantic_contract", "why_promising",
    "proposed_rngd_candidates", "applicability_and_blockers", "required_tests",
    "source_ids", "source_symbols", "state", "rngd_validated_by_this_review", "author_note",
)
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_PAGE = 20


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise CatalogError(f"non-finite JSON number: {value}")


def _strings(value: Any, label: str) -> list[str]:
    _require(isinstance(value, list) and all(isinstance(v, str) and v for v in value), f"invalid string list: {label}")
    _require(len(value) == len(set(value)), f"duplicate reference: {label}")
    return value


def _positive(row: dict[str, Any], field: str) -> int:
    value = row.get(field)
    _require(type(value) is int and value > 0, f"invalid positive integer: {row.get('seed_id')}/{field}")
    return value


def _equal(left: Any, right: Any) -> bool:
    # True must not silently match numeric 1 in a filter.
    return type(left) is type(right) and left == right


class Catalog:
    """An immutable snapshot of four local JSON files; returns detached copies.

    The checks cover JSON/schema identifiers, IDs, references, source binding,
    seed arithmetic and research-only flags. They are NOT compiler legality,
    hardware capability or a complete validation of prose field semantics.
    """

    def __init__(self, pack_dir: str | Path | None = None) -> None:
        self.root = Path(pack_dir).resolve() if pack_dir is not None else Path(__file__).resolve().parent
        self._docs: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._index: dict[str, tuple[str, dict[str, Any]]] = {}
        self._hashes: dict[str, str] = {}
        for kind, (name, schema, key) in FILES.items():
            try:
                path = self.root / name
                _require(path.stat().st_size <= MAX_FILE_BYTES, f"file too large: {name}")
                raw = path.read_bytes()
                doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_bad_constant)
            except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
                raise CatalogError(f"cannot read {name}: {exc}") from exc
            _require(isinstance(doc, dict) and doc.get("schema") == schema, f"unsupported schema: {name}")
            self._docs[kind] = doc
            self._hashes[name] = hashlib.sha256(raw).hexdigest()
            if kind == "seed":
                rows = []
                for array, owner, seed_type in (("contraction_records", "F01", "contraction"), ("row_tile_records", "F02", "row_tile")):
                    entries = doc.get(array)
                    _require(isinstance(entries, list), f"missing list: {name}/{array}")
                    for entry in entries:
                        _require(isinstance(entry, dict), f"invalid record: {name}/{array}")
                        _require(not {"candidate_id", "seed_type", "source_id", "do_not_train_as_local_y"}.intersection(entry), "seed uses reserved query metadata")
                        # Schema-v1 mapping from the accompanying 04 instructions.
                        rows.append({**entry, "candidate_id": owner, "seed_type": seed_type,
                                     "source_id": doc.get("source_id"),
                                     "do_not_train_as_local_y": doc.get("do_not_train_as_local_y")})
            else:
                rows = doc.get(key)
            _require(isinstance(rows, list), f"missing list in {name}")
            for row in rows:
                _require(isinstance(row, dict), f"invalid row in {name}")
                _require("_record_type" not in row, f"reserved key in {name}")
                item_id = row.get("seed_id" if kind == "seed" else "id")
                _require(isinstance(item_id, str) and bool(item_id), f"missing ID in {name}")
                _require(item_id not in self._index, f"duplicate ID: {item_id}")
                self._index[item_id] = (kind, row)
            self._rows[kind] = rows
        self._fields = {kind: set().union(*(r.keys() for r in rows)) if rows else set() for kind, rows in self._rows.items()}
        self._validate()

    def _validate(self) -> None:
        for kind, fields in (("candidate", {"source_ids": "source", "scenario_ids": "scenario"}), ("scenario", {"candidate_ids": "candidate"})):
            for row in self._rows[kind]:
                for field, target in fields.items():
                    for item_id in _strings(row.get(field), f"{row['id']}/{field}"):
                        self._lookup(item_id, target)
                if kind == "candidate":
                    _require(row.get("rngd_validated_by_this_review") is False, f"unexpected local-validation claim: {row['id']}")
                else:
                    _require(row.get("all_combinations") is False, f"Cartesian expansion is not approved: {row['id']}")
        doc = self._docs["seed"]
        _require(doc.get("do_not_train_as_local_y") is True, "upstream time isolation is missing")
        _, source = self._lookup(doc.get("source_id"), "source")
        for left, right in (("repository", "repo"), ("commit", "commit"), ("path", "path"), ("blob_sha", "blob_sha")):
            _require(doc.get(left) is not None and doc.get(left) == source.get(right), f"seed/source identity mismatch: {left}")
        for row in self._rows["seed"]:
            self._lookup(row["candidate_id"], "candidate")
            _require(row.get("local_rngd_validated") is False, f"not a research-only seed: {row['seed_id']}")
            for key in SEED_PARAMS[row["seed_type"]]:
                if key != "routing":
                    _positive(row, key)
            if row["seed_type"] == "contraction":
                _require(row["routing"] in {"Replicated", "Transposed", "Ring", "Chunk"}, f"unknown routing: {row['seed_id']}")
                divisor = 2 * row["passes"] * row["blocks"]
                _require(row["input"] % row["parts"] == 0 and row["output"] % divisor == 0,
                         f"non-divisible seed: {row['seed_id']}")
                _require(row["chunk"] == row["input"] // row["parts"] and row["block"] == row["output"] // divisor,
                         f"seed arithmetic mismatch: {row['seed_id']}")
                for key in ("upstream_listed_us", "upstream_derived_us"):
                    _require(key in row and (row[key] is None or (type(row[key]) is int and row[key] >= 0)), f"invalid time: {row['seed_id']}/{key}")
            else:
                _require("upstream_timing_us" in row and row["upstream_timing_us"] is None, f"unexpected row-tile timing: {row['seed_id']}")
        _require(self._docs["candidate"].get("counts", {}).get("candidate_families") == len(self._rows["candidate"]), "candidate count mismatch")
        measured = self._docs["seed"]["contraction_records"]
        row_tiles = self._docs["seed"]["row_tile_records"]
        counts = {"contraction_records": len(measured),
                  "contraction_with_time_pair": sum(r["upstream_listed_us"] is not None and r["upstream_derived_us"] is not None for r in measured),
                  "row_tiles_without_time": sum(r["upstream_timing_us"] is None for r in row_tiles)}
        _require(self._docs["seed"].get("counts") == counts, "seed count mismatch")
        self._candidate_edges = {(c["id"], r) for c in self._rows["candidate"] for r in c["scenario_ids"]}
        self._scenario_edges = {(c, r["id"]) for r in self._rows["scenario"] for c in r["candidate_ids"]}

    def _lookup(self, item_id: str, expected: str | None = None) -> tuple[str, dict[str, Any]]:
        _require(isinstance(item_id, str) and item_id in self._index, f"unknown ID: {item_id!r}; use find() to locate it")
        kind, row = self._index[item_id]
        _require(expected is None or expected == kind, f"{item_id} is {kind}, not {expected}")
        return kind, row

    def _check_fields(self, kind: str, fields: Sequence[str]) -> None:
        _require(not isinstance(fields, str) and all(isinstance(f, str) for f in fields), "fields must be a list/tuple of top-level field names")
        unknown = set(fields) - self._fields[kind]
        _require(not unknown, f"unknown {kind} fields: {sorted(unknown)}")

    def _select(self, kind: str, row: dict[str, Any], fields: Sequence[str] | None = None) -> dict[str, Any]:
        selected = list(BRIEF[kind] if fields is None else fields)
        self._check_fields(kind, selected)
        identity = "seed_id" if kind == "seed" else "id"
        for key in [identity] + (["candidate_id", "seed_type", "source_id", "local_rngd_validated", "do_not_train_as_local_y"] if kind == "seed" else []):
            if key not in selected:
                selected.insert(0, key)
        return copy.deepcopy({"_record_type": kind, **{f: row[f] for f in selected if f in row}})

    def summary(self) -> dict[str, Any]:
        """Counts only, without opening the report or printing any records."""
        return {
            "counts": {k: len(v) for k, v in self._rows.items()},
            "seed_types": dict(Counter(s["seed_type"] for s in self._rows["seed"])),
            "priorities": dict(Counter(c["priority"] for c in self._rows["candidate"])),
            "association_asymmetries": len(self._candidate_edges ^ self._scenario_edges),
            "checks_passed": "JSON/schema IDs, references, seed/source binding, seed arithmetic, research-only flags",
            "compiler_or_npu_validated": False,
            "summary_reads_report": False,
        }

    def input_hashes(self) -> dict[str, str]:
        """Return SHA-256 hashes for provenance; do not confuse with Git blob SHA."""
        return dict(self._hashes)

    def get(self, item_id: str, *, fields: Sequence[str] | None = None, detail: bool = False) -> dict[str, Any]:
        """One record only. Defaults to brief; detail=True explicitly returns all fields.

        Optional fields absent from a record are omitted (not invented as null).
        Output contains _record_type; seed queries also carry provenance metadata.
        """
        kind, row = self._lookup(item_id)
        _require(not (detail and fields is not None), "choose either detail=True or fields, not both")
        return self._select(kind, row, list(row) if detail else fields)

    def find(self, kind: str, *, where: Mapping[str, Any] | None = None, text: str | None = None,
             fields: Sequence[str] | None = None, limit: int = 5, offset: int = 0) -> dict[str, Any]:
        """Paged search. where uses typed equality; list fields support scalar membership.

        text is a case-insensitive substring search over record values (Python only).
        A page contains at most 20 records. Unknown field names fail, not silently miss.
        """
        _require(kind in self._rows, "kind must be candidate, scenario, source, or seed")
        _require(type(limit) is int and 1 <= limit <= MAX_PAGE, f"limit must be 1..{MAX_PAGE}")
        _require(type(offset) is int and offset >= 0, "offset must be a nonnegative integer")
        _require(text is None or isinstance(text, str), "text must be a string")
        _require(where is None or isinstance(where, Mapping), "where must be a mapping")
        conditions = dict(where or {})
        self._check_fields(kind, list(conditions))
        if fields is not None:
            self._check_fields(kind, fields)
        matched = []
        for row in self._rows[kind]:
            def matches(field: str, value: Any) -> bool:
                if field not in row:
                    return False
                actual = row[field]
                return any(_equal(v, value) for v in actual) if isinstance(actual, list) and not isinstance(value, list) else _equal(actual, value)
            if not all(matches(k, v) for k, v in conditions.items()):
                continue
            if text and text.casefold() not in json.dumps(row, ensure_ascii=False).casefold():
                continue
            matched.append(row)
        page = matched[offset:offset + limit]
        next_offset = offset + len(page)
        return {"total": len(matched), "offset": offset, "limit": limit,
                "next_offset": next_offset if next_offset < len(matched) else None,
                "items": [self._select(kind, row, fields) for row in page]}

    def links(self, item_id: str) -> dict[str, Any]:
        """Return IDs/counts, not recursively expanded records; retain link direction."""
        kind, row = self._lookup(item_id)
        out: dict[str, Any] = {"id": item_id, "record_type": kind}
        if kind == "candidate":
            out.update(source_ids=row["source_ids"], candidate_scenario_hints=row["scenario_ids"],
                       scenario_side_ids=[r["id"] for r in self._rows["scenario"] if item_id in r["candidate_ids"]],
                       seed_count=sum(s["candidate_id"] == item_id for s in self._rows["seed"]))
        elif kind == "scenario":
            out.update(candidate_ids=row["candidate_ids"], candidate_side_hints=[c["id"] for c in self._rows["candidate"] if item_id in c["scenario_ids"]])
        elif kind == "source":
            out.update(candidate_ids=[c["id"] for c in self._rows["candidate"] if item_id in c["source_ids"]],
                       seed_count=sum(s["source_id"] == item_id for s in self._rows["seed"]))
        else:
            out.update(candidate_id=row["candidate_id"], source_id=row["source_id"])
        return copy.deepcopy(out)

    def seed_config(self, seed_id: str) -> dict[str, Any]:
        """Generator configuration only: upstream timing keys are never included."""
        _, row = self._lookup(seed_id, "seed")
        return {"seed_id": seed_id, "candidate_id": row["candidate_id"], "seed_type": row["seed_type"],
                "source_id": row["source_id"], "local_rngd_validated": False, "do_not_train_as_local_y": True,
                "parameters": {k: row[k] for k in SEED_PARAMS[row["seed_type"]]}}

    def iter_seeds(self, candidate_id: str) -> Iterator[dict[str, Any]]:
        """Iterate configurations in program code; do not print each row to an LLM."""
        self._lookup(candidate_id, "candidate")
        for row in self._rows["seed"]:
            if row["candidate_id"] == candidate_id:
                yield self.seed_config(row["seed_id"])

    def card(self, candidate_id: str, *, scenario_id: str | None = None) -> dict[str, Any]:
        """One implementation card including constraints/tests, sources, and one seed.

        This assembles reference information; it does NOT certify that the candidate
        implements a whole scenario. No kernel, source URL, or report is executed/read.
        """
        _, candidate = self._lookup(candidate_id, "candidate")
        result: dict[str, Any] = {
            "candidate": self.get(candidate_id, fields=CANDIDATE_CARD),
            "source_cards": [self.get(sid, fields=(*BRIEF["source"], "license_observed", "notes")) for sid in candidate["source_ids"]],
            "links": self.links(candidate_id),
            "seed_example": next(self.iter_seeds(candidate_id), None),
            "notes": ["Catalog links are hints, not verified support.", "Do not zip source_ids with source_symbols.",
                      "Read this candidate's constraints and tests before implementing its rule."],
        }
        if scenario_id is not None:
            self._lookup(scenario_id, "scenario")
            pair = (candidate_id, scenario_id)
            _require(pair in self._candidate_edges or pair in self._scenario_edges, f"no catalog association: {candidate_id}/{scenario_id}")
            result["scenario"] = self.get(scenario_id, detail=True)
            result["association"] = {"scenario_side": pair in self._scenario_edges, "candidate_side_hint": pair in self._candidate_edges, "supports_verified": False}
        return result

    def reference(self, item_id: str, *, offset: int = 0, max_chars: int = 4000) -> dict[str, Any]:
        """Explicit troubleshooting only: return a bounded section from report 01."""
        self._lookup(item_id)
        _require(type(offset) is int and offset >= 0, "offset must be nonnegative")
        _require(type(max_chars) is int and 1 <= max_chars <= 10000, "max_chars must be 1..10000")
        path = self.root / "01_TPL_CANDIDATE_RESEARCH_KO.md"
        try:
            _require(path.stat().st_size <= MAX_FILE_BYTES, "reference file too large")
            report = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise CatalogError(f"cannot read reference: {exc}") from exc
        lines = report.splitlines(keepends=True)
        pattern = re.compile(r"^(#{1,6})\s+" + re.escape(item_id) + r"(?:\s|$)")
        selected: list[str] = []
        depth = None
        fence = None
        for line in lines:
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                token = marker.group(1)
                if fence is None:
                    fence = (token[0], len(token))
                elif token[0] == fence[0] and len(token) >= fence[1]:
                    fence = None
            heading = re.match(r"^(#{1,6})\s+", line) if fence is None and not marker else None
            if depth is None:
                match = pattern.match(line) if heading else None
                if match:
                    depth = len(match.group(1))
                    selected.append(line)
            else:
                if heading and len(heading.group(1)) <= depth:
                    break
                selected.append(line)
        _require(depth is not None, f"no 01 section for {item_id}; use links() and query its candidate/source section")
        section = "".join(selected).rstrip()
        _require(offset <= len(section), "offset is beyond the reference section")
        end = min(len(section), offset + max_chars)
        return {"id": item_id, "file": path.name, "offset": offset, "total_chars": len(section),
                "truncated": offset > 0 or end < len(section), "next_offset": end if end < len(section) else None,
                "text": section[offset:end]}


def _filters(values: list[str]) -> dict[str, Any]:
    result = {}
    for item in values:
        key, separator, raw = item.partition("=")
        _require(bool(separator) and bool(key), "--where must be FIELD=VALUE")
        _require(key not in result, f"duplicate --where field: {key}")
        try:
            result[key] = json.loads(raw, parse_constant=_bad_constant)
        except json.JSONDecodeError:
            result[key] = raw
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=None, help="directory containing the four JSON files")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary")
    get = commands.add_parser("get")
    get.add_argument("id")
    group = get.add_mutually_exclusive_group()
    group.add_argument("--fields", help="comma-separated top-level keys")
    group.add_argument("--detail", action="store_true")
    find = commands.add_parser("find")
    find.add_argument("kind", choices=list(FILES))
    find.add_argument("--where", action="append", default=[], metavar="FIELD=VALUE")
    find.add_argument("--text")
    find.add_argument("--fields")
    find.add_argument("--limit", type=int, default=5)
    find.add_argument("--offset", type=int, default=0)
    card = commands.add_parser("card")
    card.add_argument("id")
    card.add_argument("--scenario")
    for name in ("links", "seed-config"):
        commands.add_parser(name).add_argument("id")
    reference = commands.add_parser("reference")
    reference.add_argument("id")
    reference.add_argument("--offset", type=int, default=0)
    reference.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args(argv)
    try:
        catalog = Catalog(args.pack)
        fields = [v.strip() for v in args.fields.split(",") if v.strip()] if getattr(args, "fields", None) else None
        if args.command == "summary":
            result = catalog.summary()
        elif args.command == "get":
            result = catalog.get(args.id, fields=fields, detail=args.detail)
        elif args.command == "find":
            result = catalog.find(args.kind, where=_filters(args.where), text=args.text, fields=fields, limit=args.limit, offset=args.offset)
        elif args.command == "card":
            result = catalog.card(args.id, scenario_id=args.scenario)
        elif args.command == "links":
            result = catalog.links(args.id)
        elif args.command == "seed-config":
            result = catalog.seed_config(args.id)
        else:
            result = catalog.reference(args.id, offset=args.offset, max_chars=args.max_chars)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (CatalogError, TypeError, KeyError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
