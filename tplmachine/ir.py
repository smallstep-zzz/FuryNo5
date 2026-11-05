"""TPLMachine IR v1 is our interchange format, NOT Furiosa TPL/TCL/vISA."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import json
from typing import Any
from .io import InputError, digest

DTYPES = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
          "int64": 8, "int32": 4, "int16": 2, "int8": 1, "uint8": 1}
MAX_NODES = 2000
MAX_BUFFERS = 2000
MAX_INT = 2**53 - 1


def fields(data, required, optional=(), where="object"):
    if not isinstance(data, dict):
        raise InputError(f"{where}: expected object")
    missing = set(required) - data.keys()
    unknown = data.keys() - set(required) - set(optional)
    if missing or unknown:
        raise InputError(f"{where}: missing={sorted(missing)}, unknown={sorted(unknown)}")


def name(value, where):
    if not isinstance(value, str) or not value or len(value) > 256 or any(ord(c) < 32 for c in value):
        raise InputError(f"{where}: expected nonempty printable string <=256 characters")
    return value


def integer(value, where, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_INT:
        raise InputError(f"{where}: expected integer in [{minimum}, {MAX_INT}]")
    return value


def number(value, where, minimum=0.0, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or (positive and value <= 0):
        raise InputError(f"{where}: invalid finite number")
    return float(value)


def boolean(value, where):
    if type(value) is not bool:
        raise InputError(f"{where}: expected boolean")
    return value


def names(value, where):
    if not isinstance(value, list) or len(value) > MAX_NODES:
        raise InputError(f"{where}: expected bounded list")
    result = tuple(name(x, where) for x in value)
    if len(set(result)) != len(result):
        raise InputError(f"{where}: duplicate entries")
    return result


@dataclass(frozen=True)
class Buffer:
    id: str
    shape: tuple[int, ...]
    dtype: str
    region: str
    offset: int
    allocation_bytes: int
    initialized: bool = False
    output: bool = False

    @property
    def elements(self):
        return math.prod(self.shape)

    @property
    def payload_bytes(self):
        return self.elements * DTYPES[self.dtype]


@dataclass(frozen=True)
class Operation:
    id: str
    kind: str
    context: str
    cost_key: str
    deps: tuple[str, ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    work: float
    transfer_bytes: int


@dataclass(frozen=True)
class Program:
    schema: str
    name: str
    target: str
    buffers: tuple[Buffer, ...]
    operations: tuple[Operation, ...]
    context_order: bool

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def fingerprint(self):
        return digest(self.to_dict())

    @property
    def semantic_fingerprint(self):
        data = self.to_dict()
        for buf in data["buffers"]:
            buf.pop("offset")
        return digest(data)

    @classmethod
    def parse(cls, data):
        fields(data, ("schema", "name", "target", "buffers", "operations", "context_order"), where="program")
        if data["schema"] != "tplmachine.program.v1":
            raise InputError("unsupported program schema; raw TCL/vISA is not accepted")
        if not isinstance(data["buffers"], list) or len(data["buffers"]) > MAX_BUFFERS:
            raise InputError("too many buffers or invalid buffer list")
        buffers = []
        for item in data["buffers"]:
            fields(item, ("id", "shape", "dtype", "region", "offset", "allocation_bytes"), ("initialized", "output"), "buffer")
            shape = item["shape"]
            if not isinstance(shape, (list, tuple)) or len(shape) > 8:
                raise InputError("shape must be a list of at most 8 dimensions")
            shape = tuple(integer(x, "dimension", 1) for x in shape)
            if not isinstance(item["dtype"], str) or item["dtype"] not in DTYPES:
                raise InputError(f"unsupported dtype: {item['dtype']}")
            b = Buffer(name(item["id"], "buffer id"), shape, item["dtype"], name(item["region"], "region"),
                       integer(item["offset"], "offset"), integer(item["allocation_bytes"], "allocation_bytes", 1),
                       boolean(item.get("initialized", False), "initialized"), boolean(item.get("output", False), "output"))
            if b.payload_bytes > b.allocation_bytes:
                raise InputError(f"{b.id}: allocation smaller than tensor payload")
            buffers.append(b)
        if not isinstance(data["operations"], list) or not 1 <= len(data["operations"]) <= MAX_NODES:
            raise InputError("expected 1..2000 operations")
        operations = []
        for item in data["operations"]:
            fields(item, ("id", "kind", "context", "cost_key", "deps", "reads", "writes", "work", "transfer_bytes"), where="operation")
            operations.append(Operation(name(item["id"], "operation id"), name(item["kind"], "kind"),
                name(item["context"], "context"), name(item["cost_key"], "cost_key"),
                names(item["deps"], "deps"), names(item["reads"], "reads"), names(item["writes"], "writes"),
                number(item["work"], "work"), integer(item["transfer_bytes"], "transfer_bytes")))
        if len({b.id for b in buffers}) != len(buffers) or len({o.id for o in operations}) != len(operations):
            raise InputError("duplicate buffer/operation id")
        return cls(data["schema"], name(data["name"], "name"), name(data["target"], "target"),
                   tuple(buffers), tuple(operations), boolean(data["context_order"], "context_order"))


@dataclass(frozen=True)
class Region:
    capacity_bytes: int
    alignment: int
    banks: int
    bank_width: int
    bank_ports: int
    model_bank_contention: bool


@dataclass(frozen=True)
class Cost:
    startup: float
    work_per_tick: float
    bytes_per_tick: float
    resources: dict[str, int]
    kinds: tuple[str, ...]
    accessible_regions: tuple[str, ...]
    relative_error: float


@dataclass(frozen=True)
class Profile:
    schema: str
    name: str
    target: str
    unit: str
    evidence: str
    provenance: str
    environment: dict[str, str]
    resources: dict[str, int]
    contexts: tuple[str, ...]
    memories: dict[str, Region]
    costs: dict[str, Cost]

    @property
    def fingerprint(self):
        return digest(asdict(self))

    @classmethod
    def parse(cls, data):
        fields(data, ("schema", "name", "target", "unit", "evidence", "provenance", "environment", "resources", "contexts", "memories", "costs"), where="profile")
        if data["schema"] != "tplmachine.profile.v1" or data["unit"] not in ("ns", "cycles"):
            raise InputError("unsupported profile schema or time unit")
        if data["evidence"] not in ("synthetic", "compiler_estimate", "hardware_measured", "documented_estimate"):
            raise InputError("invalid profile evidence")
        for key in ("environment", "resources", "memories", "costs"):
            if not isinstance(data[key], dict) or not data[key] or len(data[key]) > 256:
                raise InputError(f"{key}: expected nonempty bounded mapping")
        env = {name(k, "environment key"): name(v, "environment value") for k, v in data["environment"].items()}
        required_env = {"device", "compiler", "sdk", "firmware", "scope", "clock_policy"}
        if not required_env <= env.keys():
            raise InputError(f"environment requires {sorted(required_env)}")
        resources = {name(k, "resource"): integer(v, "capacity", 1) for k, v in data["resources"].items()}
        if any(k.startswith(("context:", "bank:")) for k in resources):
            raise InputError("resource prefixes context: and bank: are reserved")
        contexts = names(data["contexts"], "contexts")
        if not contexts:
            raise InputError("at least one context is required")
        memories = {}
        for key, value in data["memories"].items():
            fields(value, ("capacity_bytes", "alignment", "banks", "bank_width", "bank_ports", "model_bank_contention"), where="memory")
            region = Region(*(integer(value[k], k, 1) for k in ("capacity_bytes", "alignment", "banks", "bank_width", "bank_ports")),
                            boolean(value["model_bank_contention"], "model_bank_contention"))
            if region.banks > 256:
                raise InputError("at most 256 banks per region")
            memories[name(key, "memory name")] = region
        costs = {}
        for key, value in data["costs"].items():
            fields(value, ("startup", "work_per_tick", "bytes_per_tick", "resources", "kinds", "accessible_regions", "relative_error"), where="cost")
            if not isinstance(value["resources"], dict):
                raise InputError("cost resources must be a mapping")
            demands = {}
            for resource, count in value["resources"].items():
                count = integer(count, "resource demand", 1)
                if resource not in resources or count > resources[resource]:
                    raise InputError(f"unknown or over-capacity resource: {resource}")
                demands[resource] = count
            kinds = names(value["kinds"], "kinds")
            regions = names(value["accessible_regions"], "accessible_regions")
            if not kinds or any(r not in memories for r in regions):
                raise InputError("cost requires kinds and valid accessible_regions")
            error = number(value["relative_error"], "relative_error")
            if error >= 1:
                raise InputError("relative_error must be <1")
            costs[name(key, "cost key")] = Cost(number(value["startup"], "startup", positive=True),
                number(value["work_per_tick"], "work_per_tick", positive=True),
                number(value["bytes_per_tick"], "bytes_per_tick", positive=True), demands, kinds, regions, error)
        return cls(data["schema"], name(data["name"], "name"), name(data["target"], "target"), data["unit"],
                   data["evidence"], name(data["provenance"], "provenance"), env, resources, contexts, memories, costs)
