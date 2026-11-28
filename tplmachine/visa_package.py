"""An opt-in FXBX adapter for a single Furiosa Opt BF16 GEMM image."""

import base64
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile


def _decode_bf16_buffer(value, name, size):
    if not isinstance(value, str) or len(value) != 4 * ((size + 2) // 3):
        raise ValueError(f"{name} must be base64 for exactly {size} BF16 bytes")
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError as error:
        raise ValueError(f"{name} contains invalid base64") from error
    if len(data) != size:
        raise ValueError(f"{name} must contain exactly {size} BF16 bytes")
    high = data[1::2]
    if (0x7f in high or 0xff in high) and any(
        upper & 0x7f == 0x7f and lower & 0x80 for lower, upper in zip(data[::2], high)
    ):
        raise ValueError(f"{name} must contain only finite BF16 values")
    return data


class VisaGemmAdapter:
    """Trusted FXBX entry point. The native host runs the compiler image directly."""

    IMAGE = "visa/images/kernel.bin"
    REGISTRY = "visa/registry.json"
    ABI = "visa/kernel_abi.json"
    RUNNER = "visa/runner"
    SCHEMA = "furyno5.visa-gemm-abi.v1"
    IMAGE_FORMAT = "furiosa-opt-image-v0.10.0"

    @classmethod
    def check_abi(cls, abi):
        if not isinstance(abi, dict):
            raise ValueError("Expected a vISA GEMM ABI object")
        required = {"schema", "entry", "m", "n", "k"}
        if not required <= abi.keys() or abi["schema"] != cls.SCHEMA:
            raise ValueError("Expected furyno5.visa-gemm-abi.v1 with entry, m, n and k")
        if not isinstance(abi["entry"], str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*", abi["entry"]
        ):
            raise ValueError("Invalid compiler entry name")
        dimensions = tuple(abi[name] for name in ("m", "n", "k"))
        if any(type(dimension) is not int or not 0 < dimension <= 1024 for dimension in dimensions):
            raise ValueError("GEMM dimensions must be positive integers up to 1024")
        return dimensions

    @classmethod
    def check_registry(cls, registry, abi):
        if (not isinstance(registry, dict) or set(registry) != {"entry", "key", "image_format"}
                or registry["entry"] != abi["entry"] or registry["image_format"] != cls.IMAGE_FORMAT
                or registry["key"] != []):
            raise ValueError("Expected the linked Furiosa Opt v0.10 registry entry for this ABI")

    @staticmethod
    def check_runner(path):
        with path.open("rb") as runner:
            header = runner.read(20)
        if len(header) != 20 or header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00":
            raise ValueError("Expected a native Linux x86-64 vISA host runner")

    @staticmethod
    def preflight(root, *, weights_dir=None):
        if weights_dir is not None:
            raise ValueError("vISA GEMM accepts two input tensors and has no external weights")
        root = Path(root)
        abi = json.loads((root / VisaGemmAdapter.ABI).read_text())
        VisaGemmAdapter.check_abi(abi)
        for member in (VisaGemmAdapter.IMAGE, VisaGemmAdapter.REGISTRY, VisaGemmAdapter.RUNNER):
            path = root / member
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError("Missing vISA package member: " + member)
        VisaGemmAdapter.check_runner(root / VisaGemmAdapter.RUNNER)
        registry = root / VisaGemmAdapter.REGISTRY
        if registry.stat().st_size > 65_536:
            raise ValueError("Oversized vISA registry entry")
        VisaGemmAdapter.check_registry(json.loads(registry.read_text()), abi)
        image = _linked_image_fingerprint(root / VisaGemmAdapter.IMAGE)
        _verify_linked_images(root / VisaGemmAdapter.RUNNER, {b"0": image})
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("The bundled native vISA host runner requires Linux x86-64")
        return abi

    def __init__(self, root, report_dir, stack, *, weights_dir=None):
        self.root = Path(root)
        abi = self.preflight(self.root, weights_dir=weights_dir)
        self.m, self.n, self.k = self.check_abi(abi)
        self.entry = abi["entry"]
        self.report_dir = Path(report_dir)
        self.runner = self.root / self.RUNNER
        # FXBX extracts regular files without their archive mode bits.
        self.runner.chmod(0o700)

    @staticmethod
    def example(rows, cols, seed):
        # Small signed integer values have exact BF16 encodings and accumulation.
        values = (0xC000, 0xBF80, 0, 0x3F80, 0x4000)
        words = bytearray(2 * rows * cols)
        for index in range(rows * cols):
            seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
            struct.pack_into("<H", words, 2 * index, values[(seed >> 16) % len(values)])
        return bytes(words)

    def input_buffers(self, payload, *, materialize_samples=True):
        if not isinstance(payload, dict):
            raise ValueError("Expected a GEMM input object")
        if set(payload) - {"seed", "a", "b", "return_output"}:
            raise ValueError("Unknown GEMM input field")
        if type(payload.get("return_output", False)) is not bool:
            raise ValueError("return_output must be boolean")
        if "seed" in payload and ("a" in payload or "b" in payload):
            raise ValueError("Choose either seed or explicit a and b buffers")
        if "a" not in payload and "b" not in payload:
            seed = payload.get("seed", 1)
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("seed must be an unsigned 32-bit integer")
            if not materialize_samples:
                return None
            return self.example(self.m, self.k, seed), self.example(self.n, self.k, seed ^ 0xA5A5A5A5)
        return (_decode_bf16_buffer(payload.get("a"), "a", 2 * self.m * self.k),
                _decode_bf16_buffer(payload.get("b"), "b", 2 * self.n * self.k))

    def validate_predict_inputs(self, payload):
        self.input_buffers(payload, materialize_samples=False)

    def predict(self, payload):
        a, b = self.input_buffers(payload)
        with tempfile.TemporaryDirectory(prefix="visa-gemm-", dir=self.report_dir) as scratch:
            work = Path(scratch)
            (work / "a.bf16").write_bytes(a)
            (work / "b.bf16").write_bytes(b)
            output = work / "c.bf16"
            result = subprocess.run(
                [str(self.runner), "run", "--image", str(self.root / self.IMAGE),
                 "--registry", str(self.root / self.REGISTRY), "--entry", self.entry,
                 "--a", str(work / "a.bf16"), "--b", str(work / "b.bf16"),
                 "--out", str(output)],
                capture_output=True, text=True, timeout=120, cwd=work,
            )
            if result.returncode != 0:
                raise RuntimeError(f"vISA runner exited {result.returncode}: {result.stderr[-2000:]}")
            if len(result.stdout) > 32768:
                raise RuntimeError("vISA runner returned an oversized receipt")
            receipt = json.loads(result.stdout)
            if (not isinstance(receipt, dict) or receipt.get("completed") is not True
                    or receipt.get("backend") != "furiosa-opt-rt"):
                raise RuntimeError("vISA runner did not report a completed device request")
            if output.is_symlink() or not output.is_file() or output.stat().st_size != 2 * self.m * self.n:
                raise RuntimeError("vISA runner returned an invalid GEMM output buffer")
            values = output.read_bytes()
        answer = {"shape": [self.m, self.n], "dtype": "bfloat16",
                  "byte_order": "little", "sha256": hashlib.sha256(values).hexdigest(),
                  "backend": "furiosa-opt-rt", "completed": True}
        if payload.get("return_output", False):
            answer["c"] = base64.b64encode(values).decode("ascii")
        return answer


def _document(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"Expected a regular JSON file up to 16 MiB: {path}")
    return json.loads(path.read_text())


def _json_bytes(document):
    return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _linked_image_fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
            size += len(block)
    return size, digest.hexdigest()


def _verify_linked_images(runner_path, expected):
    """Verify v0.10 images in registry order, sorted by entry path and key."""
    elf_header = struct.Struct("<16sHHIQQQIHHHHHH")
    section_header = struct.Struct("<IIQQQQIIQQ")
    actual_size = runner_path.stat().st_size
    with runner_path.open("rb") as runner:
        raw = runner.read(elf_header.size)
        if len(raw) != elf_header.size:
            raise ValueError("Truncated vISA runner ELF")
        ident, _, machine, _, _, _, offset, _, _, _, _, header_size, count, name_index = elf_header.unpack(raw)
        if ident[:6] != b"\x7fELF\x02\x01" or machine != 62:
            raise ValueError("Expected a native Linux x86-64 vISA host runner")
        if (header_size != section_header.size or not 0 < name_index < count
                or count > 4096 or offset + header_size * count > actual_size):
            raise ValueError("Invalid vISA runner ELF section table")
        runner.seek(offset)
        headers = tuple(section_header.iter_unpack(runner.read(header_size * count)))
        names_offset, names_size = headers[name_index][4:6]
        if names_size > 1024**2 or names_offset + names_size > actual_size:
            raise ValueError("Invalid vISA runner ELF section names")
        runner.seek(names_offset)
        names = runner.read(names_size)
        registry_size, images = None, {}
        for section in headers:
            name_start, section_type = section[:2]
            name_end = names.find(b"\x00", name_start)
            if name_end < 0:
                raise ValueError("Invalid vISA runner ELF section name")
            name = names[name_start:name_end]
            section_offset, size = section[4:6]
            if name == b"furiosa_kernels":
                if registry_size is not None or section_type != 1 or section_offset + size > actual_size:
                    raise ValueError("Invalid vISA runner registry section")
                registry_size = size
            prefix = b".furiosa_image."
            if not name.startswith(prefix):
                continue
            index = name[len(prefix):]
            if (index not in expected or index in images or section_type != 1
                    or size != expected[index][0] or size == 0 or section_offset + size > actual_size):
                raise ValueError("Invalid compiler image section in vISA runner")
            runner.seek(section_offset)
            digest = hashlib.sha256()
            for position in range(0, size, 1024**2):
                digest.update(runner.read(min(1024**2, size - position)))
            images[index] = (size, digest.hexdigest())
    # An x86-64 registry entry is three 16-byte Furiosa Opt ABI references.
    if registry_size != 48 * len(expected) or images != expected:
        raise ValueError("Compiler image does not match the vISA runner's linked registry and image sections")


def _verify_linked_image(runner_path, image_size, image_sha256):
    _verify_linked_images(runner_path, {b"0": (image_size, image_sha256)})


def build_package(output, *, image, registry, abi, schedule, runner, link_receipt, validation=None):
    """Build an FXB_EX archive from one trusted compiler image and matching host runner."""
    from .fxb_export.package import build
    from .io import digest
    from fxbex.buildbundle import file_sha

    if Path(output).suffix not in ("", ".fxbx"):
        raise ValueError("The experiment is an FXBX archive and requires the .fxbx extension")
    abi = dict(abi) if isinstance(abi, dict) else _document(abi)
    m, n, k = VisaGemmAdapter.check_abi(abi)
    abi_digest = digest(abi)
    inputs = {
        VisaGemmAdapter.IMAGE: Path(image),
        VisaGemmAdapter.REGISTRY: Path(registry),
        VisaGemmAdapter.RUNNER: Path(runner),
        "visa/schedule.json": Path(schedule),
    }
    for member, path in inputs.items():
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Expected a nonempty regular file for {member}: {path}")
    if not isinstance(_document(schedule), dict):
        raise ValueError("Expected the compiler's JSON schedule object")
    VisaGemmAdapter.check_runner(inputs[VisaGemmAdapter.RUNNER])
    if inputs[VisaGemmAdapter.REGISTRY].stat().st_size > 65_536:
        raise ValueError("Oversized vISA registry entry")
    VisaGemmAdapter.check_registry(_document(registry), abi)

    tensor_specs = {"a": {"shape": [m, k], "dtype": "bfloat16", "layout": "row_major"},
                    "b": {"shape": [n, k], "dtype": "bfloat16", "layout": "row_major"},
                    "c": {"shape": [m, n], "dtype": "bfloat16", "layout": "row_major"}}
    abi.update(tensors=tensor_specs, operation="a @ b.T", byte_order="little")
    adapter_member = "python/furyno5_experimental_visa/adapter.py"
    imports = "import base64, hashlib, json, platform, re, struct, subprocess, tempfile\nfrom pathlib import Path\n"
    adapter_source = (imports + "\n" + inspect.getsource(_decode_bf16_buffer)
                      + "\n\n" + inspect.getsource(_linked_image_fingerprint)
                      + "\n\n" + inspect.getsource(_verify_linked_images)
                      + "\n\n" + inspect.getsource(VisaGemmAdapter)).encode()
    payload_hashes = {member: file_sha(path) for member, path in inputs.items()}
    fingerprints = {
        "abi_sha256": abi_digest,
        "image_sha256": payload_hashes[VisaGemmAdapter.IMAGE],
        "registry_sha256": payload_hashes[VisaGemmAdapter.REGISTRY],
        "runner_sha256": payload_hashes[VisaGemmAdapter.RUNNER],
        "source_schedule_sha256": payload_hashes["visa/schedule.json"],
    }
    if (not isinstance(link_receipt, dict) or link_receipt.get("schema") != "furyno5.visa-link.v1"
            or link_receipt.get("status") != "linked_not_executed"
            or any(link_receipt.get(key) != value for key, value in fingerprints.items())):
        raise ValueError("Package artifacts must match the compiler link receipt")
    payload_hashes[VisaGemmAdapter.ABI] = hashlib.sha256(_json_bytes(abi)).hexdigest()
    payload_hashes[adapter_member] = hashlib.sha256(adapter_source).hexdigest()
    if validation is None:
        validation = {"status": "not_run", "artifact_sha256": payload_hashes}
    else:
        validation = _document(validation)
        if not isinstance(validation, dict) or validation.get("artifact_sha256") != payload_hashes:
            raise ValueError("vISA validation receipt does not bind the packaged compiler and runner artifacts")
    with tempfile.TemporaryDirectory(prefix="furyno5-visa-package-") as staging:
        root = Path(staging)
        for member, path in inputs.items():
            staged = root / member
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, staged)
            if file_sha(staged) != payload_hashes[member]:
                raise ValueError(f"vISA artifact changed while packaging: {member}")
        _verify_linked_image(root / VisaGemmAdapter.RUNNER, (root / VisaGemmAdapter.IMAGE).stat().st_size,
                             payload_hashes[VisaGemmAdapter.IMAGE])
        package = (root / adapter_member).parent
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (root / adapter_member).write_bytes(adapter_source)
        documents = {
            "manifest.json": {
                "model": {"name": "FuryNo5 experimental vISA BF16 GEMM"},
                "compatibility": {"hardware": "rngd", "fusion": 8, "host": "linux-x86_64",
                                  "packages": {}},
                "runtime": {"adapter": "experimental_visa_gemm",
                            "bundled_python": {"entrypoint": "furyno5_experimental_visa.adapter:VisaGemmAdapter",
                                               "root": "python", "packages": ["furyno5_experimental_visa"]}},
                "io_contract": {
                    "schema_version": 1,
                    "method": "predict",
                    "inputs": {"seed": {"type": "integer", "description": "Generate deterministic BF16 inputs"},
                               "a": {**tensor_specs["a"], "encoding": "base64-little-endian"},
                               "b": {**tensor_specs["b"], "encoding": "base64-little-endian"},
                               "return_output": {"type": "boolean", "default": False}},
                    "outputs": {"c": {**tensor_specs["c"], "encoding": "base64-little-endian",
                                       "description": "Returned only when return_output is true"},
                                "sha256": {"type": "string", "description": "SHA-256 of completed BF16 output"}},
                    "example_input": {"seed": 1},
                },
            },
            "execution_plan.json": {
                "format": "furyno5-visa-image-v1",
                "backend": "furiosa-opt-rt",
                "steps": [{"id": "gemm", "entry": abi["entry"], "artifact": VisaGemmAdapter.IMAGE,
                           "registry": VisaGemmAdapter.REGISTRY, "inputs": ["a", "b"], "outputs": ["c"]}],
            },
            "runtime_config.json": {"backend": "furiosa-opt-rt", "abi": VisaGemmAdapter.ABI,
                                    "runner": VisaGemmAdapter.RUNNER, "cpu_fallback": False},
            "memory_plan.json": {"kind": "static-logical-only",
                                 "input_bytes": 2 * (m + n) * k, "output_bytes": 2 * m * n,
                                 "physical_allocated_bytes": None},
            "weights_index.json": {"weights": []},
            VisaGemmAdapter.ABI: abi,
            "visa/link.json": link_receipt,
            "validation/evidence.json": validation,
        }
        for member, document in documents.items():
            path = root / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_json_bytes(document))
        return build(root, output, standalone=True)


def validate_package(package, *, runtime_python, report_dir):
    """Reload through the installed fxbX CLI and compare two exact CPU oracles."""
    import torch
    from fxbex.buildbundle import file_sha
    from fxbex.package import extract

    package = Path(package).resolve(strict=True)
    runtime_python = Path(runtime_python).absolute()
    report_dir = Path(report_dir).absolute()
    report_dir.mkdir(parents=True, exist_ok=False)
    with extract(package) as root:
        manifest = _document(root / "manifest.json")
        abi = _document(root / VisaGemmAdapter.ABI)
        m, n, k = VisaGemmAdapter.check_abi(abi)
        receipt = {
            "schema": "furyno5.visa-package-validation.v1",
            "status": "running",
            "validated_package_sha256": file_sha(package),
            "artifact_sha256": {
                name: manifest["files"][name]["sha256"] for name in (
                    VisaGemmAdapter.IMAGE, VisaGemmAdapter.REGISTRY, VisaGemmAdapter.RUNNER,
                    VisaGemmAdapter.ABI, "visa/schedule.json",
                    "python/furyno5_experimental_visa/adapter.py")
            },
            "backend": "furiosa-opt-rt",
            "fixtures": [],
            "scope": "Fresh installed fxbX consumer per request, two deterministic BF16 fixtures",
        }
    destination = report_dir / "result.json"
    destination.write_bytes(_json_bytes(receipt))
    try:
        for seed in (1, 2):
            case = report_dir / f"fixture-{seed}"
            case.mkdir()
            inputs = case / "inputs.json"
            inputs.write_bytes(_json_bytes({"seed": seed, "return_output": True}))
            output = case / "response.json"
            # Use the selected interpreter's installed fxbX. -I excludes producer source overlays.
            command = [str(runtime_python), "-I", "-m", "fxbx", "predict", str(package),
                       "--input", str(inputs), "--output", str(output), "--report-dir", str(case / "runtime")]
            with (case / "consumer.log").open("wb") as log:
                subprocess.run(command, cwd=case, env=dict(os.environ, FXBEX_WORKER_PYTHON=str(runtime_python)),
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            if file_sha(package) != receipt["validated_package_sha256"]:
                raise ValueError("FXBX archive changed during validation")
            result = _document(output)
            if (result.get("backend"), result.get("completed"), result.get("shape"), result.get("dtype")) != (
                "furiosa-opt-rt", True, [m, n], "bfloat16"
            ):
                raise ValueError("Unexpected vISA FXBX completion contract")
            native_bytes = base64.b64decode(result["c"], validate=True)
            output_sha = hashlib.sha256(native_bytes).hexdigest()
            if len(native_bytes) != 2 * m * n or output_sha != result.get("sha256"):
                raise ValueError("Invalid vISA FXBX output bytes or checksum")
            a = VisaGemmAdapter.example(m, k, seed)
            b = VisaGemmAdapter.example(n, k, seed ^ 0xA5A5A5A5)
            def tensor(data, shape):
                return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape)
            actual = tensor(native_bytes, (m, n))
            with torch.inference_mode():
                expected = (tensor(a, (m, k)).float() @ tensor(b, (n, k)).float().T).bfloat16()
            mismatch = int(torch.count_nonzero(actual != expected))
            receipt["fixtures"].append({
                "seed": seed,
                "a_sha256": hashlib.sha256(a).hexdigest(),
                "b_sha256": hashlib.sha256(b).hexdigest(),
                "output_sha256": output_sha,
                "mismatched_elements": mismatch,
                "elements": m * n,
            })
            if mismatch:
                raise ValueError(f"vISA FXBX seed {seed} differs from exact CPU oracle at {mismatch} elements")
        receipt["status"] = "passed"
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        receipt.update(status="failed", error_type=type(error).__name__, error=str(error))
    finally:
        destination.write_bytes(_json_bytes(receipt))
    return receipt
