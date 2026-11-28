"""Experimental vISA archive and its trusted FXBX adapter contract."""

import base64
import hashlib
import inspect
import json
from pathlib import Path
import struct
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tplmachine.io import digest, file_digest
from tplmachine.visa_graph_package import VisaGraphAdapter
from tplmachine.visa_package import VisaGemmAdapter, build_package


@pytest.fixture
def artifacts(tmp_path):
    image, registry, schedule, runner = (tmp_path / name for name in ("image.bin", "registry", "schedule.json", "runner"))
    image.write_bytes(b"native-compiler-image")
    registry.write_text(json.dumps({"entry": "kernel::gemm", "key": [], "image_format": VisaGemmAdapter.IMAGE_FORMAT}))
    schedule.write_text('{"schedule": []}')
    # The fixture has the vendor sections but is never executed as a native program.
    names = b"\0.strings\0furiosa_kernels\0.furiosa_image.0\0"
    data = image.read_bytes()
    identifier = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<16sHHIQQQIHHHHHH", identifier, 2, 62, 1, 0, 0, 64, 0, 64, 0, 0, 64, 4, 1)
    section = struct.Struct("<IIQQQQIIQQ")
    start = len(header) + section.size * 4
    sections = (bytes(section.size),
                section.pack(1, 3, 0, 0, start, len(names), 0, 0, 1, 0),
                section.pack(names.index(b"furiosa_kernels"), 1, 0, 0, start + len(names), 48, 0, 0, 8, 0),
                section.pack(names.index(b".furiosa_image.0"), 1, 0, 0, start + len(names) + 48, len(data), 0, 0, 1, 0))
    runner.write_bytes(header + b"".join(sections) + names + bytes(48) + data)
    abi = {"schema": VisaGemmAdapter.SCHEMA, "entry": "kernel::gemm", "m": 3, "n": 5, "k": 7}
    receipt = dict(schema="furyno5.visa-link.v1", status="linked_not_executed", abi_sha256=digest(abi),
                   image_sha256=file_digest(image), registry_sha256=file_digest(registry),
                   runner_sha256=file_digest(runner), source_schedule_sha256=file_digest(schedule))
    return dict(image=image, registry=registry, abi=abi, schedule=schedule, runner=runner, link_receipt=receipt)


def test_real_fxbx_reader_dispatches_bundled_gemm_and_preserves_image(tmp_path, artifacts):
    from fxbex.bundled import activate
    from fxbex.package import extract, validate
    from fxbex.validation import preflight

    archive = build_package(tmp_path / "gemm.fxbx", **artifacts)
    manifest = validate(archive)
    assert manifest["format"] == "FXB_EX" and manifest["standalone"] is True
    assert not any(member.endswith(".edf") for member in manifest["files"])
    with extract(archive) as root:
        assert (root / VisaGemmAdapter.IMAGE).read_bytes() == artifacts["image"].read_bytes()
        abi = json.loads((root / VisaGemmAdapter.ABI).read_text())
        assert abi["tensors"]["b"]["shape"] == [5, 7]
        assert abi["operation"] == "a @ b.T"
        evidence = json.loads((root / "validation/evidence.json").read_text())
        assert evidence["status"] == "not_run"
        assert evidence["artifact_sha256"][VisaGemmAdapter.ABI] == manifest["files"][VisaGemmAdapter.ABI]["sha256"]

        def run(argv, **kwargs):
            assert argv[1] == "run"
            assert Path(argv[argv.index("--image") + 1]).read_bytes() == artifacts["image"].read_bytes()
            assert Path(argv[argv.index("--registry") + 1]).read_bytes() == artifacts["registry"].read_bytes()
            assert argv[argv.index("--entry") + 1] == "kernel::gemm"
            a = Path(argv[argv.index("--a") + 1]).read_bytes()
            b = Path(argv[argv.index("--b") + 1]).read_bytes()
            assert len(a) == 42 and len(b) == 70
            assert kwargs["cwd"].is_dir() and kwargs["timeout"] == 120
            Path(argv[argv.index("--out") + 1]).write_bytes(bytes(30))
            return SimpleNamespace(returncode=0, stdout='{"backend":"furiosa-opt-rt","completed":true}', stderr="")

        with (patch("platform.system", return_value="Linux"),
              patch("platform.machine", return_value="x86_64"),
              patch("subprocess.run", side_effect=run)):
            preflight(root, manifest)
            with activate(root, manifest) as adapter_class:
                adapter = adapter_class(root, tmp_path, None)
                result = adapter.predict({"seed": 4, "return_output": True})
                assert result["sha256"] == hashlib.sha256(bytes(30)).hexdigest()
                assert base64.b64decode(result["c"]) == bytes(30)
                assert result["shape"] == [3, 5]
                with pytest.raises(ValueError, match="exactly 42"):
                    adapter.predict({"a": "AAAA", "b": "AAAA"})


def test_packager_refuses_invalid_abi_and_unbound_validation(tmp_path, artifacts):
    output = tmp_path / "gemm.fxbx"
    invalid = {**artifacts, "abi": {**artifacts["abi"], "k": True}}
    with pytest.raises(ValueError, match="positive integers"):
        build_package(output, **invalid)
    wrong_entry = {**artifacts, "abi": {**artifacts["abi"], "entry": "another::gemm"}}
    with pytest.raises(ValueError, match="linked Furiosa Opt"):
        build_package(output, **wrong_entry)
    validation = tmp_path / "result.json"
    validation.write_text('{"status":"passed","artifact_sha256":{}}')
    with pytest.raises(ValueError, match="does not bind"):
        build_package(output, **artifacts, validation=validation)
    assert not output.exists()
    build_package(output, **artifacts)
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        build_package(output, **artifacts)
    assert output.read_bytes() == before


def test_packager_refuses_a_different_native_image(tmp_path, artifacts):
    artifacts["image"].write_bytes(b"x" * artifacts["image"].stat().st_size)
    artifacts["link_receipt"]["image_sha256"] = file_digest(artifacts["image"])
    with pytest.raises(ValueError, match="does not match"):
        build_package(tmp_path / "foreign.fxbx", **artifacts)


def test_packager_refuses_a_schedule_from_another_candidate(tmp_path, artifacts):
    artifacts["schedule"].write_text('{"schedule": ["unrelated"]}')
    with pytest.raises(ValueError, match="compiler link receipt"):
        build_package(tmp_path / "unrelated.fxbx", **artifacts)


@pytest.mark.parametrize('adapter_cls', [VisaGemmAdapter, VisaGraphAdapter])
def test_invalid_request_preserves_loaded_fxbx_session(tmp_path, monkeypatch, adapter_cls):
    runtime = pytest.importorskip('fxbex.runtime')
    if 'validate_predict_inputs' not in inspect.getsource(runtime.Session.predict):
        pytest.skip('FuryNo5vISA request validation requires the fxbX pre-dispatch hook')
    adapter = adapter_cls.__new__(adapter_cls)
    adapter.root = adapter.report_dir = tmp_path
    adapter.runner = tmp_path/'runner'
    adapter.resident = None
    adapter.m, adapter.k, adapter.n = 16, 16, 16
    adapter.entry = 'probe::gemm'
    adapter.kernel_count = 1
    adapter.plan = {'inputs': ['x'], 'outputs': ['y'], 'steps': [{}],
                    'values': {'x': {'shape': [16, 16], 'source': 'input'},
                               'y': {'shape': [16, 16], 'source': 'kernel'}}}
    session = runtime.Session.__new__(runtime.Session)
    session._predict_lock = RLock()
    session.failed = False
    session.memory = session.telemetry = None
    session.adapter = adapter
    session.execution = SimpleNamespace(call=lambda operation, function: function())
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        if adapter_cls is VisaGraphAdapter:
            output = Path(argv[argv.index('--output-dir') + 1])/'y.bf16'
        else:
            output = Path(argv[argv.index('--out') + 1])
        output.write_bytes(bytes(512))
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps({
            'backend': 'furiosa-opt-rt', 'completed': True, 'kernels': 1,
            'intermediate_host_transfers': 0,
        }))

    monkeypatch.setattr('subprocess.run', runner)
    nonfinite = base64.b64encode(bytes.fromhex('80ff') + bytes(510)).decode('ascii')
    payload = ({'inputs': {'x': nonfinite}} if adapter_cls is VisaGraphAdapter
               else {'a': nonfinite, 'b': nonfinite})
    for invalid, message in [({'seed': -1}, 'unsigned'), (payload, 'finite BF16')]:
        with pytest.raises(ValueError, match=message):
            session.predict(invalid)
        assert not session.failed
        assert not calls
    assert session.predict({'seed': 0})['completed']
    assert len(calls) == 1
