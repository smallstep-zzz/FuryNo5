"""Bundled Julia-1 choice40 adapter with an explicit two-runtime boundary."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import select
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def prepare_table(table, contract):
    from fxbex.hub import original_checkpoint
    from safetensors import safe_open
    import torch

    checkpoint = original_checkpoint(contract['source_checkpoint'])
    digest = hashlib.sha256()
    with safe_open(str(checkpoint), framework='pt', device='cpu') as source, table.open('xb') as rows:
        values = source.get_slice(contract['embedding_weight']['target'])
        if values.get_dtype() != 'F32' or values.get_shape() != [256000, 384]:
            raise RuntimeError('Published checkpoint embedding table ABI differs')
        for row in range(0, 256000, 4096):
            chunk = values[row:row+4096].to(torch.bfloat16).contiguous()
            if not torch.isfinite(chunk).all().item():
                raise ValueError('Julia embedding table contains nonfinite values')
            raw = chunk.view(torch.uint8).numpy().tobytes()
            digest.update(raw)
            rows.write(raw)
    if digest.hexdigest() != contract['embedding_table_sha256']:
        raise ValueError('Julia BF16 table differs from the verified embedding input')


class NativeEmbedding:
    def __init__(self, root, report_dir, stack, contract, *, table=None, lease=None):
        runner = root/'visa/fury-visa-gather'
        runner.chmod(0o700)
        with ExitStack() as preparation:
            if table is None:
                temp = preparation.enter_context(tempfile.TemporaryDirectory(prefix='julia-embedding-', dir=report_dir))
                table = Path(temp)/'table.bf16'
                prepare_table(table, contract)
            source = [str(runner), '--serve', str(table)]
            env = os.environ.copy()
            if profile_path := env.get('FURYNO5VISA_JULIA_PROFILE'):
                source.append(str(Path(profile_path).resolve()))
                env['FURIOSA_OPT_PROFILE'] = 'info'
            with (report_dir/'visa-embedding.stderr').open('wb') as errors:
                self.worker = subprocess.Popen(source, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=errors, bufsize=0, env=env, cwd=root,
                                               pass_fds=() if lease is None else (lease,))
            stack.callback(self.close)
            if self._receive(6, timeout=180) != b'VISA1\n':
                raise RuntimeError('Unexpected vISA embedding runner protocol')

    def _receive(self, length, *, timeout=30):
        parts = bytearray()
        deadline = time.monotonic() + timeout
        fd = self.worker.stdout.fileno()
        while len(parts) < length:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError('vISA embedding runner timed out')
            got = os.read(fd, length - len(parts))
            if not got:
                raise RuntimeError('vISA embedding runner closed its output')
            parts.extend(got)
        return parts

    def __call__(self, ids):
        import torch

        if (list(ids.shape) != [1, 40] or ids.dtype != torch.int32 or ids.device.type != 'cpu'
                or not ids.is_contiguous()):
            raise ValueError('Julia embedding expects contiguous CPU int32 [1,40]')
        packet = ids.numpy().tobytes()
        if self.worker.stdin.write(packet) != 160:
            raise RuntimeError('vISA embedding runner did not consume the complete request')
        status = self._receive(1)
        if status == b'\x01':
            raise ValueError('Julia embedding token is outside the original checkpoint table')
        if status != b'\x00':
            raise RuntimeError('Unexpected vISA embedding request result')
        return torch.frombuffer(self._receive(30720), dtype=torch.bfloat16).reshape(1, 40, 384)

    def close(self):
        self.worker.stdin.close()
        try:
            self.worker.wait(5)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait(5)
        finally:
            self.worker.stdout.close()


class HandoffAdapter:
    """Serialize reserved device ownership using fresh workers for each runtime."""

    @staticmethod
    def preflight(root, weights_dir=None):
        from .adapter import Adapter as LegacyAdapter

        LegacyAdapter.preflight(root, weights_dir=weights_dir)
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise ValueError('FuryNo5vISA embedding requires the Linux x86_64 RNGD runtime')
        contract = json.loads((root/'visa/julia-bridge.json').read_bytes())
        if contract.get('schema') != 'furyno5.visa-julia-bridge.v1' or contract.get('visa_steps') != 1:
            raise ValueError('Missing Julia-1 vISA embedding contract')
        runner = root/'visa/fury-visa-gather'
        if hashlib.sha256(runner.read_bytes()).hexdigest() != contract['runner_sha256']:
            raise ValueError('Julia vISA embedding runner checksum differs from its bridge contract')
        return contract

    def validate_predict_inputs(self, inputs):
        from .data import sequence, validate_row

        if not isinstance(inputs, dict) or set(inputs) != {'state', 'questions'}:
            raise ValueError('Provide state and questions.')
        questions = inputs['questions']
        if not isinstance(questions, dict) or len(questions) != 1:
            raise ValueError('Julia choice40 requires exactly one question')
        qid, q = next(iter(questions.items()))
        if not isinstance(qid, str) or not qid or not isinstance(q, dict) or q.get('type') != 'choice':
            raise ValueError('Julia choice40 requires a named choice question')
        criteria = q.get('criteria')
        if not isinstance(criteria, dict) or len(criteria) != 3 or any(not isinstance(k, str) or not k for k in criteria):
            raise ValueError('Julia choice40 requires exactly three named choices')
        row = dict(state=inputs['state'], question=q.get('instructions'), type='choice', options=list(criteria.values()))
        validate_row(row, 1)
        item = sequence(self.tokenizer, row, max_length=128, head_length=96, strict=True)
        ids = item['ids']
        if len(ids) > 40 or any(not 0 <= value < 256000 for value in [*ids, self.tokenizer.pad_token_id]):
            raise ValueError('Julia choice40 token range or combined length is invalid')

    def __init__(self, root, report_dir, stack, weights_dir=None):
        from fxbex.settings import npu_lock
        from transformers import AutoTokenizer

        self.root, self.report_dir = Path(root), Path(report_dir)
        self.contract = self.preflight(root, weights_dir=weights_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer', local_files_only=True)
        self.runtime = SimpleNamespace(predict=self._predict_tail)
        self.lease = stack.enter_context(npu_lock())
        directory = stack.enter_context(tempfile.TemporaryDirectory(prefix='julia-embedding-', dir=report_dir))
        self.table = Path(directory)/'table.bf16'
        prepare_table(self.table, self.contract)

    def predict(self, inputs):
        from .typed import predict_typed

        return predict_typed(self, inputs['state'], inputs['questions'])

    def logits(self, rows):
        from .adapter import Adapter as LegacyAdapter

        return LegacyAdapter.logits(self, rows)

    def _predict_tail(self, inputs):
        import torch

        profiled = bool(os.environ.get('FURYNO5VISA_JULIA_PROFILE'))
        if profiled:
            native_started = time.perf_counter_ns()
        with ExitStack() as stack:
            embedding = NativeEmbedding(self.root, self.report_dir, stack, self.contract,
                                        table=self.table, lease=self.lease)
            value = embedding(inputs[0])
        if embedding.worker.returncode:
            raise RuntimeError('Native Julia embedding worker did not release the NPU cleanly')
        if profiled:
            native_finished = time.perf_counter_ns()
        packet = b''.join(x.view(torch.uint8).numpy().tobytes() for x in (value, *inputs[1:]))
        env = {**os.environ, 'FXBEX_NPU_LOCK_FD': str(self.lease)}
        worker = [sys.executable, str(self.root/'visa/julia_tail_worker.py'), str(self.root), str(self.report_dir)]
        if profiled:
            tcl_started = time.perf_counter_ns()
        outcome = subprocess.run(worker, input=packet, capture_output=True, timeout=90, pass_fds=(self.lease,), env=env)
        if profiled:
            self.last_profiled_handoff_ms = {
                'native_worker_start_upload_infer_release': (native_finished-native_started)*1e-6,
                'tcl_worker_start_load_infer_release': (time.perf_counter_ns()-tcl_started)*1e-6,
            }
        if outcome.returncode or len(outcome.stdout) != 12:
            raise RuntimeError('Julia TCL worker failed: ' + outcome.stderr.decode(errors='replace')[-4000:])
        return (torch.frombuffer(bytearray(outcome.stdout), dtype=torch.float32).reshape(1, 3),)
