"""Fused visible-FP32 routing under a proven TopK index bound; no int64 liveouts."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
import traceback


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def routing_source(index_storage):
    element = {'int32':'i32','int16':'i16'}[index_storage]
    extension = '''    checked: [I]/i32 = tk.Elementwise(
        %0 = read(flat_index)
        %1 = ve.exec(%0 +_fxp i0)
        write.to([I]/i32)
    )
''' if index_storage == 'int16' else ''
    selected_index = 'checked' if extension else 'flat_index'
    return f'''def route32<B=1, N=24000, I=300, K=300, C=4, Cols=4, One=1>(
    boxes: [B, K, C]/f32,
    lut: [N, Cols]/i32,
    index: [B, I]/{element},
    One: Axis
) -> [B, I, C]/f32, [B, I, One]/f32:
    assert B == 1
    assert N == 24000
    assert I == 300
    assert K == 300
    assert C == 4
    assert Cols == 4
    assert One == 1
    flat_index: [I]/{element} = reshape(index)
{extension}    selected: [I, Cols]/i32 = gather(lut, {selected_index}, N)
    q_column: [I, One]/i32 = slice(selected, Cols, 0)
    q_dense: [I, One]/i32 = tk.TensorOperation(
        %0 = read(q_column)
        write.to([I, One]/i32)
    )
    q: [I]/i32 = reshape(q_dense)
    r_column: [I, One]/i32 = slice(selected, Cols, 1)
    r_dense: [I, One]/i32 = tk.TensorOperation(
        %0 = read(r_column)
        write.to([I, One]/i32)
    )
    box_rows: [K, C]/f32 = reshape(boxes)
    box_words: [K, C]/i32 = transmute(box_rows)
    selected_box_words: [I, C]/i32 = gather(box_words, q, K)
    dense_box_words: [I, C]/i32 = tk.TensorOperation(
        %0 = read(selected_box_words)
        write.to([I, C]/i32)
    )
    box_values: [I, C]/f32 = transmute(dense_box_words)
    label_values: [I, One]/f32 = transmute(r_dense)
    box_output: [B, I, C]/f32 = reshape(box_values)
    label_output: [B, I, One]/f32 = reshape(label_values)
    return box_output, label_output
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index-storage', choices=('int32','int16'), default='int32')
    producer = parser.add_mutually_exclusive_group()
    producer.add_argument('--topk-source', action='store_true')
    producer.add_argument('--external-int32', action='store_true', help='Diagnostic only: bypass original int64 input boundary')
    parser.add_argument('--nan-controls', action='store_true', help='Also test copying quiet-NaN payload bits')
    args = parser.parse_args()
    if args.external_int32 and args.index_storage != 'int32':
        parser.error('--external-int32 requires --index-storage int32')
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(status='preflight',compiler_submissions=0,outer_runtime_calls_per_inference=1,
        scope='fused FP32 box/label outputs only; no generic int64 payload or liveout support claim',
        index_storage=args.index_storage,topk_source=args.topk_source,
        external_int32_diagnostic_only=args.external_int32,nan_controls=args.nan_controls)

    def save():
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')

    save()
    phase = 'compile'
    try:
        packet = json.loads(args.packet.read_text())
        if (packet.get('status') != 'passed' or packet.get('original_cpu_chain_exact') is not True
                or packet.get('exhaustive_indices') != 24000 or packet['topk']['shape'] != [1,300]
                or packet['divisor_quotient'] != 80 or packet['divisor_remainder'] != 80):
            raise ValueError('Requires the exact original24000-index/80-divisor CPU proof')
        bindings = packet['bindings']
        if len(bindings) != 2 or any(binding['kind'] != 'InputKind.BUFFER'
                or binding['persistent'] is not True or binding['shape'] != []
                or binding['dtype'] != 'torch.int64' or binding['value'] != 80
                or binding['version'] != 0 or binding['requires_grad'] for binding in bindings.values()):
            raise ValueError('Frozen original scalar buffer provenance/version differs')
        tables_path = Path(packet['tables'])
        if digest(tables_path) != packet['tables_sha256']:
            raise ValueError('Verified original-chain table checksum differs')
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(2)
        tables = load_file(str(tables_path),device='cpu')
        q64, r64 = tables['quotient'], tables['remainder']
        if any(value.dtype != torch.int64 or tuple(value.shape) != (24000,) or value.requires_grad for value in (q64,r64)):
            raise ValueError('Original quotient/remainder tables must be frozen int64[24000]')
        domain = torch.arange(24000,dtype=torch.int64)
        if not torch.equal(q64,domain//80) or not torch.equal(r64,domain % 80):
            raise ValueError('Table values differ from exhaustively verified domain')
        lut = torch.zeros(24000,4,dtype=torch.int32)
        lut[:,0] = q64.to(torch.int32)
        lut[:,1] = r64.to(torch.float32).view(torch.int32)
        physical_dtype = getattr(torch,args.index_storage)

        def check_indices(index):
            if index.dtype != torch.int64 or tuple(index.shape) != (1,300):
                raise ValueError('Logical routing indices must be int64[1,300]')
            if int(index.min()) < 0 or int(index.max()) >= 24000:
                raise ValueError('Routing index outside proven0..23999 domain')
            if not torch.equal(index.to(physical_dtype).to(torch.int64),index):
                raise ValueError('Physical integer narrowing is not lossless')

        base_index = (torch.arange(300,dtype=torch.int64)*79 % 24000).reshape(1,300)
        base_index[0,:9] = torch.tensor([0,1,79,80,81,160,23999,23998,0],dtype=torch.int64)
        for invalid in (-1,24000):
            bad = base_index.clone()
            bad[0,0] = invalid
            try:
                check_indices(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid external domain was not rejected')
        boxes = (torch.arange(1200,dtype=torch.float32)-600).reshape(1,300,4)/16
        words = [0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000]
        signed = lambda value:value if value < 2**31 else value-2**32
        boxes.view(torch.int32).reshape(-1)[:8] = torch.tensor([signed(value) for value in words],dtype=torch.int32)
        if not bool(torch.isfinite(boxes).all()):
            raise ValueError('Finite control boxes unexpectedly contain NaN/Inf')
        box_cases = [boxes.clone(),boxes.flip(-2).contiguous()]
        if args.nan_controls:
            special = boxes.clone()
            special.view(torch.int32).reshape(-1)[8:10] = torch.tensor([signed(0x7fc01234),signed(0xffc05678)],dtype=torch.int32)
            box_cases.append(special)
        inputs, references, descriptions = [], [], []
        with torch.no_grad():
            for case_index,box in enumerate(box_cases):
                if box.dtype != torch.float32 or tuple(box.shape) != (1,300,4) or box.requires_grad:
                    raise ValueError('Routing boxes must be frozen FP32[1,300,4]')
                if args.topk_source:
                    selected = list(dict.fromkeys([0,1,79,80,81,160,23999,23998]+[(i*79) % 24000 for i in range(310)]))[:300]
                    value = torch.zeros(1,24000,dtype=torch.float32)
                    value[0,torch.tensor(selected,dtype=torch.int64)] = torch.arange(300,0,-1,dtype=torch.float32)
                    logical_index = torch.topk(value,300,dim=-1).indices
                else:
                    logical_index = base_index.clone() if case_index != 1 else base_index.flip(-1).contiguous()
                    value = logical_index.to(torch.int32) if args.external_int32 else logical_index.clone()
                expected_type = torch.float32 if args.topk_source else (torch.int32 if args.external_int32 else torch.int64)
                expected_shape = (1,24000) if args.topk_source else (1,300)
                if value.dtype != expected_type or tuple(value.shape) != expected_shape or value.requires_grad:
                    raise ValueError('Logical index/score input contract differs')
                check_indices(logical_index)
                q = torch.index_select(q64,0,logical_index.reshape(-1))
                r = torch.index_select(r64,0,logical_index.reshape(-1))
                expected_boxes = torch.index_select(box.reshape(300,4),0,q).reshape(1,300,4)
                expected_labels = r.to(torch.float32).reshape(1,300,1)
                inputs.append((box,value))
                references.append((expected_boxes.clone(),expected_labels.clone()))
                descriptions.append(dict(case=case_index,quiet_nan_payloads=case_index == 2,
                                         signed_zero_subnormal_controls=True,index_min=int(logical_index.min()),
                                         index_max=int(logical_index.max()),duplicates=not args.topk_source))
        # No table math or numeric float casts occur in the NPU routing kernel.
        report.update(packet_sha256=digest(args.packet),packet_provenance=packet,cases=descriptions,
            cpu_oracle='original int64Q/R lookup, int64 box indexing, original explicitR-to-FP32 cast; frozen before SDK import',
            physical_narrowing='explicit lossless integer-only under0<=index<24000<32768',
            lut_shape=[24000,4],lut_dtype='int32',lut_bytes=lut.numel()*lut.element_size(),
            logical_int64_index_boundary_present=not args.external_int32)
        save()
        box = boxes = special = value = bad = logical_index = q = r = expected_boxes = expected_labels = domain = None
        import furiosa.torch as sdk
        from furiosa.torch.profiler import Profiler
        from fxbex.settings import npu_lock, delegate_npu_lock
        from tplmachine.evidence import coverage

        sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        report['compiler_options'] = dict(implicit_type_casting=False,implicit_type_casting_all_activation=False,
                                         fusion=8,mesh='Single',cpu_fallback=False)
        source = routing_source(args.index_storage)
        (args.output/'route32.tcl').write_text(source)

        class Route(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('lut',lut)
                self.kernel = sdk.TclModule(source)
                self.topk_source = args.topk_source
                self.physical_dtype = physical_dtype

            def forward(self, boxes, value):
                logical = torch.topk(value,300,dim=-1).indices if self.topk_source else value
                physical = logical.to(self.physical_dtype)
                return self.kernel(boxes,self.lut,physical)

        model = Route().eval().requires_grad_(False)

        def assert_bits(actual,expected):
            if not isinstance(actual,(tuple,list)) or len(actual) != 2:
                raise AssertionError('Expected only two visible FP32 outputs')
            for found,oracle in zip(actual,expected,strict=True):
                if (found.dtype != torch.float32 or found.shape != oracle.shape
                        or not torch.equal(found.contiguous().view(torch.int32),oracle.contiguous().view(torch.int32))):
                    raise AssertionError('Routed FP32 payload bits differ (no tolerance relaxation)')

        def execute():
            nonlocal phase, model, lut, q64, r64
            compiled = exported = actual = expected = device_outputs = device_args = None
            resident = []
            device = torch.device('furiosa:0')
            try:
                report['status'] = 'compiling'
                save()
                exported = torch.export.export(model,inputs[0],strict=False)
                report['bindings'] = [dict(kind=str(spec.kind),name=spec.arg.name,target=spec.target) for spec in exported.graph_signature.input_specs]
                report['submitted_ops'] = [str(node.target) for node in exported.graph.nodes if node.op == 'call_function']
                (args.output/'graph.py').write_text(exported.graph_module.code)
                started = perf_counter()
                report['compiler_submissions'] += 1
                compiled = sdk.CompileModule.from_exported(exported,compiler_config=sdk.config.CompilerConfig(
                    implicit_type_casting=False,implicit_type_casting_all_activation=False))
                report['compile_seconds'] = perf_counter()-started
                phase = 'runtime'
                report['status'] = 'runtime_validation'
                save()
                compiled.to(device)
                resident = [tuple(value.to(device) for value in sample) for sample in inputs]
                for device_args,expected in zip(resident,references,strict=True):
                    device_outputs = compiled(*device_args)
                    actual = tuple(value.cpu() for value in device_outputs)
                    assert_bits(actual,expected)
                trace_path = args.output/'trace.json'
                with Profiler(str(trace_path)):
                    sleep(.08)
                    device_outputs = compiled(*resident[0])
                    actual = tuple(value.cpu() for value in device_outputs)
                    sdk.current_stream(device).synchronize()
                    sleep(.03)
                assert_bits(actual,references[0])
                events = json.loads(trace_path.read_text())['traceEvents']
                evidence = coverage(events,1)
                cpu = sum(event.get('name') == 'run_by_cpu' for event in events)
                report.update(trace=evidence,cpu_fallback=cpu)
                if not evidence['npu_tasks'] or evidence['unknown_graphs'] or cpu:
                    raise RuntimeError('Official trace failed NPU/fallback coverage')
                report.update(status='passed',exact_fp32_output_bits=True,int64_liveouts_supported=False,
                              bounded_i64_index_narrowing_passed=not args.external_int32)
            finally:
                compiled = exported = actual = expected = device_outputs = device_args = model = None
                lut = q64 = r64 = None
                resident.clear()
                inputs.clear()
                references.clear()
                tables.clear()
                box_cases.clear()
                if sys.exc_info()[2] is not None:
                    traceback.clear_frames(sys.exc_info()[2])
                gc.collect()
                if phase == 'runtime':
                    sdk.current_stream(device).synchronize()

        with torch.no_grad(),npu_lock() as lease,delegate_npu_lock(lease):
            execute()
        save()
        return 0
    except Exception as error:
        report.update(status=phase+'_failed',error_type=type(error).__name__,error=str(error)[-7000:])
        (args.output/'traceback.log').write_text(traceback.format_exc())
        save()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
