import itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine.softmax_rules import (
    TARGETS, attributes, build_softmax, compile_softmax, softmax_request,
)
from tplmachine.tcl_layout import _strides

try:
    import torch
except ImportError:
    torch = None


def spec(shape=(2, 3, 8), dtype="float32"):
    return {"shape": list(shape), "stride": list(_strides(shape)), "dtype": dtype}


class SoftmaxGuards(unittest.TestCase):
    def test_large_final_axis_fp32_softmax_coalesces_only_outer_geometry(self):
        metadata = spec((1,16,257,257))
        result = build_softmax([metadata], {'dim': -1})
        self.assertEqual((result.shape,result.dtype), ((1,16,257,257),'float32'))
        self.assertIn('Rows=4112',result.dsl)
        self.assertIn('assert Rows == 4112',result.dsl)
        self.assertIn('packed: [Rows, A3]/f32 = reshape(x)',result.dsl)
        self.assertIn('max_f t[A3] %0',result.dsl)
        self.assertIn('+ t[A3] %3',result.dsl)
        self.assertIn('y: [A0, A1, A2, A3]/f32 = reshape(normalized)',result.dsl)
        for dt,attrs in [('bfloat16',{'dim':-1}),('float32',{'dim':-1,'dtype':'bfloat16'}),
                         ('float32',{'dim':1}),('float32',{'dim':-1,'safe':True})]:
            self.assertNotIn('Rows=',build_softmax([metadata|{'dtype':dt}],attrs).dsl)
        self.assertNotIn('Rows=',build_softmax([spec((1,16,17,17))],{'dim':-1}).dsl)

    def test_accepts_padding_stride_only_on_singleton_axes(self):
        metadata = spec((1, 1, 5, 677))
        attrs = {'dim': -1, 'safe': True}
        program = build_softmax([metadata | {'stride': [5416, 5416, 677, 1]}], attrs)
        self.assertEqual(program, build_softmax([metadata], attrs))
        with self.assertRaises(ValueError):
            build_softmax([metadata | {'stride': [5416, 5416, 678, 1]}], attrs)

    def test_overloads_retain_exact_dim_and_precision_attributes(self):
        operand = object()
        for target in TARGETS:
            option = "half_to_float" if target == "aten._softmax.default" else "dtype"
            safety = {"safe": True} if target == "aten._safe_softmax.default" else {}
            value = "float32" if option == "dtype" else False
            node = SimpleNamespace(target=target, args=(operand, -1, value), kwargs={})
            self.assertEqual(softmax_request(node), ([operand], {"dim": -1, option: value} | safety))
            keyword = SimpleNamespace(target=target, args=(operand,), kwargs={"dim": 1, option: value})
            self.assertEqual(attributes(keyword), {"dim": 1, option: value} | safety)
            for args, kwargs in (((operand, -1, value), {option: value}),
                                 ((operand, -1), {"unknown": 0}),
                                 ((operand,), {}), ((operand, -1, value, None), {})):
                with self.assertRaises(ValueError):
                    attributes(SimpleNamespace(target=target, args=args, kwargs=kwargs))
        with self.assertRaises(ValueError):
            attributes(SimpleNamespace(target="aten._softmax.default", args=(operand, -1), kwargs={}))

    def test_unsupported_inputs_and_attributes_fail_before_compilation(self):
        for shape in ((), (0, 8), (-1, 8), (True, 8), (1, 1, 1, 1, 1, 8)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                build_softmax([spec(shape)], {"dim": -1})
        for change in ({"dtype": "float16"}, {"dtype": "int64"},
                       {"stride": [24, 1, 3]}, {"stride": [24, 8]},
                       {"stride": [24, 8, True]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_softmax([spec() | change], {"dim": -1})
        for attrs in ({}, {"dim": None}, {"dim": [-1]}, {"dim": True},
                      {"dim": 3}, {"dim": -4}, {"dim": 0, "dtype": "float64"},
                      {"dim": 0, "dtype": ""}, {"dim": 0, "dtype": False},
                      {"dim": 0, "half_to_float": True}, {"dim": 0, "half_to_float": 0},
                      {"dim": 0, "dtype": "float32", "half_to_float": False},
                      {"dim": 0, "keepdim": True}):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                build_softmax([spec()], attrs)
        for operands in ([], [spec(), spec()]):
            with self.assertRaises(ValueError):
                build_softmax(operands, {"dim": -1})
        with self.assertRaisesRegex(ValueError, "budget"):
            build_softmax([spec((4096, 4096))], {"dim": -1})

    def test_source_keeps_stable_fp32_pipeline_and_explicit_rounding(self):
        for input_dtype, output_dtype in itertools.product(("bfloat16", "float32"), repeat=2):
            program = build_softmax([spec(dtype=input_dtype)], {"dim": -1, "dtype": output_dtype})
            instructions = ("typecast_to=f32", "max_f t[A2] %0", "%0 - %1", "exp %2",
                            "+ t[A2] %3", "%3 / %4")
            offsets = [program.dsl.index(x) for x in instructions]
            self.assertEqual(offsets, sorted(offsets))
            self.assertIn("write.to([A0, A1, A2]/" + {"bfloat16": "bf16", "float32": "f32"}[output_dtype] + ")", program.dsl)
            self.assertEqual("rounded:" in program.dsl, input_dtype == "float32" and output_dtype == "bfloat16")
            self.assertEqual(program.dsl.count("tk.ReduceByVe("), 1)
            self.assertEqual(program.dtype, output_dtype)
        vector = build_softmax([spec((8,))], {"dim": 0})
        self.assertEqual(vector.shape, (8,))
        self.assertNotIn("[]/", vector.dsl)
        positive = build_softmax([spec()], {"dim": 2})
        self.assertEqual(positive, build_softmax([spec()], {"dim": -1}))

    def test_edf_export_uses_shared_public_source_compiler(self):
        contract = {"compilation": "completed"}
        attrs = {"dim": -1, "dtype": "float32"}
        with patch("tplmachine.tcl_compiler.compile_source", return_value=SimpleNamespace(contract=contract)) as compile:
            self.assertIs(compile_softmax([spec(dtype="bfloat16")], attrs, artifact_root="/tmp/artifacts"), contract)
        source, base = compile.call_args.args
        self.assertEqual(source, build_softmax([spec(dtype="bfloat16")], attrs).dsl)
        self.assertEqual(base["inputs"][0]["name"], "p0")
        self.assertEqual(base["inputs"][0]["user_index"], 0)
        self.assertEqual(base["outputs"], [spec() | {"name": "y"}])
        self.assertEqual(base["source_identity"]["attributes"], attrs)
        self.assertEqual(compile.call_args.kwargs, {"artifact_root": "/tmp/artifacts"})
        # The rule owns static source only; numerical execution stays in the EDF.
        source = Path(__import__("tplmachine.softmax_rules", fromlist=["__file__"]).__file__).read_text()
        for forbidden in ("import torch", ".cpu(", "CompileModule", "torch.softmax", "TclModule"):
            self.assertNotIn(forbidden, source)


@unittest.skipIf(torch is None, "optional PyTorch")
class SoftmaxMetadata(unittest.TestCase):
    def test_rank_axis_and_dtype_classes_match_torch(self):
        for shape in ((8,), (2, 8), (2, 3, 8), (2, 3, 4, 8), (1, 2, 3, 4, 8)):
            for input_dtype, output_dtype, dim in itertools.product(
                    (torch.bfloat16, torch.float32), (None, torch.bfloat16, torch.float32),
                    range(-len(shape), len(shape))):
                tensor = torch.empty(shape, dtype=input_dtype)
                expected = torch.softmax(tensor, dim, dtype=output_dtype)
                attrs = {"dim": dim, "dtype": str(output_dtype).removeprefix("torch.")} if output_dtype is not None else {"dim": dim}
                program = build_softmax([spec(shape, str(input_dtype).removeprefix("torch."))], attrs)
                self.assertEqual(program.shape, tuple(expected.shape))
                self.assertEqual(program.dtype, str(expected.dtype).removeprefix("torch."))

    def test_exported_overloads_share_one_rule(self):
        class Softmax(torch.nn.Module):
            def forward(self, x):
                return torch.softmax(x, -1, dtype=torch.float32)

        class InternalSoftmax(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._softmax.default(x, 0, False)

        for model in (Softmax(), InternalSoftmax()):
            exported = torch.export.export(model, (torch.ones(2, 8, dtype=torch.bfloat16),), strict=False)
            node = next(n for n in exported.graph.nodes if str(n.target) in TARGETS)
            operands, attrs = softmax_request(node)
            value = operands[0].meta["val"]
            program = build_softmax([spec(tuple(value.shape), str(value.dtype).removeprefix("torch."))], attrs)
            self.assertEqual(program.dtype, str(node.meta["val"].dtype).removeprefix("torch."))


if __name__ == "__main__":
    unittest.main()
