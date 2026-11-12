"""CPU semantic/admission checks; EDF compilation and NPU evidence are separate."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

from tplmachine.attention_mask import (
    build_attention_mask, collect_attention_masks, compile_attention_mask,
)


@unittest.skipIf(torch is None, 'optional PyTorch')
class AttentionMaskTests(unittest.TestCase):
    def capture(self, *, dtype=None, mask_dtype=None, causal=False, reverse=False,
                escape=False, static_escape=False, false_guard=False,use_to_dtype=False,queries=3):
        dtype = dtype or torch.bfloat16
        mask_dtype = mask_dtype or torch.int32

        class Mask(torch.nn.Module):
            def forward(self, mask):
                b, k = mask.shape
                boolean = mask.to(torch.bool) if use_to_dtype else torch.ops.aten._to_copy.default(
                    mask, dtype=torch.bool, device=torch.device('cpu'))
                batch = torch.arange(b).view(b, 1, 1, 1)
                key = torch.arange(k).view(1, 1, 1, k)
                if reverse:
                    key = (k-1)-key
                query = torch.arange(queries).view(1, 1, queries, 1)
                guard = query.new_ones([], dtype=torch.bool) & (
                    key <= query if causal else query >= (1 if false_guard else 0))
                condition = (guard & boolean[batch, key]).expand(b, -1, queries, k)
                result = torch.ops.aten.where.ScalarOther(
                    condition, torch.zeros([], dtype=dtype), torch.finfo(dtype).min)
                if escape:
                    return result, boolean
                if static_escape:
                    return result, key
                return result

        mask = torch.tensor([[0, 1, -1, 2147483647],
                             [-2147483648, 0, 2, -2]], dtype=mask_dtype)
        ep = torch.export.export(Mask(), (mask,), strict=False)
        return ep, mask

    def test_exact_indexed_mask_is_one_closed_integer_to_float_region(self):
        for dtype in (torch.bfloat16, torch.float32):
            ep, mask = self.capture(dtype=dtype)
            records, consumed = collect_attention_masks(ep.graph)
            self.assertEqual(len(records), 1)
            root, record = next(iter(records.items()))
            self.assertEqual(record['specs'][0]['dtype'], 'int32')
            self.assertEqual(record['output_spec']['shape'], [2, 1, 3, 4])
            self.assertEqual(record['attributes']['dtype'], str(dtype).removeprefix('torch.'))
            self.assertEqual(consumed, {n for n in ep.graph.nodes if n.op == 'call_function'} - {root})
            expected = torch.where(mask[:, None, None, :].ne(0).expand(2, 1, 3, 4),
                                   torch.zeros([], dtype=dtype), torch.finfo(dtype).min)
            self.assertTrue(torch.equal(ep.module()(mask), expected))
            source = build_attention_mask(record['specs'], record['attributes'])
            self.assertIn('p0: [B, K]/i32', source)
            self.assertIn('if %1 != i0', source)
            self.assertNotIn('/bool', source)

    def test_causal_padding_mask_is_one_closed_region_with_exact_coordinate_proof(self):
        for dtype, queries in ((torch.bfloat16, 1), (torch.bfloat16, 3), (torch.float32, 6)):
            ep, mask = self.capture(dtype=dtype, causal=True, queries=queries)
            records, consumed = collect_attention_masks(ep.graph)
            self.assertEqual(len(records), 1)
            root, record = next(iter(records.items()))
            self.assertTrue(record['attributes']['causal'])
            self.assertEqual(consumed, {n for n in ep.graph.nodes if n.op == 'call_function'} - {root})
            for changed in (mask, torch.zeros_like(mask), -mask):
                lower = torch.arange(queries).reshape(1, 1, queries, 1) >= torch.arange(4)
                expected = torch.where(lower & changed[:, None, None, :].ne(0),
                                       torch.zeros([], dtype=dtype), torch.finfo(dtype).min)
                torch.testing.assert_close(ep.module()(changed), expected, atol=0, rtol=0)
            source = build_attention_mask(record['specs'], record['attributes'])
            self.assertIn('causal: [Q, K]/i32', source)
            self.assertNotIn('/bool', source)

    def test_reordered_and_escaping_masks_remain_unconsumed(self):
        for options in ({'false_guard': True}, {'reverse': True}, {'escape': True},
                        {'causal': True, 'reverse': True}, {'causal': True, 'escape': True},
                        {'mask_dtype': torch.int64}):
            with self.subTest(options=options):
                ep, _ = self.capture(**options)
                self.assertEqual(collect_attention_masks(ep.graph), ({}, set()))

    def test_cast_aliases_share_the_common_attribute_parser(self):
        for use_to_dtype in (False,True):
            ep,_=self.capture(use_to_dtype=use_to_dtype)
            records,_=collect_attention_masks(ep.graph)
            self.assertEqual(len(records),1)

    def test_shared_static_indices_survive_the_region(self):
        ep, _ = self.capture(static_escape=True)
        records, consumed = collect_attention_masks(ep.graph)
        self.assertEqual(len(records), 1)
        output = next(n for n in ep.graph.nodes if n.op == 'output')
        escaping_key = output.args[0][1]
        self.assertNotIn(escaping_key, consumed)
        for operand in escaping_key.all_input_nodes:
            self.assertNotIn(operand, consumed)

    def test_inverted_key_padding_uses_existing_bias_compiler(self):
        from tplmachine.graph_capture import capture_for_export

        class Mask(torch.nn.Module):
            def forward(self, mask):
                hidden = ~mask.bool()
                zero = torch.zeros_like(hidden, dtype=torch.float32)
                return zero.masked_fill(hidden, -float('inf')), zero.masked_fill(hidden, -5.)

        mask = torch.tensor([[0, -1, 1, 0]], dtype=torch.int32)
        ep = capture_for_export(Mask(), (mask,))
        records, consumed = collect_attention_masks(ep.graph)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r['attributes']['rank2'] for r in records.values()))
        self.assertEqual(consumed, {n for n in ep.graph.nodes if n.op == 'call_function'} - set(records))
        record = next(iter(records.values()))
        self.assertIn('-> [B, K]/f32', build_attention_mask(record['specs'], record['attributes']))

    def test_metadata_mismatch_and_bounded_proofs_fail_closed(self):
        ep, _ = self.capture()
        self.assertEqual(collect_attention_masks(ep.graph, max_elements=8), ({}, set()))
        root = next(n for n in ep.graph.nodes if str(n.target) == 'aten.where.ScalarOther')
        root.meta['val'] = torch.empty(2, 1, 1, 4, dtype=torch.bfloat16)
        self.assertEqual(collect_attention_masks(ep.graph), ({}, set()))

    def test_compile_contract_has_one_integer_input_and_one_float_output(self):
        ep, _ = self.capture()
        record = next(iter(collect_attention_masks(ep.graph)[0].values()))
        token = {'compiled': True}
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract=token)) as compiler:
            self.assertIs(compile_attention_mask(record['specs'], record['attributes']), token)
        contract = compiler.call_args.args[1]
        self.assertEqual([x['dtype'] for x in contract['inputs']], ['int32'])
        self.assertEqual([x['dtype'] for x in contract['outputs']], ['bfloat16'])
        self.assertEqual(contract['outputs'][0]['stride'], [12, 12, 4, 1])


if __name__ == '__main__':
    unittest.main()
