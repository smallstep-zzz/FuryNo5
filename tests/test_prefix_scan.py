import unittest

from tplmachine.prefix_scan import build_int32_prefix_scan, build_prefix_scan


def spec(shape=(1, 16, 1, 64)):
    from tplmachine.tcl_layout import _strides
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'}


class PrefixScanTests(unittest.TestCase):
    def test_modular_int32_scan_keeps_each_limb_in_signed_range(self):
        value = spec((2, 32768)) | {'dtype': 'int32'}
        scan = build_int32_prefix_scan([value], {'dim': -1})
        self.assertEqual((scan.shape, scan.dtype, scan.dim), ((2, 32768), 'int32', 1))
        self.assertEqual(scan.dsl.count('cumsum t[A1]'), 2)
        for incompatible in (spec(), spec((1, 32769)) | {'dtype': 'int32'}):
            with self.assertRaises(ValueError):
                build_int32_prefix_scan([incompatible], {'dim': -1})

    def test_factory_keeps_axis_and_precision_hypotheses_explicit(self):
        native = build_prefix_scan(spec(), {'dim': -1})
        wide = build_prefix_scan(spec(), {'dim': 3, 'strategy': 'wide'})
        self.assertEqual(native.dim, 3)
        self.assertEqual(native.shape, (1, 16, 1, 64))
        self.assertFalse(native.qualified)
        self.assertFalse(wide.qualified)
        self.assertIn('ve.exec(cumsum t[C] %0)', native.dsl)
        self.assertNotIn('typecast_to', native.dsl)
        self.assertIn('typecast_to=f64', wide.dsl)
        self.assertNotIn('bf16', native.dsl+wide.dsl)

    def test_rejects_unqualified_dtype_layout_dimension_and_budget(self):
        cases = [(spec()|{'dtype': 'bfloat16'}, {'dim': 3}),
                 (spec()|{'stride': [1024, 1, 64, 16]}, {'dim': 3}),
                 (spec(), {'dim': True}), (spec(), {'dim': 4}),
                 (spec(), {'dim': 3, 'dtype': 'float64'}),
                 (spec(), {'dim': 3, 'strategy': 'compensated'}),
                 (spec((1, 16, 1, 65)), {'dim': 3}),
                 (spec((8192, 64)), {'dim': 1})]
        for tensor, attrs in cases:
            with self.subTest(tensor=tensor, attrs=attrs), self.assertRaises(ValueError):
                build_prefix_scan(tensor, attrs)

    def test_mechanical_oracles_distinguish_cpu_precision_and_overflow_recovery(self):
        import torch
        from tests.hardware.probe_prefix_scan_accuracy import oracle_cases, serial_fp64, exact_mask
        values = dict(oracle_cases())
        for value in values.values():
            self.assertTrue(exact_mask(serial_fp64(value), torch.cumsum(value, -1)).all())
        for name in ('cancellation', 'fp64_tail'):
            self.assertEqual(torch.cumsum(values[name], -1)[0, 0, 0, -1].item(), 1.)
        self.assertEqual(torch.cumsum(values['fp64_rounding_not_exact_sum'], -1)[0, 0, 0, -1].item(), 0.)
        self.assertEqual(torch.cumsum(values['overflow_recover'], -1)[0, 0, 0, -1].item(), 1.)
        self.assertTrue(torch.isfinite(torch.cumsum(values['future_nan'], -1)[..., :32]).all())

    def test_software_fp64_cpu_model_and_compensation_are_distinct_contracts(self):
        import torch
        from tests.hardware.probe_prefix_scan_accuracy import (oracle_cases, serial_integer_fp64,
                                                              compensated_fp32, exact_mask)
        values = dict(oracle_cases())
        for name, value in values.items():
            with self.subTest(case=name):
                self.assertTrue(exact_mask(serial_integer_fp64(value), torch.cumsum(value, -1)).all())
        sample = values['fp64_rounding_not_exact_sum']
        self.assertEqual(compensated_fp32(sample)[0, 0, 0, -1].item(), 1.)
        self.assertEqual(torch.cumsum(sample, -1)[0, 0, 0, -1].item(), 0.)

    def test_i32_limb_dag_matches_all_special_value_oracles_without_overflow(self):
        import torch
        from tplmachine.fp64_scan_integer import evaluate_integer_scan
        from tests.hardware.probe_prefix_scan_accuracy import oracle_cases, exact_mask
        for name,value in oracle_cases():
            with self.subTest(case=name):
                self.assertTrue(exact_mask(evaluate_integer_scan(value),torch.cumsum(value,-1)).all())

    def test_i32_limb_dag_matches_thousands_of_generated_finite_streams(self):
        import torch
        from tplmachine.fp64_scan_integer import evaluate_integer_scan
        from tests.hardware.probe_prefix_scan_accuracy import exact_mask
        gen = torch.Generator().manual_seed(19073)
        raw = torch.randint(-(1 << 31),1 << 31,(2048,64),generator=gen,dtype=torch.int64)
        # Map exponent255 into finite254; preserve sign, zeros and all mantissas.
        raw = torch.where(((raw >> 23) & 255) == 255,raw ^ (1 << 23),raw)
        value = raw.int().view(torch.float32)
        self.assertTrue(exact_mask(evaluate_integer_scan(value),torch.cumsum(value,-1)).all())

    def test_i32_limb_dag_rounds_then_cancels_constructed_53bit_states(self):
        import torch
        from tplmachine.fp64_scan_integer import evaluate_integer_scan
        from tests.hardware.probe_prefix_scan_accuracy import adversarial_finite_streams, exact_mask
        value = adversarial_finite_streams()
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(exact_mask(evaluate_integer_scan(value),torch.cumsum(value,-1)).all())

    def test_chunk4_state_abi_preserves_full_axis_precision_and_special_state(self):
        import torch
        from tplmachine.fp64_scan_integer import evaluate_integer_chunk
        from tests.hardware.probe_prefix_scan_accuracy import oracle_cases, exact_mask
        for name,value in oracle_cases():
            state,parts = None,[]
            for start in range(0,64,4):
                result,state = evaluate_integer_chunk(value[...,start:start+4].contiguous(),state)
                self.assertEqual(state.dtype,torch.int32)
                self.assertEqual(tuple(state.shape),(5,16))
                parts.append(result)
            with self.subTest(case=name):
                self.assertTrue(exact_mask(torch.cat(parts,-1),torch.cumsum(value,-1)).all())

    def test_i32_limb_factory_has_no_floating_arithmetic_or_runtime_i64(self):
        from tplmachine.fp64_scan_integer import build_integer_prefix_scan
        program = build_integer_prefix_scan(spec((16,4)),{'dim':1})
        self.assertFalse(program.qualified)
        self.assertIn('bits: [R, C]/i32 = transmute(packed)',program.dsl)
        self.assertIn('floats: [R, C]/f32 = transmute(copied)',program.dsl)
        self.assertNotIn('/i64',program.dsl)
        self.assertNotIn('cumsum t[',program.dsl)
        self.assertNotIn('+_f ',program.dsl)
        for attrs in ({'dim':0},{'dim':1,'strategy':'native'}):
            with self.assertRaises(ValueError):build_integer_prefix_scan(spec((16,4)),attrs)
        with self.assertRaises(ValueError):build_integer_prefix_scan(spec((16,64)),{'dim':1})

    def test_stateful_factory_has_explicit_private_i32_state_and_two_outputs(self):
        from tplmachine.fp64_scan_integer import build_integer_prefix_chunk
        program = build_integer_prefix_chunk(spec((1,16,1,4)),{'dim':3})
        self.assertEqual(program.state_shape,(5,16))
        self.assertFalse(program.qualified)
        self.assertEqual(program.state_provenance,'inputless_zero_preparation_or_previous_chunk_output')
        self.assertIn('state: [Five, R]/i32',program.dsl)
        self.assertIn('-> [A0, A1, A2, A3]/f32, [Five, R]/i32:',program.dsl)
        self.assertIn('return y, finalstate',program.dsl)

    def test_limb_states_match_binary64_bits_after_each_add(self):
        from tests.hardware.probe_prefix_scan_integer import check_fp64_states
        from tests.hardware.probe_prefix_scan_accuracy import adversarial_finite_streams, oracle_cases
        count = check_fp64_states(adversarial_finite_streams(256))
        self.assertEqual(count,256*64)
        for name,value in oracle_cases():
            with self.subTest(case=name):check_fp64_states(value)

    def test_packed_add_keeps_every_condition_on_a_materialized_input(self):
        import re
        from tplmachine.fp64_scan_integer import build_packed_integer_add
        program = build_packed_integer_add(16)
        reads,conditions = set(),0
        for line in program.dsl.splitlines():
            if '= tk.Elementwise(' in line:reads = set()
            read = re.search(r'(%\d+) = read\(',line)
            if read:reads.add(read[1])
            condition = re.search(r've.exec\(if (%\d+)',line)
            if condition:
                self.assertIn(condition[1],reads)
                conditions += 1
        self.assertGreater(conditions,0)
        self.assertFalse(program.qualified)


if __name__ == '__main__':unittest.main()
