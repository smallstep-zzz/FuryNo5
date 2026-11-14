import math
import random
import struct
import unittest

from tplmachine.fp32_trig import phase_table, trig_geometry


class FP32TrigTests(unittest.TestCase):
    def test_phase_math_covers_every_normal_exponent(self):
        table = phase_table()
        rng = random.Random(7)
        worst = 0
        for exponent in range(127, 255):
            limbs = table[(exponent-127)*4:(exponent-126)*4]
            coefficient = sum(n << (i*12) for i, n in enumerate(limbs))
            for frac in (0, 1, (1 << 23)-1, *(rng.randrange(1 << 23) for _ in range(16))):
                value = struct.unpack('!f', struct.pack('!I', exponent << 23 | frac))[0]
                phase = (coefficient * ((1 << 23) | frac)) >> 24 & ((1 << 24)-1)
                if phase >= 1 << 23:
                    phase -= 1 << 24
                reduced = phase * (2 * math.pi / (1 << 24))
                worst = max(worst, abs(math.sin(reduced)-math.sin(value)),
                            abs(math.cos(reduced)-math.cos(value)))
        self.assertLess(worst, 8e-7)

    def test_dense_geometry_includes_static_query_batch(self):
        spec = {'shape': [1,300,64], 'stride': [19200,64,1], 'dtype': 'float32'}
        self.assertEqual(trig_geometry([spec], {'operation': 'cos'}), (1,300,64))
        with self.assertRaisesRegex(ValueError, 'dense'):
            trig_geometry([spec | {'stride': [19200,128,2]}], {'operation': 'cos'})
