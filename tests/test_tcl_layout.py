"""Static layout planning tests; actual EDF/NPU acceptance is a separate gate."""
import unittest
from tplmachine.tcl_layout import build_layout


class StaticLayout(unittest.TestCase):
    @staticmethod
    def crop_operations(height, width, step=1):
        count = len(range(1, height-1, step)) * len(range(2, width, step))
        return [{'op':'slice','dim':2,'start':1,'end':height-1,'step':step},
                {'op':'contiguous'},
                {'op':'slice','dim':3,'start':2,'end':width,'step':step},
                {'op':'contiguous'}, {'op':'permute','dims':[0,2,3,1]},
                {'op':'contiguous'}, {'op':'view','shape':[count,16]}]

    def test_spatial_crop_rows_matches_retained_hotspot_abi(self):
        for step in (1, 2):
            ops = self.crop_operations(79, 162, step)
            result = build_layout((1,16,79,162),'float32',ops)
            self.assertEqual(result.output_shape,tuple(ops[-1]['shape']))
            self.assertEqual(result.output_stride,(16,1))
            self.assertTrue(result.logical_contiguous)
            self.assertEqual(result.dsl.count('= gather('),1)
            self.assertEqual(result.dsl.count('= tk.TensorOperation('),2)
            self.assertIn('arange(start=162, 12636, step='+str(step*162)+')',result.dsl)
            self.assertNotIn(']/f32 = slice(',result.dsl)

    def test_spatial_crop_fast_path_preserves_other_contracts_and_validation(self):
        from tplmachine.tcl_layout import _spatial_crop_rows
        shape = (1,16,79,162)
        ops = self.crop_operations(79,162)
        for dims,dtype,operations in ((shape,'bf16',ops),((2,16,79,162),'f32',ops),
                ((1,1,79,162),'f32',ops),((1,32,79,162),'f32',ops),
                ((1,16,1024,1024),'f32',ops),(shape,'f32',ops+[{'op':'alias'}])):
            self.assertIsNone(_spatial_crop_rows(dims,dtype,operations))
        for change in ({'dim':2.0},{'step':True},{'extra':1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_layout(shape,'float32',[ops[0]|change,*ops[1:]])
        with self.assertRaises(ValueError):
            build_layout(shape,'float32',[*ops[:-1],{'op':'view','shape':[1,16]}])

    def test_spatial_repeat_pair_uses_integer_indices_and_preserves_dense_value_contract(self):
        operations = [{'op':'repeat_interleave','dim':2,'repeats':2},
                      {'op':'repeat_interleave','dim':3,'repeats':2}]
        for shape in ((1,256,20,20),(1,128,40,40),(2,64,25,33)):
            with self.subTest(shape=shape):
                result = build_layout(shape,'float32',operations)
                self.assertEqual(result.input_shape,shape)
                self.assertEqual(result.output_shape,(*shape[:2],shape[2]*2,shape[3]*2))
                self.assertTrue(result.logical_contiguous)
                self.assertIn('spatial_indices:',result.dsl)
                self.assertIn('gather(',result.dsl)
                self.assertIn(']/i32 = arange(start=0,',result.dsl)
                self.assertNotIn('ve.exec',result.dsl)
        negative = [dict(op,dim=op['dim']-4) for op in operations]
        self.assertEqual(build_layout((1,256,20,20),'float32',negative).dsl,
                         build_layout((1,256,20,20),'float32',operations).dsl)

    def test_spatial_repeat_fast_path_keeps_neighboring_contracts_and_validation(self):
        operations = [{'op':'repeat_interleave','dim':2,'repeats':2},
                      {'op':'repeat_interleave','dim':3,'repeats':2}]
        for shape,dtype,ops in (((1,8,20,20),'float32',operations),
                                ((1,512,40,40),'float32',operations),
                                ((1,256,20,20),'bfloat16',operations),
                                ((1,256,20,20),'int32',operations),
                                ((1,256,20,20),'float32',list(reversed(operations))),
                                ((1,256,20,20),'float32',operations+[{'op':'clone'}])):
            with self.subTest(shape=shape,dtype=dtype,ops=ops):
                self.assertNotIn('spatial_indices:',build_layout(shape,dtype,ops).dsl)
        for change in ({'dim':2.0},{'dim':True},{'repeats':2.0},{'extra':1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_layout((1,256,20,20),'float32',[operations[0]|change,operations[1]])

    def test_tile_pads_repeat_dimensions_and_checks_allocation_before_compiling(self):
        program = build_layout((2, 4), 'float32', [{'op': 'tile', 'repeats': (3, 2, 5)}])
        self.assertEqual(program.output_shape, (3, 4, 20))
        self.assertEqual(program.output_stride, (80, 20, 1))
        self.assertIn('broadcast_to=', program.dsl)
        for repeats in ((-1, 1), (0, 3), (2**24, 2)):
            with self.subTest(repeats=repeats), self.assertRaises(ValueError):
                build_layout((2, 4), 'float32', [{'op': 'tile', 'repeats': repeats}])

    def test_permuted_selection_can_gather_whole_rows(self):
        program = build_layout((9, 576, 3, 16, 64), 'float32', [
            {'op': 'select', 'dim': 2, 'index': -1},
            {'op': 'permute', 'dims': (0, 2, 1, 3)},
            {'op': 'contiguous'},
        ])
        self.assertEqual(program.output_shape, (9, 16, 576, 64))
        self.assertIn('arange(start=32, 248864, step=27648)', program.dsl)
        self.assertIn('gather(g0_base, g0_indices', program.dsl)
        self.assertTrue(program.logical_contiguous)

    def test_permute_of_two_blocks_uses_a_matrix_transpose(self):
        program = build_layout((1, 72, 72, 1024), 'float32', [
            {'op': 'permute', 'dims': (0, 3, 1, 2)},
            {'op': 'contiguous'},
        ])
        self.assertEqual(program.output_shape, (1, 1024, 72, 72))
        self.assertIn('A4=5184', program.dsl)
        self.assertIn('write.to([A3, A4]/f32)', program.dsl)

    def test_window_permutation_uses_row_gather_with_the_original_axis_order(self):
        program = build_layout((1, 72, 72, 1024), 'float32', [
            {'op': 'reshape', 'shape': (1, 3, 24, 3, 24, 1024)},
            {'op': 'permute', 'dims': (0, 1, 3, 2, 4, 5)},
            {'op': 'reshape', 'shape': (9, 24, 24, 1024)},
        ])
        self.assertEqual(program.output_shape, (9, 24, 24, 1024))
        self.assertIn('gather(g1_base, g1_indices', program.dsl)
        self.assertIn('arange(start=0, 72, step=24)', program.dsl)

    def test_window_gather_includes_sub_mib_rows_after_dropping_first_token(self):
        operations = [
            {'op': 'slice', 'dim': 1, 'start': 1, 'end': 577},
            {'op': 'reshape', 'shape': (1, 24, 24, 384)},
            {'op': 'reshape', 'shape': (1, 2, 12, 2, 12, 384)},
            {'op': 'permute', 'dims': (0, 1, 3, 2, 4, 5)},
            {'op': 'contiguous'},
            {'op': 'reshape', 'shape': (4, 144, 384)},
        ]
        program = build_layout((1, 577, 384), 'float32', operations)
        self.assertEqual(program.output_shape, (4, 144, 384))
        self.assertEqual(program.output_stride, (55296, 384, 1))
        self.assertIn('slice(value, A1, 1)', program.dsl)
        self.assertIn('gather(g3_base, g3_indices', program.dsl)
        for end, step in ((576, 288), (24, 12), (288, 24), (12, 1)):
            self.assertIn(f'arange(start=0, {end}, step={step})', program.dsl)

        for shape, dims in (((1, 2, 12, 2, 12, 192), (0, 1, 3, 2, 4, 5)),
                            ((1, 2, 12, 2, 12, 384), (0, 1, 3, 2, 5, 4))):
            with self.subTest(shape=shape, dims=dims):
                other = build_layout(shape, 'float32', [{'op': 'permute', 'dims': dims}])
                self.assertNotIn('gather(', other.dsl)

    def test_composed_unsqueeze_expand_slice_preserves_dtype(self):
        for dtype in ('bf16', 'f32', 'i32'):
            program = build_layout((4, 8), dtype, [
                {'op': 'unsqueeze', 'dim': 0},
                {'op': 'expand', 'shape': (2, 4, 8)},
                {'op': 'slice', 'dim': 1, 'start': 1, 'end': 3}])
            self.assertEqual(program.output_shape, (2, 2, 8))
            self.assertEqual(program.output_stride, (16, 8, 1))
            self.assertEqual(program.dtype, dtype)
            self.assertIn('broadcast_to=', program.dsl)
            self.assertNotIn('ve.exec', program.dsl)
            self.assertIn('aliasing_not_preserved', program.storage_contract)

    def test_select_permute_and_inferred_reshape(self):
        program = build_layout((2, 4, 8), 'int32', [
            {'op': 'select', 'dim': 0, 'index': -1},
            {'op': 'permute', 'dims': (1, 0)},
            {'op': 'reshape', 'shape': (2, -1)}, {'op': 'clone'}])
        self.assertEqual(program.output_shape, (2, 16))
        self.assertEqual(program.dtype, 'i32')
        self.assertIn('slice(value, A0, 1)', program.dsl)

    def test_view_requires_logical_contiguity_and_clone_does_not_prove_it(self):
        for prefix in ([{'op': 'permute', 'dims': (1, 0)}],
                       [{'op': 'permute', 'dims': (1, 0)}, {'op': 'clone'}],
                       [{'op': 'unsqueeze', 'dim': 0}, {'op': 'expand', 'shape': (2, 4, 8)}],
                       [{'op': 'slice', 'dim': 1, 'start': 1, 'end': 4}]):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'proven logical contiguous'):
                build_layout((4, 8), 'bf16', prefix + [{'op': 'view', 'shape': (-1,)}])
        program = build_layout((4, 8), 'bf16', [
            {'op': 'permute', 'dims': (1, 0)}, {'op': 'contiguous'},
            {'op': 'view', 'shape': (2, -1)}])
        self.assertTrue(program.logical_contiguous)
        self.assertEqual(program.output_shape, (2, 16))
        inverse = build_layout((4, 8), 'bf16', [
            {'op': 'permute', 'dims': (1, 0)}, {'op': 'permute', 'dims': (1, 0)},
            {'op': 'view', 'shape': (2, -1)}])
        self.assertTrue(inverse.logical_contiguous)

    def test_invalid_shapes_attributes_and_unsupported_stride_fail_closed(self):
        for operations in ([{'op': 'expand', 'shape': (2, 4)}],
                           [{'op': 'slice', 'dim': 0, 'step': 0}],
                           [{'op': 'slice', 'dim': 0, 'start': 1, 'end': 1}],
                           [{'op': 'reshape', 'shape': (-1, -1)}],
                           [{'op': 'permute', 'dims': (0, 0)}],
                           [{'op': 'unsqueeze', 'dim': True}],
                           [{'op': 'clone', 'memory_format': 'channels_last'}]):
            with self.subTest(operations=operations), self.assertRaises(ValueError):
                build_layout((4, 8), 'bf16', operations)
        with self.assertRaisesRegex(ValueError, 'without casts'):
            build_layout((4, 8), 'float64', [])


class PositiveStaticSlices(unittest.TestCase):
    def test_shared_geometry_matches_python_and_inverse_write_positions(self):
        from tplmachine.static_slices import normalize_slice
        for size in (1, 2, 11, 32):
            for start in (None, -100, -1, 0, 1, 2, 100):
                for end in (None, -100, -1, 0, 1, 11, 100):
                    for step in (1, 2, 3, 7, 100):
                        geometry=normalize_slice(size,start,end,step)
                        expected=list(range(size))[slice(start,end,step)]
                        self.assertEqual(list(geometry.indices),expected)
                        self.assertEqual(geometry.count,len(expected))
                        inverse={value:index for index,value in enumerate(expected)}
                        for coordinate in range(size):self.assertEqual(geometry.position(coordinate),inverse.get(coordinate))
        for args in ((True,None,None,1),(0,None,None,1),(32,False,None,3),(32,None,True,3),
                     (32,None,None,False),(32,None,None,-1),(32,None,None,0),(32,None,None,1.5)):
            with self.assertRaises(ValueError):normalize_slice(*args)
        with self.assertRaises(ValueError):normalize_slice(32,step=3).position(True)

    def test_interleaved_reads_keep_exact_count_dtype_and_dense_value_abi(self):
        for dtype in ('f32','bf16','i32','i64'):
            for start,count in ((0,11),(1,11),(2,10)):
                program=build_layout((1,16,32),dtype,[{'op':'slice','dim':2,'start':start,'end':None,'step':3}])
                self.assertEqual(program.output_shape,(1,16,count))
                self.assertEqual(program.output_stride,(16*count,count,1))
                self.assertEqual(program.dtype,dtype)
                self.assertFalse(program.logical_contiguous)
                self.assertIn(f'arange(start={start}, 32, step=3)',program.dsl)
                self.assertIn('gather(',program.dsl)
                self.assertIn('write.to([A2, A0, A1]/'+dtype+')',program.dsl)
                self.assertIn('tk.TensorOperation(',program.dsl)
                self.assertNotIn('ve.exec',program.dsl)

    def test_alias_guard_and_clone_do_not_turn_strided_reads_into_contiguous_views(self):
        prefix=[{'op':'slice','dim':2,'start':1,'step':3}]
        for suffix in ([],[{'op':'clone'}]):
            with self.assertRaisesRegex(ValueError,'proven logical contiguous'):
                build_layout((1,16,32),'f32',prefix+suffix+[{'op':'view','shape':[-1]}])
        program=build_layout((1,16,32),'f32',prefix+[{'op':'contiguous'},{'op':'view','shape':[-1]}])
        self.assertEqual(program.output_shape,(176,))
        self.assertTrue(program.logical_contiguous)

    def test_empty_negative_unknown_steps_and_oversized_gather_fail_closed(self):
        for shape in ((32,),(1,1,32)):
            with self.assertRaisesRegex(ValueError,'another non-singleton'):
                build_layout(shape,'f32',[{'op':'slice','dim':-1,'step':3}])
        for operation in ({'step':-3},{'step':True},{'step':0},{'step':3,'start':32},
                          {'step':3,'start':2,'end':2},{'step':3,'end':False}):
            with self.assertRaises(ValueError):build_layout((1,16,32),'f32',[{'op':'slice','dim':2,**operation}])
        for shape in ((1,1,1,1,2,32),(1,2,1<<31),(1,16,1<<24)):
            with self.assertRaisesRegex(ValueError,'128MiB'):
                build_layout(shape,'f32',[{'op':'slice','dim':-1,'step':3}])


if __name__ == '__main__':
    unittest.main()
