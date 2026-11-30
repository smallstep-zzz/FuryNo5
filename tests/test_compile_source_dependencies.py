"""Unrelated model-admission changes must not invalidate expensive kernels."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.execution_plan import _compiler_source_identity

class SourceDependencies(unittest.TestCase):
 def tree(self,root):
  for name in ('edf_export.py','compile_job.py','tcl_compiler.py','compiler_identity.py','pointwise_rules.py','floating_bits.py','tcl_layout.py','graph_capture.py','tcl_edf.py','aten.py','aten_kernels.py','research/tcl_linear.py','attention_mask.py','functional_updates.py','static_slices.py','exp_family.py','fp32_compensation.py'):
   p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
 def test_unrelated_kernel_and_export_metadata_do_not_rebuild_linear(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.tree(root);linear=_compiler_source_identity('batch_linear',root)
   pointwise=_compiler_source_identity('pointwise',root)
   (root/'attention_mask.py').write_text('updated predicate recipe')
   (root/'execution_plan.py').write_text('new admission metadata only')
   self.assertEqual(linear,_compiler_source_identity('batch_linear',root))
   self.assertEqual(pointwise,_compiler_source_identity('pointwise',root))
   (root/'pointwise_rules.py').write_text('different elementwise code')
   self.assertEqual(linear,_compiler_source_identity('batch_linear',root))
   self.assertNotEqual(pointwise,_compiler_source_identity('pointwise',root))
 def test_actual_compiler_helpers_and_dispatch_entrypoint_invalidate(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.tree(root);before=_compiler_source_identity('pointwise',root)
   (root/'tcl_compiler.py').write_text('different compiler flags')
   self.assertNotEqual(before,_compiler_source_identity('pointwise',root))
   before=_compiler_source_identity('pointwise',root)
   (root/'compiler_identity.py').write_text('different compiler identity policy')
   self.assertNotEqual(before,_compiler_source_identity('pointwise',root))
   before=_compiler_source_identity('pointwise',root)
   with patch.dict('tplmachine.execution_plan._SEMANTIC_COMPILERS',{'pointwise':('pointwise_rules','new_compile_function')}):
    self.assertNotEqual(before,_compiler_source_identity('pointwise',root))
 def test_shared_slice_geometry_invalidates_read_and_write_kernels_only(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.tree(root)
   before={kind:_compiler_source_identity(kind,root) for kind in ('layout','functional_update','batch_linear')}
   (root/'static_slices.py').write_text('changed read/write slice bound semantics')
   for kind in ('layout','functional_update'):
    self.assertNotEqual(before[kind],_compiler_source_identity(kind,root))
   self.assertEqual(before['batch_linear'],_compiler_source_identity('batch_linear',root))
 def test_exp_precision_helper_changes_invalidate_only_its_dependent_kernel(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.tree(root)
   before={kind:_compiler_source_identity(kind,root) for kind in ('exp_family','pointwise')}
   (root/'fp32_compensation.py').write_text('changed rounding compensation')
   self.assertNotEqual(before['exp_family'],_compiler_source_identity('exp_family',root))
   self.assertEqual(before['pointwise'],_compiler_source_identity('pointwise',root))
 def test_ordered_norm_precision_and_plan_sources_are_tracked(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.tree(root)
   for name in ('research/ordered_layer_norm_plan.py','accurate_layer_norm.py','prepared_constants.py'):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(name)
   for name in ('research/ordered_layer_norm_plan.py','accurate_layer_norm.py','fp32_compensation.py'):
    before={kind:_compiler_source_identity(kind,root) for kind in ('ordered_norm','pointwise')}
    (root/name).write_text('changed '+name)
    self.assertNotEqual(before['ordered_norm'],_compiler_source_identity('ordered_norm',root))
    self.assertEqual(before['pointwise'],_compiler_source_identity('pointwise',root))
