"""One axis-aware FP32-accumulating sum/mean family, specialized to exact ABIs."""
from dataclasses import dataclass
from math import prod
from .tcl_layout import _strides
TARGETS={'aten.mean.default':'mean','aten.mean.dim':'mean','aten.sum.dim_IntList':'sum',
         'aten.var.correction':'var','aten.var.dim':'var'}
@dataclass(frozen=True)
class ReductionProgram:
 dsl:str
 shape:tuple
 dtype:str

def attributes(node):
 if str(node.target) in ('aten.var.correction','aten.var.dim'):
  legacy=str(node.target)=='aten.var.dim'
  fields=('dim','unbiased','keepdim') if legacy else ('dim',)
  options=dict(zip(fields,node.args[1:]))
  allowed={'dim','unbiased' if legacy else 'correction','keepdim'}
  if not 1<=len(node.args)<=len(fields)+1 or set(node.kwargs)-allowed or options.keys()&node.kwargs.keys():
   raise ValueError('variance needs static dimensions and correction')
  options.update(node.kwargs)
  unbiased=options.get('unbiased',True)
  if legacy and type(unbiased) is not bool:raise ValueError('legacy variance unbiased must be static bool')
  correction=int(unbiased) if legacy else options.get('correction')
  return {'dims':options.get('dim'),'keepdim':options.get('keepdim',False),
          'correction':1 if correction is None else correction}
 if str(node.target)=='aten.mean.default':
  if len(node.args)!=1 or set(node.kwargs)-{'dtype'}:raise ValueError('mean expects a tensor and optional dtype')
  attrs={'dims':None,'keepdim':False}
  if node.kwargs.get('dtype') is not None:attrs['dtype']=str(node.kwargs['dtype']).removeprefix('torch.')
  return attrs
 if not 2<=len(node.args)<=3 or set(node.kwargs)-{'keepdim','dtype'}:raise ValueError('reduction requires explicit static axes')
 if len(node.args)==3 and 'keepdim' in node.kwargs:raise ValueError('duplicate keepdim')
 attrs={'dims':node.args[1],'keepdim':node.args[2] if len(node.args)==3 else node.kwargs.get('keepdim',False)}
 if node.kwargs.get('dtype') is not None:attrs['dtype']=str(node.kwargs['dtype']).removeprefix('torch.')
 return attrs

def build_reduction(operation,specs,attrs):
 if (operation not in ('sum','mean','var') or len(specs)!=1
     or set(attrs)-({'dims','keepdim','correction'} if operation=='var' else {'dims','keepdim','dtype'})):
  raise ValueError('unqualified reduction')
 spec=specs[0];shape=tuple(spec['shape']);dtype=attrs.get('dtype',spec['dtype']);keep=attrs.get('keepdim',False);dims=attrs.get('dims')
 stride=tuple(spec['stride'])
 # Size-one axes have no second element, so their strides do not change addresses.
 if (not 1<=len(shape)<=5 or any(type(n) is not int or n<1 for n in shape) or type(keep) is not bool
     or spec['dtype'] not in ('bfloat16','float32') or dtype not in ('bfloat16','float32')
     or len(stride)!=len(shape) or any(type(s) is not int or s<0 for s in stride)
     or any(n!=1 and s!=dense for n,s,dense in zip(shape,stride,_strides(shape)))):
  raise ValueError('reduction needs positive static dense BF16/FP32 tensors')
 if dims is None or isinstance(dims,(tuple,list)) and not dims:dims=tuple(range(len(shape)))
 if not isinstance(dims,(tuple,list)) or any(type(d) is not int or not -len(shape)<=d<len(shape) for d in dims):raise ValueError('reduction needs static in-range axes')
 axes=tuple(d%len(shape) for d in dims)
 if len(set(axes))!=len(axes):raise ValueError('duplicate reduction axes')
 if dtype=='bfloat16' and spec['dtype']=='float32':raise ValueError('reduction dtype downcast requires explicit input rounding')
 remaining=[i for i in range(len(shape)) if i not in axes]
 if prod(shape)*4>128<<20:raise ValueError('reduction budget exceeded')
 sizes={f'A{i}':n for i,n in enumerate(shape)};input_axes=list(sizes);out_axes=[input_axes[i] for i in remaining]
 scalar=not out_axes
 if scalar:out_axes=['Scalar']
 target_dtype={'bfloat16':'bf16','float32':'f32'}[dtype];input_dtype={'bfloat16':'bf16','float32':'f32'}[spec['dtype']]
 typed=lambda a,d:'['+', '.join(a)+']/'+d
 target=typed(out_axes,target_dtype)
 source='def reduction<'+', '.join(f'{a}={n}' for a,n in sizes.items())
 if scalar:sizes['Scalar']=1;source+=', Scalar=1'
 if keep:
  for i in axes:sizes['S'+str(i)]=1
  source+=', '+', '.join('S'+str(i)+'=1' for i in axes)
 if len(axes)>1 or scalar:
  sizes['R']=prod(shape[i] for i in axes);source+=', R='+str(sizes['R'])
 parameters=['    x: '+typed(input_axes,input_dtype)]+['    S'+str(i)+': Axis' for i in axes] if keep else ['    x: '+typed(input_axes,input_dtype)]
 if len(axes)>1 or scalar:parameters.append('    R: Axis')
 if scalar:parameters.append('    Scalar: Axis')
 output_axes=[('S'+str(i)) if i in axes else input_axes[i] for i in range(len(shape))] if keep else ([] if scalar else out_axes)
 source+='>(\n'+',\n'.join(parameters)+'\n) -> '+typed(output_axes,target_dtype)+':\n'
 source+=''.join(f'    assert {a} == {n}\n' for a,n in sizes.items())
 value='x';reduction_axes=[input_axes[i] for i in axes]
 compute_axes=input_axes
 if len(axes)>1 or scalar:
  order=[input_axes[i] for i in remaining]+reduction_axes
  source+='    ordered: '+typed(order,input_dtype)+' = tk.TensorOperation(\n        %0 = read(x)\n        write.to('+typed(order,input_dtype)+')\n    )\n'
  source+='    packed: '+typed(out_axes+['R'],input_dtype)+' = reshape(ordered)\n'
  value='packed';reduction_axes=['R'];compute_axes=out_axes+['R']
 width=prod(shape[i] for i in axes)
 if operation=='var':
  correction=attrs.get('correction',1)
  if type(correction) is not int or not 0<=correction<width:
   raise ValueError('variance needs an integral correction smaller than the reduced extent')
  out_f32=typed(out_axes,'f32');values_f32=typed(compute_axes,'f32')
  source+=f'''    average: {out_f32} = tk.ReduceByVe(
        %0 = read({value})
        %1 = ve.exec(+ t[{', '.join(reduction_axes)}] %0)
        %2 = ve.exec(%1 * f{1/width!r})
        write.to({out_f32})
    )
    centered: {values_f32} = tk.Elementwise(
        %0 = read({value})
        %1 = read(average)
        %2 = ve.exec(%0 - %1)
        write.to({values_f32})
    )
    squares: {values_f32} = tk.Elementwise(
        %0 = read(centered)
        %1 = ve.exec(%0 * %0)
        write.to({values_f32})
    )
'''
  value='squares'
 accumulator_dtype='f32' if operation in ('mean','var') else target_dtype
 source+=f'''    total: {typed(out_axes,accumulator_dtype)} = tk.ReduceByVe(
        %0 = read({value})
        %1 = ve.exec(+ t[{', '.join(reduction_axes)}] %0)
        write.to({typed(out_axes,accumulator_dtype)})
    )
'''
 value='total'
 if operation in ('mean','var'):
  scale=1/(width-correction if operation=='var' else width)
  source+=f'''    mean: {target} = tk.Elementwise(
        %0 = read(total)
        %1 = ve.exec(%0 * f{scale!r})
        write.to({target})
    )
''';value='mean'
 if keep or scalar:source+='    result: '+typed(output_axes,target_dtype)+' = reshape('+value+')\n';value='result'
 source+='    return '+value+'\n'
 output=tuple(1 if keep and i in axes else shape[i] for i in (range(len(shape)) if keep else remaining))
 return ReductionProgram(source,output,dtype)

def compile_reduction(specs,attrs,*,artifact_root):
 from .tcl_compiler import compile_source
 p=build_reduction(attrs['operation'],specs,attrs['attributes'])
 base={'inputs':[dict(specs[0],name='p0',kind='user_input',user_index=0)],
       'outputs':[{'name':'y','shape':list(p.shape),'dtype':p.dtype,'stride':list(_strides(p.shape))}],
       'source_identity':{'kind':'axis-reduction','operation':attrs['operation']},'tcl_rule':'fp32_accum_reduction_v1'}
 return compile_source(p.dsl,base,artifact_root=artifact_root).contract
