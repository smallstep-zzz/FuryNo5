"""Move a strict FP32 RoPE pointwise pattern before its attention transpose."""
import torch

def lower_coarse_rotary_layout(exported):
 graph=exported.graph_module.graph;changed=[]
 def is_op(node,target):return isinstance(node,torch.fx.Node) and node.op=='call_function' and node.target==target
 def val(node):return node.meta.get('val') if isinstance(node,torch.fx.Node) else None
 for add in list(graph.nodes):
  if not is_op(add,torch.ops.aten.add.Tensor) or add.kwargs.get('alpha',1)!=1:continue
  left,right=add.args[:2]
  if not all(is_op(x,torch.ops.aten.mul.Tensor) for x in (left,right)):continue
  if len(left.args)!=2 or len(right.args)!=2:continue
  q,cos=left.args;rotated,sin=right.args
  if not is_op(q,torch.ops.aten.permute.default) or len(q.args)!=2 or list(q.args[1])!=[0,2,1,3]:continue
  if not all(is_op(x,torch.ops.aten.unsqueeze.default) and len(x.args)==2 and x.args[1]==1 for x in (cos,sin)):continue
  if not is_op(rotated,torch.ops.aten.cat.default) or len(rotated.args)!=2 or rotated.args[1] not in (-1,3):continue
  pairs=rotated.args[0]
  if len(pairs)!=2 or not is_op(pairs[0],torch.ops.aten.neg.default):continue
  lo,hi=pairs[1],pairs[0].args[0]
  if not all(is_op(x,torch.ops.aten.slice.Tensor) and len(x.args)>=4 for x in (lo,hi)):continue
  shape=val(q)
  if not isinstance(shape,torch.Tensor) or shape.ndim!=4 or shape.dtype!=torch.float32:continue
  width=shape.shape[-1]
  if type(width) is not int or width%2:continue
  if tuple(lo.args[:4])!=(q,3,0,width//2) or tuple(hi.args[:4])!=(q,3,width//2,9223372036854775807):continue
  if len(lo.args)>4 and lo.args[4]!=1 or len(hi.args)>4 and hi.args[4]!=1:continue
  source=q.args[0];c=cos.args[0];s=sin.args[0]
  if not all(isinstance(val(x),torch.Tensor) and val(x).dtype==torch.float32 for x in (source,c,s)):continue
  if tuple(val(c).shape)!=tuple(val(s).shape) or tuple(val(c).shape)!=(shape.shape[0],shape.shape[2],width):continue
  x=val(source);half=width//2
  preview=(x*val(c).unsqueeze(2)+torch.cat((-x[...,half:],x[...,:half]),-1)*val(s).unsqueeze(2)).permute(0,2,1,3)
  expected=val(add)
  if expected.shape!=preview.shape or expected.stride()!=preview.stride() or expected.dtype!=preview.dtype:continue
  def emit(op,*args):
   node=graph.call_function(op,args);values=[val(x) if isinstance(x,torch.fx.Node) else x for x in args]
   if op==torch.ops.aten.cat.default:values[0]=[val(x) for x in args[0]]
   node.meta=dict(add.meta);node.meta['val']=op(*values);return node
  with graph.inserting_before(add):
   cu=emit(torch.ops.aten.unsqueeze.default,c,2);su=emit(torch.ops.aten.unsqueeze.default,s,2)
   low=emit(torch.ops.aten.slice.Tensor,source,3,0,width//2)
   high=emit(torch.ops.aten.slice.Tensor,source,3,width//2,9223372036854775807)
   neg=emit(torch.ops.aten.neg.default,high);cat=emit(torch.ops.aten.cat.default,[neg,low],-1)
   a=emit(torch.ops.aten.mul.Tensor,source,cu);b=emit(torch.ops.aten.mul.Tensor,cat,su)
   total=emit(torch.ops.aten.add.Tensor,a,b)
  add.target=torch.ops.aten.permute.default;add.args=(total,[0,2,1,3]);add.kwargs={}
  expected=val(add);actual=val(total).permute(0,2,1,3)
  if expected.shape!=actual.shape or expected.stride()!=actual.stride() or expected.dtype!=actual.dtype:
   raise ValueError('RoPE layout rewrite changed the output ABI')
  add.meta['val']=actual;changed.append(add.name)
 graph.eliminate_dead_code();graph.lint();exported.graph_module.recompile()
 return changed
