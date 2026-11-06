"""Whole inference model export with explicit state/input/output bindings, no weight scanning."""
from pathlib import Path
from ..io import write_json,digest,InputError,file_digest


def output_schema(value,leaves):
 import torch
 if isinstance(value,torch.Tensor):
  name='y'+str(len(leaves));leaves.append(value);return name
 if value is None or type(value) in (str,int,float,bool):return {'constant':value}
 if hasattr(value,'to_tuple') and hasattr(value,'keys'):
  library='transformers' if type(value).__module__.startswith('transformers.') else 'diffusers'
  return {'library_output':{'library':library,'class':type(value).__name__,'fields':{k:output_schema(value[k],leaves) for k in value.keys()}}}
 if isinstance(value,tuple):return {'tuple':[output_schema(v,leaves) for v in value]}
 if isinstance(value,list):return [output_schema(v,leaves) for v in value]
 if isinstance(value,dict):return {k:output_schema(v,leaves) for k,v in value.items()}
 raise InputError('unsupported model return structure: '+str(type(value)))


def export_model(model,inputs,root,provenance):
 import torch
 from torch.utils import _pytree
 from .storage import admit as storage_admit
 # Export can retain state three times (state_dict, functional export, fixture).
 storage_admit(root,3*sum(t.numel()*t.element_size() for t in model.state_dict().values())+sum(t.numel()*t.element_size() for t in inputs.values()))
 root=Path(root);root.mkdir(parents=True,exist_ok=False);names=list(inputs)
 model.config.save_pretrained(root/'config') if hasattr(model.config,'save_pretrained') else write_json(root/'model_config.json',dict(model.config))
 torch.save(model.state_dict(),root/'model_state.pt')
 torch.save(inputs,root/'model_inputs.pt')
 class Wrapper(torch.nn.Module):
  def __init__(self):super().__init__();self.model=model
  def forward(self,*values):
   result=self.model(**dict(zip(names,values)))
   return tuple(v for v in _pytree.tree_flatten(result)[0] if isinstance(v,torch.Tensor))
 with torch.no_grad():
  original=model(**inputs);leaves=[];tree=output_schema(original,leaves)
  wrapped=Wrapper().eval();ep=torch.export.export(wrapped,tuple(inputs.values()),strict=False).run_decompositions()
  if ep.graph_signature.buffers_to_mutate or ep.graph_signature.user_inputs_to_mutate:raise InputError('state mutation needs an explicit state adapter')
  bound=[];users=iter(inputs.values());constants=[]
  for spec in ep.graph_signature.input_specs:
   kind=str(spec.kind)
   if 'PARAMETER' in kind or 'BUFFER' in kind:bound.append(ep.state_dict[spec.target]);constants.append(True)
   elif 'CONSTANT_TENSOR' in kind:bound.append(ep.constants[spec.target]);constants.append(True)
   elif 'USER_INPUT' in kind:bound.append(next(users));constants.append(False)
   else:raise InputError('unsupported export binding '+kind)
  functional=torch.export.export(ep.graph_module,tuple(bound),strict=False).run_decompositions()
  torch.export.save(functional,root/'model.pt2')
  torch.save({'args':bound,'reference':leaves},root/'fixture.pt')
  write_json(root/'contract.json',{'input_names':names,'is_constant':constants,'output_tree':tree,'provenance':provenance,
   'inputs':[{'shape':list(v.shape),'dtype':str(v.dtype).removeprefix('torch.'),'stride':list(v.stride())} for v in bound],
   'outputs':[{'shape':list(v.shape),'dtype':str(v.dtype).removeprefix('torch.')} for v in leaves],
   'source_sha256':file_digest(root/'model.pt2'),'precision':{'atol':.02,'rtol':.02},'state':'stateless inference'})
 return root
