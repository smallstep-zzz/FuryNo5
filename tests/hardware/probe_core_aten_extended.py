"""Fixed, small native FXBs for shared ATen families and boundary regressions."""

import argparse
import torch

from feature_acceptance import run_cases


class Operator(torch.nn.Module):
    def __init__(self, operation, suffix=(), kwargs=None):
        super().__init__()
        self.operation = operation
        self.suffix = suffix
        self.kwargs = {} if kwargs is None else kwargs

    def forward(self, *args):
        return self.operation(*args, *self.suffix, **self.kwargs)


class AxisSelect(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, table, index):
        return torch.index_select(table, self.axis, index)


class OutputViews(torch.nn.Module):
    def forward(self, x):
        y = x * 2
        return (y, y.permute(2,0,1), y.select(1,1), y[:,:,1::2],
                y[:1].expand(3,-1,-1), y.diagonal(0,1,2), y.as_strided((2,2),(12,5),2),
                y.repeat(1,0,1), torch.ops.aten.sym_is_contiguous.default(y))


def cases(family, dtypes):
    torch.manual_seed(831)
    aten = torch.ops.aten
    for dtype in dtypes:
        dtype_name = str(dtype).removeprefix('torch.')
        logical_left = torch.tensor([[0., -0., float('nan'), float('inf'), -1, 1],
                                     [0, 0, 0, 0, 0, 0]], dtype=dtype)
        if dtype in (torch.float32, torch.bfloat16):
            subnormal = 2.**(-149 if dtype == torch.float32 else -133)
            logical_left[0, 4] = subnormal

        def item(name, model, variants, *, exact=True, **opts):
            return {'name': f'{name}-{dtype_name}', 'model': model, 'inputs': variants[0],
                    'variants': variants, 'tolerance': {'atol': 0 if exact else (1e-6 if dtype == torch.float32 else 0.01),
                                                        'rtol': 0 if exact else (2e-5 if dtype == torch.float32 else 0.01)},
                    'export_options': {'region_fusion': 'off'}, **opts}

        if family == 'lookup' and dtype != torch.bool:
            for shape, dim, index_dtype in (((4, 7), -1, torch.int64),
                                             ((2, 4, 8), 0, torch.int32),
                                             ((11,), 0, torch.int64)):
                count = shape[dim]
                variants = [(torch.randn(shape).to(dtype),
                             torch.tensor([0, count-1, count-1, i % count], dtype=index_dtype)) for i in range(5)]
                invalid = [(variants[0][0], torch.tensor([bad]*4, dtype=index_dtype)) for bad in (-1, count)]
                yield item(f'index-select-rank{len(shape)}', AxisSelect(dim), variants, invalid_inputs=invalid)
        if family=='embedding-bag' and dtype!=torch.bool:
            for width in (4,8):
                variants=[(torch.randn(8,width).to(dtype),torch.tensor([i%8,(2*i)%8]),torch.tensor([0]))
                          for i in range(5)]
                weight,index,offset=variants[0]
                yield item(f'embedding-bag-width{width}',Operator(aten._embedding_bag.default),variants,
                           exact=False,invalid_inputs=[(weight,index,torch.tensor([1])),
                                                       (weight,torch.tensor([0,8]),offset)],normal_replay=True)
        if family == 'logic':
            for op in (aten.logical_and.default, aten.logical_or.default, aten.logical_xor.default):
                variants = [(logical_left.roll(i, -1)[:, :1].contiguous(), logical_left[0].roll(i+2))
                            for i in range(5)]
                yield item(op._schema.name.split('::')[-1], Operator(op), variants)
            for op, tail in ((aten.any.default, ()), (aten.any.dim, (-1,)),
                             (aten.any.dims, ([0, 2], True))):
                value = torch.stack((logical_left, logical_left.roll(1, -1)))
                variants = [(value.roll(i, -1),) if i < 4 else (torch.zeros_like(value),) for i in range(5)]
                yield item(str(op).replace('aten.', '').replace('.', '-'), Operator(op, tail), variants)
        if family == 'vision' and dtype != torch.bool:
            for op, axes, tail in (
                (aten.adaptive_avg_pool1d.default, 1, ([2],)),
                (aten._adaptive_avg_pool3d.default, 3, ([2, 3, 2],)),
                (aten.avg_pool1d.default, 1, ([3],)),
                (aten.avg_pool2d.default, 2, ([3, 2],)),
                (aten.avg_pool2d.default, 2, ([3, 3], [1, 1], [1, 1], True, False, 2)),
                (aten.avg_pool3d.default, 3, ([3, 2, 3],)),
            ):
                if op == aten.avg_pool3d.default and dtype == torch.bfloat16:
                    continue  # Torch 2.10 CPU has no BF16 reference for this overload.
                variants = [(torch.randn((2, 3, *([6] * axes))).to(dtype),) for _ in range(5)]
                name = op._schema.name.split('::')[-1] + ('-padded' if len(tail) > 1 else '')
                yield item(name, Operator(op, tail), variants, exact=False)
        if family=='indexed-pool' and dtype!=torch.bool:
            for rank in (2,3):
                op=getattr(aten,f'max_pool{rank}d_with_indices').default
                x=torch.randn((1,2,*([6]*rank))).to(dtype)
                x[0,0].flatten()[:3]=float('nan')
                x[0,1].fill_(float('-inf'))
                variants=[(x.roll(i,-1),) for i in range(5)]
                yield item(f'pool{rank}d',Operator(op,([2]*rank,)),variants,normal_replay=True,signed_zero=True)
                yield item(f'pool{rank}d-padded',Operator(op,([3]*rank,[2]*rank,[1]*rank)),
                           variants,normal_replay=True,signed_zero=True)
        if family=='column-fold' and dtype!=torch.bool:
            for shape,options in (((1,4,9),([4,4],[2,2],[1,1],[0,0],[1,1])),
                                  ((2,8,9),([6,6],[2,2],[2,2],[1,1],[2,2]))):
                variants=[(torch.randn(shape).to(dtype),) for _ in range(5)]
                yield item(f'fold-{shape}',Operator(aten.col2im.default,options),variants,
                           exact=False,normal_replay=True)
        if family == 'divide' and dtype != torch.bool:
            for divisor in (2., -.25):
                variants = [(torch.randn((3, 16)).to(dtype),) for _ in range(5)]
                yield item(f'divide-{divisor}', Operator(aten.div.Scalar, (divisor,)), variants)
        if family == 'border' and dtype != torch.bool:
            for mode in ('reflection', 'replication'):
                for rank in (1, 2, 3):
                    op = getattr(aten, f'{mode}_pad{rank}d').default
                    padding = [2, 1, 1, 2, 1, 0][:2*rank]
                    if rank == 2:
                        padding[2] = -1
                    shape = (1, 2, *([5]*rank))
                    variants = [(torch.randn(shape).to(dtype),) for _ in range(5)]
                    yield item(f'{mode}-pad{rank}d', Operator(op, (padding,)), variants)
        if family == 'pointwise' and dtype != torch.bool:
            edge = [-float('inf'), -10., -1., -.5, -.125, -.0001, -0., 0.,
                    .0001, .125, .5, 1., 10., float('inf'), float('nan'), 2.]
            x = torch.tensor([edge, edge[::-1]], dtype=dtype)
            for name, suffix in (('sqrt', ()), ('erf', ()), ('reciprocal', ()), ('tanh', ()),
                                 ('leaky_relu', (.125,)), ('elu', (1.25,)), ('hardtanh', (-.5, .5))):
                variants = [(x.roll(i, -1),) for i in range(5)]
                yield item(name, Operator(getattr(aten, name).default, suffix), variants,
                           exact=name in ('leaky_relu', 'hardtanh'))
        if family=='tangent' and dtype==torch.float32:
            from math import pi

            half_pi=torch.tensor(pi/2,dtype=dtype)
            around=[torch.nextafter(half_pi,torch.tensor(side)).item() for side in (0.,float('inf'))]
            edge=[-float('inf'),-1e38,-1e30,-1e20,-1e12,-1e6,-100.,-10.,-pi,-pi/2,
                  -around[0],-around[1],-1.,-.5,-2.**-149,-0.,0.,2.**-149,.5,1.,
                  around[0],pi/2,around[1],pi,10.,100.,1e6,1e12,1e20,1e30,float('inf'),float('nan')]
            x=torch.tensor(edge,dtype=dtype).reshape(4,8)
            variants=[(x.roll(i,-1),) for i in range(4)]
            variants.append((torch.randn(4,8)*1e30,))
            yield item('tan-residual',Operator(aten.tan.default),variants,exact=False,
                       signed_zero=True,subnormal_identity=True,normal_replay=True)
        if family=='output-writeback' and dtype!=torch.bool:
            class OutAngle(torch.nn.Module):
                def forward(self,x,y,out):return aten.atan2.out(x,y,out=out)

            variants=[(torch.randn(4,8).to(dtype),torch.randn(4,8).to(dtype),
                       torch.full((4,8),900.,dtype=dtype)) for _ in range(5)]
            yield item('atan2-out',OutAngle(),variants,exact=False,writeback_input=2,normal_replay=True)
        if family=='compact-indices':
            x=torch.zeros((4,8),dtype=dtype)
            x[0,1]=1
            x[2,3]=True if dtype==torch.bool else -1
            if dtype!=torch.bool:
                x[0,2]=-0.;x[2,4]=float('nan')
                x[3,-1]=2.**(-149 if dtype==torch.float32 else -133)
            variants=[(x.roll(i,-1),) for i in range(3)]+[(torch.zeros_like(x),),(torch.ones_like(x),)]
            yield item('nonzero-compact',Operator(aten.nonzero.default),variants,normal_replay=True)
        if family=='real-fft' and dtype==torch.float32:
            impulse=torch.eye(8)[:4].contiguous()
            variants=[(v,) for v in (impulse,torch.ones(4,8),torch.zeros(4,8),
                                    torch.randn(4,8),torch.randn(4,8))]
            for norm,half in ((0,True),(1,False),(2,True)):
                yield item(f'fft-norm{norm}-onesided{half}',Operator(aten._fft_r2c.default,([1],norm,half)),
                           variants,exact=False,normal_replay=True)
        if family == 'rounding' and dtype != torch.bool:
            tiny = 2.**(-149 if dtype == torch.float32 else -133)
            edge = [-float('inf'), -9e20, -2.5, -1.5, -.5, -.75, -tiny, -0., 0., tiny, .5,
                    .75, 1.5, 2.5, 8388607.5, 8388608.0, 9e20, float('inf'), float('nan')]
            x = torch.tensor([edge, edge[::-1]], dtype=dtype)
            for name in ('ceil', 'floor', 'round', 'trunc'):
                variants = [(x.roll(i, -1),) for i in range(5)]
                yield item(name, Operator(getattr(aten, name).default), variants, signed_zero=True)
        if family == 'division-mode' and dtype == torch.float32:
            x = torch.tensor([[0., -0., -2.99, 5., 5.01, -float('inf'), float('nan'), 2.]]*4)
            y = torch.tensor([[2., 2., 1., 1., 1., 3., 2., -1.]]*4)
            yield item('div-scalar-trunc', Operator(aten.div.Scalar_mode, (2.5,), {'rounding_mode': 'trunc'}),
                       [(x.roll(i, -1),) for i in range(5)])
            yield item('div-tensor-trunc', Operator(aten.div.Tensor_mode, kwargs={'rounding_mode': 'trunc'}),
                       [(x.roll(i,-1), y.roll(2*i,-1)) for i in range(5)])
        if family=='binary-modulus' and dtype!=torch.bool:
            tiny=2.**(-149 if dtype==torch.float32 else -133)
            data=[-float('inf'),-1e28,-16777215.,-3.5,-2.,-1.,-.5,-tiny,-0.,0.,tiny,
                  .25,.75,1.5,2.,2.75,9e22,float('inf'),float('nan')]
            x=torch.tensor([data,data[::-1]],dtype=dtype)
            variants=[(x.roll(i,-1),) for i in range(5)]
            for name in ('fmod','remainder'):
                for divisor in (2.,.25):
                    yield item(f'{name}-{divisor}',Operator(getattr(aten,name).Scalar,(divisor,)),
                               variants,signed_zero=True,normal_replay=True)
        if family=='binary-power' and dtype!=torch.bool:
            class Power(torch.nn.Module):
                def forward(self,x):return aten.pow.Scalar(2,x)

            minimum=-150 if dtype==torch.float32 else -134
            edge=[-float('inf'),-300.,minimum-1,minimum,minimum+.25,minimum+1,-130.,-127.,-126.,
                  -23.25,-10.,-1.,-.5,-0.,0.,.5,1.,4.,31.25,64.,126.,127.,128.,float('inf'),float('nan'),1e8]
            x=torch.tensor((edge*2)[:32],dtype=dtype).reshape(4,8)
            yield item('pow2',Power(),[(x.roll(i,-1),) for i in range(5)],exact=False,
                       tolerance={'atol':0,'rtol':2e-5 if dtype==torch.float32 else .01},normal_replay=True)
        if family == 'distance' and dtype == torch.float32:
            variants = [(torch.randn(4, 8), torch.randn(3, 8)) for _ in range(4)]
            a = torch.randn(4, 8)
            variants += [(a, a[:3].clone())]
            yield item('cdist-euclidean', Operator(aten._cdist_forward.default, (2., 0)),
                       variants, exact=False)
        if family=='condensed-distance' and dtype==torch.float32:
            for shape in ((4,8),(7,4)):
                variants=[(torch.randn(shape),) for _ in range(4)]
                x=torch.randn(shape);x[2]=x[0]
                yield item(f'pdist-{shape}',Operator(aten._pdist_forward.default,(2.,)),
                           variants+[(x,)],exact=False,normal_replay=True)
        if family == 'log' and dtype != torch.bool:
            tiny = 2.**(-149 if dtype == torch.float32 else -133)
            edge = [-float('inf'), -1., -tiny, -0., 0., tiny, tiny*3, .01, .125,
                    .999, 1., 1.001, 2., 10., 1e8, float('inf'), float('nan')]
            x = torch.tensor([edge, edge[::-1]], dtype=dtype)
            for name in ('log', 'log2', 'log10'):
                variants = [(x.roll(i,-1),) for i in range(5)]
                yield item(name, Operator(getattr(aten,name).default), variants, exact=False)
        if family == 'near-one' and dtype != torch.bool:
            tiny = 2.**(-149 if dtype == torch.float32 else -133)
            edge = [-float('inf'), -100., -2., -1., -.999, -.25, -.01, -1e-6, -tiny, -0.,
                    0., tiny, 1e-6, .01, .25, 1., 10., 88.5, 100., float('inf'), float('nan')]
            x = torch.tensor([edge, edge[::-1]], dtype=dtype)
            for name in ('expm1', 'log1p'):
                variants = [(x.roll(i,-1),) for i in range(5)]
                yield item(name, Operator(getattr(aten,name).default), variants,
                           exact=False, signed_zero=True, subnormal_identity=True)
        if family == 'hyperbolic' and dtype != torch.bool:
            tiny=2.**(-149 if dtype==torch.float32 else -133)
            edge=[-float('inf'),-1e35,-100.,-89.,-88.,-1.5,-1.,-.999,-.125,-tiny,-0.,0.,tiny,
                  .00001,.125,.5,.999,1.,1.0001,1.5,64.,88.,89.,89.4,100.,4096.,1e35,float('inf'),float('nan')]
            x=torch.tensor([edge,edge[::-1]],dtype=dtype)
            variants=[(x.roll(i,-1),) for i in range(5)]
            for name in ('sinh','cosh','asinh','acosh','atanh'):
                if name in ('sinh','cosh') and dtype==torch.float32:
                    continue # Torch 2.10 FP32 vector overflow differs near |x|=89.
                yield item(name,Operator(getattr(aten,name).default),variants,exact=False,
                           signed_zero=True,subnormal_identity=name in ('sinh','asinh','atanh'))
        if family == 'inverse-trig' and dtype != torch.bool:
            tiny=2.**(-149 if dtype==torch.float32 else -133)
            edge=[-float('inf'),-1e35,-100.,-2.,-1.00001,-1.,-.9999,-.5,-tiny,-0.,0.,tiny,
                  .125,.41421356,.5,.9999,1.,1.00001,2.,100.,1e35,float('inf'),float('nan')]
            x=torch.tensor([edge,edge[::-1]],dtype=dtype)
            for name in ('atan','asin','acos'):
                yield item(name,Operator(getattr(aten,name).default),[(x.roll(i,-1),) for i in range(5)],
                           exact=False,signed_zero=True,subnormal_identity=name!='acos')
            y=torch.tensor([float('inf'),-float('inf'),-1.,-0.,0.,1.,tiny,2.**-126],dtype=dtype)
            row=x[0].repeat(2)[:32].reshape(4,8);other=y.repeat(4,1)
            variants=[(row.roll(i,-1),other.roll(-i,-1)) for i in range(5)]
            yield item('atan2-dense',Operator(aten.atan2.default),variants,exact=False,signed_zero=True)
            x=torch.tensor([-1.,-0.,0.,1.,float('inf')],dtype=dtype).reshape(5,1)
            y=torch.tensor([-float('inf'),-1.,-0.,0.,1.],dtype=dtype)
            variants=[(x.roll(i,0),y.roll(-i)) for i in range(5)]
            yield item('atan2-broadcast',Operator(aten.atan2.default),variants,exact=False,signed_zero=True)
        if family == 'reduction' and dtype != torch.bool:
            sample = [torch.randn(3, 8).to(dtype) for _ in range(5)]
            yield item('mean-all', Operator(aten.mean.default), [(x,) for x in sample], exact=False)
            yield item('sum-all', Operator(aten.sum.dim_IntList, ([],)), [(x,) for x in sample], exact=False)
        if family == 'variance' and dtype != torch.bool:
            sample = [(torch.randn(2,4,8).to(dtype),) for _ in range(5)]
            yield item('var-dim',Operator(aten.var.dim,([1],True,True)),sample,exact=False)
            yield item('var-all',Operator(aten.var.correction,kwargs={'correction':0}),sample,exact=False)
        if family == 'ordered-reduction' and dtype != torch.bool:
            tiny=2.**(-149 if dtype==torch.float32 else -133)
            x=torch.tensor([[-0.,0.,-1.,-2.,-3.,-4.,-tiny,-1.],
                            [0.,-0.,1.,2.,3.,4.,tiny,1.],
                            [float('nan'),float('nan'),-float('inf'),0.,-0.,1.,1.,0.]],
                            dtype=dtype)
            for target in (aten.amax.default,aten.amin.default):
                for dims,keep in (([-1],False),([0],True),([],False)):
                    variants=[(x.roll(i,-1),) for i in range(5)]
                    yield item(f'{target._schema.name.split("::")[-1]}-{dims}-{keep}',
                               Operator(target,(dims,keep)),variants,signed_zero=True)
        if family == 'arg-reduction' and dtype != torch.bool:
            x=torch.tensor([[-0.,0.,-1.,-2.,-3.,-4.,-5.,-1.],
                            [0.,-0.,1.,2.,3.,4.,4.,1.],
                            [float('nan'),float('nan'),-float('inf'),0.,-0.,1.,1.,0.]],dtype=dtype)
            variants=[(x.roll(i,-1),) for i in range(5)]
            pairs=((aten.argmax.default,(-1,)), (aten.argmin.default,(None,False)),
                   (aten.max.dim,(-1,False)), (aten.min.dim,(0,True)))
            for target, tail in pairs:
                yield item(target._schema.name.split('::')[-1],Operator(target,tail),
                           variants,signed_zero=True,normal_replay=True)
        if family == 'ranking' and dtype != torch.bool:
            x=torch.tensor([-float('inf'),float('nan'),-1.,0.,100.,-3.,1.,float('inf')],dtype=dtype)
            variants=[(torch.stack((x.roll(i),x.roll(-i))).contiguous(),) for i in range(5)]
            yield item('sort-last',Operator(aten.sort.default,(-1,False)),variants,normal_replay=True)
            yield item('topk-last',Operator(aten.topk.default,(3,-1,True,True)),variants,normal_replay=True)
            # First axis of the 5x5x5 inventory geometry; stride 25 keeps each column distinct.
            cubes=[(x.repeat(16)[:125].roll(i).reshape(5,5,5).contiguous(),) for i in range(5)]
            yield item('sort-first',Operator(aten.sort.default,(0,False)),cubes,normal_replay=True)
            yield item('topk-first',Operator(aten.topk.default,(3,0,True,True)),cubes,normal_replay=True)
        if family == 'indexed-update' and dtype != torch.bool:
            class Update(torch.nn.Module):
                def __init__(self,kind):
                    super().__init__();self.kind=kind

                def forward(self,base,indices,src=None):
                    if self.kind=='value':return aten.scatter.value(base,-1,indices,-0.)
                    if self.kind=='src':return aten.scatter.src(base,0,indices,src)
                    if self.kind=='add':return aten.scatter_add.default(base,0,indices,src)
                    if self.kind=='reduce':return aten.scatter_reduce.two(base,0,indices,src,'sum',include_self=False)
                    return aten.index_put.default(base,[indices],src,False)

            base=torch.randn(4,6).to(dtype);base[0,-1]=-0.;base[-1,-1]=float('nan')
            src=torch.randn(2,3).to(dtype);src[1,1]=-0.;src[0,0]=float('nan')
            indices=torch.tensor([[0,2,1],[0,3,1]],dtype=torch.int64)
            variants=[(base.roll(i,0),indices.roll(i,1),src.roll(i,0)) for i in range(5)]
            for kind in ('src','add','reduce'):
                cancellation_base=torch.full_like(base,1e20)
                cancellation=torch.tensor([[-1e20]*3,[0.5]*3],dtype=dtype)
                edge=(cancellation_base,torch.zeros_like(indices),cancellation)
                examples=variants+[edge] if kind in ('add','reduce') else variants
                invalid=[(base,torch.full_like(indices,4),src)]
                yield item('scatter-'+kind,Update(kind),examples,exact=kind=='src',
                           invalid_inputs=invalid,signed_zero=kind=='src',normal_replay=True)
            yield item('scatter-value',Update('value'),[v[:2] for v in variants],signed_zero=True,
                       invalid_inputs=[(base,torch.full_like(indices,-1))],normal_replay=True)
            rows=src.repeat(1,2)
            vectors=[(base,torch.tensor([i%4-4,(i+2)%4]),rows.roll(i,0)) for i in range(5)]
            yield item('index-put-vector',Update('index-put'),vectors,signed_zero=True,
                       invalid_inputs=[(base,torch.tensor([-5,1]),rows)],normal_replay=True)
        if family=='masked-scatter' and dtype!=torch.bool:
            base=torch.randn(3,8).to(dtype);base[0,0]=-0.
            source=torch.randn(26).to(dtype);source[:2]=torch.tensor([float('nan'),-0.],dtype=dtype)
            mask=torch.rand(3,8)>.5
            variants=[(base,mask.roll(i,-1),source.roll(i)) for i in range(3)]
            variants.extend((base,torch.full_like(mask,flag),source) for flag in (False,True))
            yield item('masked-scatter',Operator(aten.masked_scatter.default),variants,
                       signed_zero=True,normal_replay=True)
        if family == 'affine' and dtype != torch.bool:
            for bias_shape in ((8,), (3, 8)):
                variants = [(torch.randn(bias_shape).to(dtype), torch.randn(3, 4).to(dtype),
                             torch.randn(4, 8).to(dtype)) for _ in range(5)]
                yield item(f'addmm-bias{len(bias_shape)}', Operator(aten.addmm.default), variants, exact=False)
                if len(bias_shape) == 2:
                    yield item('addmm-scaled', Operator(aten.addmm.default, kwargs={'alpha': .6, 'beta': .2}),
                               variants, exact=False)
                    nan_bias = [(torch.full_like(args[0], float('nan')), *args[1:]) for args in variants]
                    yield item('addmm-inactive-bias', Operator(aten.addmm.default, kwargs={'beta': 0}),
                               nan_bias, exact=False)
        if family == 'extrema' and dtype != torch.bool:
            tiny = 2.**(-149 if dtype == torch.float32 else -133)
            left = torch.tensor([[-0., 0., float('inf'), float('-inf'), float('nan'), tiny, 1., -1.],
                                 [1., -1., float('nan'), 1., 0., -tiny, -0., 0.]], dtype=dtype)
            right = torch.tensor([[0., -0., -float('inf'), float('inf'), -1., 0., 1., -1.]], dtype=dtype)
            for op in (aten.maximum.default, aten.minimum.default, aten.clamp.Tensor):
                class Extrema(torch.nn.Module):
                    def __init__(self, op):
                        super().__init__()
                        self.op = op

                    def forward(self, x, y):
                        return self.op(x, y, torch.zeros_like(y)) if self.op == aten.clamp.Tensor else self.op(x, y)

                variants = [(left.roll(i,-1), right.roll(2*i,-1)) for i in range(5)]
                yield item(op._schema.name.split('::')[-1], Extrema(op), variants, signed_zero=True)
        if family == 'bitwise' and dtype == torch.bool:
            for label in ('and', 'or', 'xor'):
                packet = getattr(aten, f'bitwise_{label}')
                bases = [(logical_left.roll(i,-1),logical_left.flip(-1).roll(i+1,-1)) for i in range(5)]
                yield item(f'bitwise-{label}-tensor', Operator(packet.Tensor), bases)
                yield item(f'bitwise-{label}-scalar', Operator(packet.Scalar, (True,)), [(v[0],) for v in bases])
        if family == 'bitwise-integer' and dtype == torch.bool:
            x=torch.tensor([[True,False,True,True,False,True,False,False]]*4)
            variants=[(x.roll(i,1),) for i in range(5)]
            for label in ('and','or','xor'):
                op=getattr(aten,f'bitwise_{label}').Scalar
                for scalar in (2,-2147483648):
                    yield item(f'bitwise-{label}-{scalar}',Operator(op,(scalar,)),variants,normal_replay=True)
        if family == 'norm' and dtype != torch.bool:
            for shape, dims in (((2, 3, 16), (16,)), ((2, 4, 8), (2, 4, 8))):
                variants = [(torch.randn(shape).to(dtype), torch.randn(dims).to(dtype),
                             torch.randn(dims).to(dtype)) for _ in range(5)]

                class LayerNorm(torch.nn.Module):
                    def __init__(self, dims):
                        super().__init__()
                        self.dims = dims

                    def forward(self, x, weight, bias):
                        return aten.native_layer_norm.default(x, self.dims, weight, bias, 1e-5)

                yield item(f'layernorm-{len(dims)}', LayerNorm(dims), variants, exact=False)
        if family == 'norm' and dtype == torch.float32:
            variants = [(torch.randn((1, 4, 3, 3)), torch.randn(4), torch.randn(4)) for _ in range(5)]
            yield item('groupnorm', Operator(aten.native_group_norm.default, (1, 4, 9, 2, 1e-5)),
                       variants, exact=False)
        if family == 'output' and dtype != torch.bool:
            variants = [(torch.randn(2,3,4).to(dtype),) for _ in range(5)]
            yield item('strided-output', OutputViews(), variants, exact_layout=True)
            variants = [(torch.randn(1,4,3,3).to(dtype), torch.rand(4).to(dtype),
                         torch.rand(4).to(dtype), torch.randn(4).to(dtype),
                         (torch.rand(4)+.5).to(dtype)) for _ in range(5)]
            yield item('batchnorm-stats', Operator(aten._native_batch_norm_legit_no_training.default,
                                                   (.1,1e-5)), variants, exact=False, exact_layout=True)
            yield item('batchnorm-eval-stats', Operator(aten._native_batch_norm_legit.default,
                                                        (False,.1,1e-5)), variants, exact=False, exact_layout=True)
        if family == 'constant' and dtype != torch.bool:
            variants = [(torch.randn(3, 16).to(dtype),) for _ in range(5)]
            yield item('dropout', Operator(aten.native_dropout.default, (.25, False)), variants)

            class Fill(torch.nn.Module):
                def forward(self, x):
                    filled = aten.fill.Scalar(x, .125)
                    return x + filled, filled

            yield item('fill', Fill(), variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('lookup', 'logic', 'vision', 'divide',
                                             'border', 'pointwise', 'reduction', 'affine', 'norm', 'constant',
                                             'extrema', 'bitwise', 'rounding', 'division-mode', 'distance',
                                             'log', 'near-one', 'output', 'variance',
                                             'ordered-reduction', 'arg-reduction', 'hyperbolic', 'ranking',
                                             'inverse-trig', 'indexed-update', 'condensed-distance',
                                             'indexed-pool', 'column-fold', 'bitwise-integer', 'masked-scatter',
                                             'binary-modulus', 'binary-power', 'tangent', 'output-writeback',
                                             'compact-indices', 'embedding-bag','real-fft'), required=True)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'bool'), action='append')
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--match', help='Run only cases whose name contains this text.')
    args = parser.parse_args()
    selected = [case for case in cases(args.family, [getattr(torch, d) for d in args.dtype or ('float32', 'bfloat16')])
                if not args.match or args.match in case['name']]
    rows = run_cases(selected, args.out, compile_workers=args.workers)
    raise SystemExit(1 if not rows or any(row['status'] != 'passed' for row in rows) else 0)


if __name__ == '__main__':
    main()
