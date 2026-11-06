"""Logical mapping/action analysis. No inferred physical DMA, bank or address rules."""
from dataclasses import dataclass,asdict
from itertools import product
import math
from .io import InputError,digest
from .ir import DTYPES

@dataclass(frozen=True)
class TensorContract:
    shape: tuple
    dtype: str
    stride: tuple
    offset: int=0
    storage: str='input'
    alias: str|None=None
    mutation: str='read_only'
    state: str='stateless'
    def validate(self):
        if (self.dtype not in DTYPES or not 1<=len(self.shape)<=8 or len(self.stride)!=len(self.shape)
                or any(type(n) is not int or n<1 for n in self.shape)
                or any(type(n) is not int or n<0 for n in self.stride) or type(self.offset) is not int or self.offset<0
                or self.mutation not in ('read_only','write','read_write') or not self.state):
            raise InputError('invalid tensor/state contract')
        return self
    @property
    def fingerprint(self):self.validate();return digest(asdict(self))

def positive(values):
    if any(type(n) is not int or not 1<=n<=2**31 for n in values):raise InputError('positive bounded dimensions required')

def gemm(m,n,k,*,tile=None,order='mnk',reuse_a=False,reuse_b=False,
         keep_partial=True,double_buffer=False,pad=False,dtype='bfloat16',scratch_bytes=None):
    """C[m,n]=A[m,k] B[k,n]. Declared persistent tile caches are logical scratch."""
    tile=(m,n,k) if tile is None else tile
    if len(tile)!=3:raise InputError('three tile dimensions required')
    if any(type(x) is not bool for x in (reuse_a,reuse_b,keep_partial,double_buffer,pad)):
        raise InputError('mapping flags must be booleans')
    if scratch_bytes is not None and (type(scratch_bytes) is not int or scratch_bytes<1):raise InputError('invalid scratch capacity')
    positive((m,n,k,*tile))
    if len(tile)!=3 or sorted(order)!=['k','m','n'] or dtype not in DTYPES:raise InputError('invalid GEMM mapping')
    sizes=dict(zip('mnk',(m,n,k)));tiles=dict(zip('mnk',tile));counts={d:math.ceil(sizes[d]/tiles[d]) for d in 'mnk'}
    if math.prod(counts.values())>1_000_000:raise InputError('mapping analysis exceeds tile budget')
    unit=DTYPES[dtype];seen_a=set();seen_b=set();read_a=read_b=read_c=write_c=work=calls=0
    transfers=0
    for indices in product(*(range(counts[d]) for d in order)):
        idx=dict(zip(order,indices));extent={d:tiles[d] if pad else min(tiles[d],sizes[d]-idx[d]*tiles[d]) for d in 'mnk'}
        a=(idx['m'],idx['k']);b=(idx['k'],idx['n']);aa=extent['m']*extent['k']*unit;bb=extent['k']*extent['n']*unit;cc=extent['m']*extent['n']*4
        if not reuse_a or a not in seen_a:read_a+=aa;transfers+=1;seen_a.add(a)
        if not reuse_b or b not in seen_b:read_b+=bb;transfers+=1;seen_b.add(b)
        if not keep_partial:
            if idx['k']>0:read_c+=cc;transfers+=1
            write_c+=cc;transfers+=1
        elif idx['k']==counts['k']-1:write_c+=cc;transfers+=1
        work+=2*extent['m']*extent['n']*extent['k'];calls+=1
    # Explicit persistent-cache implementation, not an ideal cache inferred from loop order.
    mm=counts['m']*tile[0] if pad else m;nn=counts['n']*tile[1] if pad else n;kk=counts['k']*tile[2] if pad else k
    a_capacity=mm*kk*unit if reuse_a else min(mm,tile[0])*min(kk,tile[2])*unit
    b_capacity=kk*nn*unit if reuse_b else min(kk,tile[2])*min(nn,tile[1])*unit
    # Interleaved k-major order needs all output accumulators live.
    acc=mm*nn*4 if keep_partial and order.index('k')<2 else min(mm,tile[0])*min(nn,tile[1])*4
    buffers=(a_capacity+b_capacity)*(2 if double_buffer else 1)+acc
    legal=scratch_bytes is None or buffers<=scratch_bytes
    return {'family':'gemm','flops':work,'useful_flops':2*m*n*k,'logical_reads':{'A':read_a,'B':read_b,'partial':read_c},
        'logical_writes':{'C_fp32':write_c},'transfer_bytes':read_a+read_b+read_c+write_c,'transfer_count':transfers,
        'kernel_calls':calls,'synchronizations':calls,'scratch_bytes':buffers,'legal':legal,
        'residency':{'A':reuse_a,'B':reuse_b,'partial':keep_partial},'physical_dma_bytes':None,
        'mapping':{'tile':list(tile),'order':order,'padding':pad,'double_buffer':double_buffer},
        'limitations':['logical FP32 accumulator traffic; final dtype cast separate','declared caches require backend realization']}

def reduction(rows,columns,*,tile=256,dtype='bfloat16',double_buffer=False):
    positive((rows,columns,tile))
    if dtype not in DTYPES:raise InputError('unsupported dtype')
    chunks=math.ceil(columns/tile);partial=rows*chunks*4 if chunks>1 else 0
    return {'family':'reduction','flops':rows*(columns-1),'transfer_bytes':rows*columns*DTYPES[dtype]+2*partial+rows*4,
        'transfer_count':rows*chunks+(2*rows*chunks if chunks>1 else 0)+rows,'kernel_calls':chunks+int(chunks>1),
        'synchronizations':int(chunks>1),'scratch_bytes':min(columns,tile)*DTYPES[dtype]*(2 if double_buffer else 1)+4,
        'logical_partial_bytes':partial,'physical_dma_bytes':None,'legal':True}


def legal_mapping(features,capabilities):
    """Only advertise executable mappings represented by the selected adapter."""
    reasons=[]
    if features['family'] not in capabilities.get('families',[]):reasons.append('missing family translator')
    if any(features.get('residency',{}).get(k) for k in ('A','B')) and not capabilities.get('persistent_cache'):
        reasons.append('persistent cache not expressible by this compiler adapter')
    if features.get('mapping',{}).get('double_buffer') and not capabilities.get('double_buffer'):
        reasons.append('double buffering not expressible by this compiler adapter')
    if not features.get('legal'):reasons.append('declared memory capacity exceeded')
    return {'legal':not reasons,'reasons':reasons,'compiler_schedule_confirmed':False}


def action_estimate(features,prices):
    """Optional action prices; unknown energy/time costs remain unknown, never zero."""
    actions={'flops':features['flops'],'logical_transfer_bytes':features['transfer_bytes'],
             'transfers':features['transfer_count'],'kernel_calls':features['kernel_calls']}
    missing=[name for name,count in actions.items() if count and name not in prices]
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in prices.values()):raise InputError('invalid action price')
    return {'actions':actions,'cost':None if missing else sum(count*prices.get(name,0) for name,count in actions.items()),
            'missing_prices':missing,'physical_energy_claim':False}
