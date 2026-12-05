"""One packed expert bank, two orientations. All BF16 dot-products accumulate in FP32."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode(B, S, row, col, K:tl.constexpr, ok):
    ix = row * (K//2) + col//2
    code = (tl.load(B+ix, ok, other=0).to(tl.int32) >> (4*(col%2))) & 15
    exponent = tl.load(S + row*(K//32) + col//32, ok, other=127).to(tl.int32)
    m = code & 7
    fp32 = ((code >> 3) << 31) | ((exponent - 1 + (m//2)) << 23) | (tl.where(m==1, 0, m%2) << 22)
    fp32 = tl.where(m==0, (code >> 3) << 31, fp32)
    return fp32.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _expand(B,S,Y,R:tl.constexpr,K:tl.constexpr,T:tl.constexpr):
    t=tl.program_id(0)*T+tl.arange(0,T)
    w=_decode(B,S,t//K,t%K,K,t<R*K)
    tl.store(Y+t,w,t<R*K)


def expand(blocks,scales):
    R,K=blocks.shape[0],blocks.shape[1]*2
    y=torch.empty((R,K),device=blocks.device,dtype=torch.bfloat16)
    _expand[(triton.cdiv(R*K,512),)](blocks,scales,y,R,K,512)
    return y


@triton.jit
def _mm(X,W,S,Y, M:tl.constexpr, R:tl.constexpr, K:tl.constexpr, BACK:tl.constexpr, FORMAT:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr, WEIGHT_SCALE:tl.constexpr, SPLIT:tl.constexpr):
    outs=K if BACK else R
    inner=R if BACK else K
    m=tl.program_id(1)*BM+tl.arange(0,BM)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for j in range((inner+BK*SPLIT-1)//(BK*SPLIT)):
        ix=(j*SPLIT+tl.program_id(2))*BK+ki
        a=tl.load(X+m[:,None]*inner+ix[None,:], (m[:,None]<M)&(ix[None,:]<inner),other=0)
        if BACK:
            row=ix[:,None]
            col=n[None,:]
        else:
            # Load in contiguous original storage order before a register transpose.
            row=n[:,None]
            col=ix[None,:]
        ok=(row<R)&(col<K)
        if FORMAT==0:
            wt=_decode(W,S,row,col,K,ok)
        else:
            wt=tl.load(W+row*K+col,ok,other=0.0).to(tl.bfloat16)
        if BACK:
            b=wt
        else:
            b=tl.trans(wt)
        acc=tl.dot(a,b,acc)
    tl.store(Y+tl.program_id(2)*M*outs+m[:,None]*outs+n[None,:],acc*WEIGHT_SCALE,(m[:,None]<M)&(n[None,:]<outs))


@triton.jit
def _sum_split(X,Y,L:tl.constexpr,SPLIT:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    val=tl.full((T,),0,tl.float32)
    for j in tl.static_range(SPLIT):
        val+=tl.load(X+j*L+i,i<L,other=0.0)
    tl.store(Y+i,val,i<L)


def product(x,w,s,back,fmt,weight_scale=1,tile=(16,64,32,4),split=1):
    r=w.shape[0];k=w.shape[1]*(2 if fmt==0 else 1);m=x.shape[0];out=k if back else r
    y=torch.empty((m,out),device=x.device,dtype=x.dtype)
    bm,bn,bk,nw=tile
    tmp=y if split==1 else torch.empty((split,m,out),device=x.device,dtype=torch.float32)
    _mm[(triton.cdiv(out,bn),triton.cdiv(m,bm),split)](x,w,s,tmp,m,r,k,back,fmt,bm,bn,bk,weight_scale,split,num_warps=nw)
    if split>1:
        _sum_split[(triton.cdiv(m*out,256),)](tmp,y,m*out,split,256)
    return y

def split_fp8(x):
    # BF16 -> FP8 hi plus scaled residual. This kernel is tested for residual and outlier loss.
    peak=x.abs().max().float().clamp_min(2.0**-72)
    scale=torch.exp2(torch.ceil(torch.log2(peak/256)))
    scaled=x.float()/scale
    hi=scaled.to(torch.float8_e4m3fn)
    lo=((scaled-hi.float())*16).to(torch.float8_e4m3fn)
    reconstructed=(hi.float()+lo.float()/16)*scale
    return hi,lo,scale,reconstructed


@triton.jit
def _expand_e4m3(C,Y, L:tl.constexpr, SCALE:tl.constexpr, T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    w=tl.load(C+i,i<L,other=0.0).to(tl.bfloat16)
    tl.store(Y+i,w*SCALE,i<L)


def expand_e4m3(codes,scale):
    dense=torch.empty(codes.shape,device=codes.device,dtype=torch.bfloat16)
    _expand_e4m3[(triton.cdiv(codes.numel(),512),)](codes,dense,codes.numel(),scale,512)
    return dense


class RematerializedProduct(torch.autograd.Function):
    """Canonical contiguous [K,N] codes: replay stock cuBLAS layout and arithmetic in both directions."""
    @staticmethod
    def forward(ctx,x,codes,scale):
        ctx.save_for_backward(codes)
        ctx.scale=scale
        return x @ expand_e4m3(codes,scale)

    @staticmethod
    def backward(ctx,grad):
        (codes,)=ctx.saved_tensors
        return grad @ expand_e4m3(codes,ctx.scale).T, None, None


@triton.jit
def _expand_canonical_raw(B,S,Y,R:tl.constexpr,K:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    col=i//R
    row=i%R
    code=(tl.load(B + col//2*R+row,i<R*K,other=0).to(tl.int32)>>(4*(col%2)))&15
    e=tl.load(S + col//32*R+row,i<R*K,other=127).to(tl.int32)
    mag=code&7
    bits=((code>>3)<<31) | ((e-1+mag//2)<<23) | (tl.where(mag==1,0,mag%2)<<22)
    bits=tl.where(mag==0,(code>>3)<<31,bits)
    tl.store(Y+i,bits.to(tl.float32,bitcast=True).to(tl.bfloat16),i<R*K)


def expand_canonical_raw(blocks,scales):
    k=blocks.shape[0]*2;r=blocks.shape[1]
    y=torch.empty((k,r),device=blocks.device,dtype=torch.bfloat16)
    _expand_canonical_raw[(triton.cdiv(k*r,512),)](blocks,scales,y,r,k,512)
    return y


class RematerializedRawProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,blocks,scales):
        ctx.save_for_backward(blocks,scales)
        return x @ expand_canonical_raw(blocks,scales)
    @staticmethod
    def backward(ctx,grad):
        return grad @ expand_canonical_raw(*ctx.saved_tensors).T,None,None
