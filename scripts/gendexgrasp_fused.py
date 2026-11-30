"""Fused exact nearest-pair searches for the released aligned contact objective.

Only discrete pair selection runs here. The original winning-pair loss and
gradients are still computed in PyTorch. Avoids storing B*N*M distance arrays.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _contact(H,P,N,OUT, NH:tl.constexpr,NO:tl.constexpr,HB:tl.constexpr,HN:tl.constexpr,HD:tl.constexpr,
             PS:tl.constexpr,PD:tl.constexpr,NS:tl.constexpr,ND:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0);o=tl.program_id(1);i=tl.arange(0,BLOCK);mask=i<NH
    hx=tl.load(H+b*HB+i*HN,mask,0);hy=tl.load(H+b*HB+i*HN+HD,mask,0);hz=tl.load(H+b*HB+i*HN+2*HD,mask,0)
    px=tl.load(P+o*PS);py=tl.load(P+o*PS+PD);pz=tl.load(P+o*PS+2*PD)
    nx=tl.load(N+o*NS);ny=tl.load(N+o*NS+ND);nz=tl.load(N+o*NS+2*ND)
    dx=hx-px;dy=hy-py;dz=hz-pz;distance=libdevice.sqrt_rn(dx*dx+dy*dy+dz*dz)
    # Match the FP32 GEMM accumulation used by the reference hand-normal dot.
    dot=tl.fma(hz,nz,tl.fma(hy,ny,hx*nx))-(px*nx+py*ny+pz*nz)
    alignment=tl.div_rn(dot,distance+1e-5);score=distance*libdevice.exp(2*(1-alignment));score=tl.where(mask,score,float('inf'))
    winner=tl.argmin(score,0,tie_break_left=True);tl.store(OUT+b*NO+o,winner)

@triton.jit
def _penetration(H,P,OUT,NH:tl.constexpr,NO:tl.constexpr,HB:tl.constexpr,HN:tl.constexpr,HD:tl.constexpr,
                 PS:tl.constexpr,PD:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);i=tl.arange(0,BLOCK);mask=i<NO
    hx=tl.load(H+b*HB+h*HN);hy=tl.load(H+b*HB+h*HN+HD);hz=tl.load(H+b*HB+h*HN+2*HD)
    px=tl.load(P+i*PS,mask,0);py=tl.load(P+i*PS+PD,mask,0);pz=tl.load(P+i*PS+2*PD,mask,0)
    dx=hx-px;dy=hy-py;dz=hz-pz;score=tl.where(mask,libdevice.sqrt_rn(dx*dx+dy*dy+dz*dz),float('inf'))
    winner=tl.argmin(score,0,tie_break_left=True);tl.store(OUT+b*NH+h,winner)

def nearest_indices(hand,points,normals):
    assert hand.is_cuda and hand.dtype==points.dtype==normals.dtype==torch.float32
    b,nh,_=hand.shape;no=len(points);contact=torch.empty((b,no),dtype=torch.long,device=hand.device)
    _contact[(b,no)](hand,points,normals,contact,nh,no,*hand.stride(),*points.stride(),*normals.stride(),triton.next_power_of_2(nh),enable_fp_fusion=False)
    # Preserve cdist's exact float32 near-tie ordering for penetration. A fused
    # norm differs by one ULP on rare equidistant samples; keep the stock query.
    nearest=torch.cdist(hand,points[None].expand(b,-1,-1),compute_mode='donot_use_mm_for_euclid_dist').argmin(-1)
    return contact,nearest
