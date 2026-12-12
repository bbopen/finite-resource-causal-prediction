"""Capture separate batch-one graphs for stock, packed, dense and audit."""
import ctypes
import json
from pathlib import Path
import numpy as np
import torch
from bench import encode
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

root=Path('/race')
mode='stock'
hook_calls=0
audits=[]
lib=ctypes.CDLL(str(root/'matched.so'))
lib.run.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*2+[ctypes.c_void_p]


def prepare(weight):
    n,k=weight.shape
    assert (n,k)==(12352,2048)
    bits=weight.detach().view(torch.uint16).cpu().numpy()
    layout=np.ascontiguousarray(bits.reshape(n//8,8,k//128,8,16).transpose(0,2,1,4,3)).reshape(n,k)
    low,exps,headers,_=encode(layout)
    state=[torch.from_numpy(a).to(weight.device) for a in (layout,low,exps,headers)]
    difference=torch.zeros((),dtype=torch.int32,device=weight.device)
    audits.append(difference)
    return state,difference


def project(x,weight,cache):
    global hook_calls
    if mode=='stock' or x.shape != (1,2048):
        return bf16_gemm_dispatch(x,weight,None)
    hook_calls+=1
    planes,difference=cache
    y=torch.empty((1,12352),dtype=x.dtype,device=x.device)
    status=lib.run(mode!='dense',256,*[v.data_ptr() for v in planes],x.data_ptr(),y.data_ptr(),
                   12352,2048,torch.cuda.current_stream().cuda_stream)
    assert status==0, status
    if mode=='audit':
        ref=bf16_gemm_dispatch(x,weight,None)
        difference.copy_((ref.view(torch.int16)!=y.view(torch.int16)).sum())
        return ref
    return y


def log_sample():
    assert len(audits)==30, len(audits)
    with (root/'audit.jsonl').open('a') as f:
        f.write(json.dumps(torch.stack(audits).tolist())+'\n')
