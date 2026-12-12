"""Check the INT8 path against the pinned recipe's exhaustive BF16 head kernel."""
from pathlib import Path
import ctypes as C,json,sys,os
import numpy as np
import torch

build,out=map(Path,sys.argv[1:])
root=build/"weights"; arm=build/"check-mode";arm.write_bytes(b'2')
os.environ.update(Q4_ABLATION_MODE=str(arm),Q4_ABLATION_WEIGHTS=str(root))
torch.manual_seed(47)
s=torch.cuda.current_stream().cuda_stream
driver=C.CDLL("libcuda.so.1")
def ok(code): assert code==0,code
module=C.c_void_p();f=C.c_void_p()
ok(driver.cuModuleLoad(C.byref(module),str(build/"bin/fatbin/qmmf.fatbin").encode()))
name=b"_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
ok(driver.cuModuleGetFunction(C.byref(f),module,name))
lib=C.CDLL(str(build/"libq4bridge.so"));lib.q4init()
lib.q4head.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p]
v,k=248320,2048
native=torch.from_numpy(np.memmap(root/'head',mode='c',dtype='uint16',shape=(v,k))).cuda().reshape(-1,8,8,k//64,4,2,4,2).permute(0,3,1,4,2,6,5,7).contiguous()
results=[]
for rep in range(8):
    for m in (1,4,8,16):
        x=torch.randn(m,k,dtype=torch.bfloat16,device='cuda')
        if rep==0:x[0].zero_()
        ref=torch.empty(m,v,dtype=torch.bfloat16,device='cuda')
        result=torch.empty_like(ref)
        args=[C.c_void_p(x.data_ptr()),C.c_void_p(native.data_ptr()),C.c_void_p(0),C.c_float(1),C.c_void_p(ref.data_ptr()),C.c_void_p(0)]+[C.c_int(a) for a in (m,v,k,1,v,k,1)]
        pp=(C.c_void_p*len(args))(*[C.addressof(a) for a in args])
        ok(driver.cuLaunchKernel(f,v//64,1,1,128,1,1,40960,C.c_void_p(s),pp,None))
        assert lib.q4head(m,x.data_ptr(),result.data_ptr(),s)==1
        vs,ids=ref.max(-1);vy,iy=result.max(-1)
        results.append(dict(rows=m,ref=ids.tolist(),actual=iy.tolist(),value_matches=int((vs.view(torch.int16)==vy.view(torch.int16)).sum())))
out.write_text(json.dumps(results))
assert all(r['ref']==r['actual'] and r['value_matches']==r['rows'] for r in results)
print("Compared",sum(r['rows'] for r in results),"greedy IDs and BF16 winning scores.")
