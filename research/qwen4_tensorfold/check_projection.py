"""Compare the packed and dense ports with the recipe's compiled BF16 kernel."""
import ctypes as C
import json,sys
from pathlib import Path
import numpy as np
import torch
build,out=map(Path,sys.argv[1:])
lib=C.CDLL(str(build/"kernels.so"))
lib.proj.argtypes=[C.c_int]+[C.c_void_p]*5+[C.c_int,C.c_void_p]
driver=C.CDLL("libcuda.so.1")
def ok(code): assert code==0,code
torch.manual_seed(25)
stream=torch.cuda.current_stream().cuda_stream
module=C.c_void_p();func=C.c_void_p()
ok(driver.cuModuleLoad(C.byref(module),str(build/"bin/fatbin/qmmf.fatbin").encode()))
name=b"_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
ok(driver.cuModuleGetFunction(C.byref(func),module,name))
result=[]
for i in range(40):
    root=build/"weights"
    if not (root/f"{i}.dense").exists():continue
    planes=[torch.from_numpy(np.fromfile(root/f"{i}.{n}",dtype="uint8")).cuda() for n in ("dense","low","ex","hdr")]
    for rows in (1,4,8,16):
        x=torch.randn(rows,2048,device="cuda",dtype=torch.bfloat16)
        y=torch.empty(rows,12352,device='cuda',dtype=torch.bfloat16)
        args=[C.c_void_p(v) for v in [x.data_ptr(),planes[0].data_ptr(),0]]+[C.c_float(1)]+[C.c_void_p(y.data_ptr()),C.c_void_p(0)]+[C.c_int(v) for v in (rows,12352,2048,1,12416,2048,1)]
        pointers=(C.c_void_p*len(args))(*[C.addressof(v) for v in args])
        ok(driver.cuLaunchKernel(func,193,1,1,128,1,1,40960,C.c_void_p(stream),pointers,None))
        ref=y.clone()
        for mode in (0,1):
            ok(lib.proj(mode,x.data_ptr(),planes[mode].data_ptr(),planes[2].data_ptr(),planes[3].data_ptr(),y.data_ptr(),rows,stream))
            bad=(y.view(torch.int16)!=ref.view(torch.int16)).sum().item()
            result.append([i,rows,mode,ref.numel(),bad])
            assert not bad,(i,rows,mode,bad)
out.write_text(json.dumps(result))
print(len(result),sum(row[3] for row in result if row[2]))
