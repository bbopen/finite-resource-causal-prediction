"""Check SMT-LIB/Fixpoint obligations with native Z3's C API."""
from ctypes import CDLL, c_char_p as String, c_uint as UInt, c_void_p as Ptr, POINTER, byref
from importlib.resources import files
from platform import system
from pathlib import Path
import json
Z = CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
def declare(name, args, out):
    fn=getattr(Z,name)
    fn.argtypes=args
    fn.restype=out
    return fn

newcfg=declare('Z3_mk_config',[],Ptr)
newctx=declare('Z3_mk_context',[Ptr],Ptr)
delcfg=declare('Z3_del_config',[Ptr],None)
delctx=declare('Z3_del_context',[Ptr],None)
evalstr=declare('Z3_eval_smtlib2_string',[Ptr,String],String)
newfp=declare('Z3_mk_fixedpoint',[Ptr],Ptr)
incfp=declare('Z3_fixedpoint_inc_ref',[Ptr,Ptr],None)
decfp=declare('Z3_fixedpoint_dec_ref',[Ptr,Ptr],None)
fpfile=declare('Z3_fixedpoint_from_string',[Ptr,Ptr,String],Ptr)
vecsize=declare('Z3_ast_vector_size',[Ptr,Ptr],UInt)
vecget=declare('Z3_ast_vector_get',[Ptr,Ptr,UInt],Ptr)
query=declare('Z3_fixedpoint_query',[Ptr,Ptr,Ptr],int)
answer=declare('Z3_fixedpoint_get_answer',[Ptr,Ptr],Ptr)
strast=declare('Z3_ast_to_string',[Ptr,Ptr],String)
getver=declare('Z3_get_version',[POINTER(UInt)]*4,None)

def run(path):
    cfg=newcfg(); ctx=newctx(cfg); delcfg(cfg)
    try:
        script=path.read_bytes()
        if path.name.startswith("horn_"):
            fp=newfp(ctx); incfp(ctx,fp)
            try:
                queries=fpfile(ctx,fp,script)
                assert vecsize(ctx,queries)==1
                result={-1:"unsat",0:"unknown",1:"sat"}[query(ctx,fp,vecget(ctx,queries,0))]
                invariant=strast(ctx,answer(ctx,fp)).decode()
                return dict(result=result,answer=invariant)
            finally: decfp(ctx,fp)
        return dict(result=evalstr(ctx,script).decode().strip())
    finally: delctx(ctx)

def main():
    root=Path(__file__).resolve().parent
    version=[UInt() for _ in range(4)]
    getver(*(byref(x) for x in version))
    results={'z3_version':'.'.join(str(x.value) for x in version),'queries':{}}
    for path in sorted((root/"smt").glob("*.smt2")):
        record=run(path)
        want='sat' if path.stem.endswith(('_control', '_counterexample')) else 'unsat'
        if record['result']!=want: raise ValueError((path,record))
        results['queries'][path.stem]=record
        print(path.stem,record['result'],flush=True)
    (root/'z3_results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__': main()
