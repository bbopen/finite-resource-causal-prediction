"""Exact band/roundoff certificates for local BitFSAI projection on a screened chain.

When a C++ compiler is available, audit the bundled upstream header on an FP32 data set.
The optional test does not affect the mathematical results file.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import ctypes
from importlib.resources import files
from platform import system
import hashlib
import json
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SMT=HERE/"smt"
LIB=ctypes.CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
Ptr=ctypes.c_void_p
String=ctypes.c_char_p
for name,args,ret in [
    ("Z3_mk_config",[],Ptr),("Z3_mk_context",[Ptr],Ptr),
    ("Z3_del_config",[Ptr],None),("Z3_del_context",[Ptr],None),
    ("Z3_eval_smtlib2_string",[Ptr,String],String),
]:
    fn=getattr(LIB,name); fn.argtypes=args; fn.restype=ret
ANS={}

def q(name,variables,assumptions,bad,expected="unsat"):
    script="(set-logic QF_NRA)\n(set-option :timeout 10000)\n"
    script+="".join(f"(declare-const {v} Real)\n" for v in variables.split())
    script+="".join(f"(assert {s})\n" for s in [*assumptions,bad])+"(check-sat)\n"
    filename="reprojection_"+name
    (SMT/(filename+".smt2")).write_text(script)
    cfg=LIB.Z3_mk_config(); ctx=LIB.Z3_mk_context(cfg); LIB.Z3_del_config(cfg)
    try: result=LIB.Z3_eval_smtlib2_string(ctx,script.encode()).decode().strip()
    finally: LIB.Z3_del_context(ctx)
    assert result==expected,(name,result)
    ANS[filename]=result

def rat(x):
    return f"(/ {x.numerator} {x.denominator})"

def run_proofs():
    be=F(5,16); maxu=F(1,2**23)
    delta=2*(be**3+be**2)/(1-be**2)
    bound=delta+(2*maxu+maxu**2)*(1+2*be)*(1+be)**2/(1-be**2)
    beta=rat(be); tol=rat(maxu)
    bvalid=f"(<= 0 b {beta})"
    q("projected_single_direction","v b c11 c12 p r D s",[
        bvalid,"(distinct v 0)","(= c11 (* v v))","(= c12 (- (* b v)))",
        "(= (* p c11) c12)","(= r (+ (* (+ b (* p v)) (+ b (* p v))) (- 1 (* b b))))",
        "(> D 0)","(= (* D D r) 1)","(= s (- (* p D)))"],
        "(or (distinct (* p v) (- b)) (distinct r (- 1 (* b b))) (distinct (* s v) (* b D)))")
    q("unit_energy_diagonal","b d g",[bvalid,"(> d 0)","(= (* d d (- 1 (* b b))) 1)","(= g (* d b))"],
        "(distinct (+ (* d d) (* g g) (- (* 2 b d g))) 1)")
    q("first_neighbor_product","b bp d e g gp",["(= g (* d b))","(= gp (* e bp))"],
        "(distinct (+ (- (* d e b)) (* g e) (- (* g gp bp))) (- (* d e b bp bp)))")
    q("second_neighbor_product","b bp d f g",["(= g (* d b))"],
        "(distinct (- (* g f bp)) (- (* d f b bp)))")
    q("diag_max","b d D",[bvalid,"(> d 0)","(> D 0)","(= (* d d (- 1 (* b b))) 1)",
           f"(= (* D D (- 1 (* {beta} {beta}))) 1)"],"(> d D)")
    q("absolute_band_bounds","b bp d e D",[bvalid,f"(<= 0 bp {beta})","(<= 0 d D)","(<= 0 e D)"],
        f"(or (> (* d e b bp bp) (* D D {beta} {beta} {beta})) (> (* d e b bp) (* D D {beta} {beta})))")
    t1=be**3/(1-be**2); t2=be**2/(1-be**2)
    q("gershgorin_radii","p q r s",[f"(<= 0 p {rat(t1)})",f"(<= 0 q {rat(t1)})",
             f"(<= 0 r {rat(t2)})",f"(<= 0 s {rat(t2)})"],
        "(> (+ p q r s) (/ 25 88))")
    q("verified_relative_premise","v target u",["(> target 0)","(> v 0)","(<= 0 u)","(< u 1)",
        "(>= (* v v) (* (- 1 u) (- 1 u) target target))",
        "(<= (* v v) (* (+ 1 u) (+ 1 u) target target))"],
        "(or (< v (* (- 1 u) target)) (> v (* (+ 1 u) target)))")
    q("roundoff_spectral_margin","u D2 A delta err",[
        f"(<= 0 u {tol})",f"(= D2 {rat((1+be)**2/(1-be**2))})",
        f"(= A {rat(1+2*be)})","(<= delta (/ 25 88))",
        "(<= err (+ delta (* (+ (* 2 u) (* u u)) A D2)))"],
        f"(or (> err {rat(bound)}) (>= err (/ 285 1000)))")
    q("unit_energy_alone_counterexample","b g d",["(= b (/ 1 4))","(= g 0)","(= d 1)"],
        "(and (= (+ (* g g) (* d d) (- (* 2 b g d))) 1) (distinct g (* b d)))","sat")
    assert delta==F(25,88) and (1+delta)/(1-delta)==F(113,63) and bound<F(285,1000)
    return dict(z3=ANS,exact_delta=str(delta),exact_kappa_upper="113/63",u=str(maxu),
         rounded_delta_upper=str(bound),rounded_delta_decimal=float(bound),
         rounded_kappa_upper=str((1+bound)/(1-bound)),rounded_kappa_decimal=float((1+bound)/(1-bound)))

NATIVE=r'''
#include <cmath>
#include <cstdio>
#include "row_projection.hpp"
int main() {
  for (int k=768;k<=1280;k++) {
    double b=k/4096.;
    double L[4]={1.,0.,-b,std::sqrt(1.-b*b)};
    for (int v=-8;v<=7;++v) {
      if (!v) continue;
      double code[1]={double(v)},d=0.,s=0.;
      auto patch=[&](int i,int j){return i==j?1.:-b;};
      auto status=bitfsai::project_row(2,code,L,2,patch,&d,&s);
      if(status!=bitfsai::RowProjectionStatus::Applied) return 2;
      float fd=static_cast<float>(d), fs=static_cast<float>(s);
      float fg=fs*static_cast<float>(v);
      std::printf("%d %d %a %a %a\n",k,v,static_cast<double>(fd),
                  static_cast<double>(fs)*v,static_cast<double>(fg));
    }
  }
}'''

def audit_header(header):
    data=header.read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    assert blob=="8ea02a6b1d5195ac643fea8b466deb2f2109eed5",(header,blob)
    with tempfile.TemporaryDirectory() as folder:
        src=Path(folder)/"rows.cpp"; exe=Path(folder)/"rows"
        src.write_text(NATIVE)
        subprocess.run(["c++","-O2","-std=c++17","-fno-fast-math","-I",str(header.parent),str(src),"-o",str(exe)],check=True)
        rows=subprocess.check_output([str(exe)]).decode().splitlines()
    u=F(1,2**23)
    seen = set()
    for row in rows:
        k,v,xd,xg,xfg=row.split()
        seen.add((int(k), int(v)))
        b=F(int(k),4096)
        d,g,fg=[F.from_float(float.fromhex(t)) for t in (xd,xg,xfg)]
        for t,magnitude in ((d,1),(g,b),(fg,b)):
            assert t>0 and (1-u)**2*magnitude**2<=t*t*(1-b*b)<=(1+u)**2*magnitude**2
    if seen != {(k,v) for k in range(768,1281) for v in range(-8,8) if v} or len(rows) != len(seen):
        raise ValueError("Incomplete native coefficient grid")
    return {
        "repository": "bbopen/bitfsai",
        "git_commit": "79832ee2aad58c37e5cf9ed5aa820c346a2b0d7e",
        "header_git_blob": blob,
        "compiler": subprocess.check_output(["c++","--version"],text=True).splitlines()[0],
        "compile_flags": ["-O2","-std=c++17","-fno-fast-math"],
        "edge_range": "k / 4096 for integer k = 768 through 1280 inclusive",
        "directions": "all nonzero signed codes -8 through 7",
        "edge_values": 513,
        "accepted_rows": len(rows),
        "rational_coefficient_checks": 3*len(rows),
        "relative_error_limit": str(u),
        "sha256_of_rows": hashlib.sha256(("\n".join(rows)+"\n").encode()).hexdigest()
    }

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-header",type=Path)
    opts=parser.parse_args()
    SMT.mkdir(exist_ok=True)
    report=run_proofs()
    (HERE/"reprojection_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
    if opts.upstream_header or shutil.which("c++"):
        header=opts.upstream_header or HERE/"upstream"/"row_projection.hpp"
        native=audit_header(header.resolve())
        (HERE/"native_audit.json").write_text(json.dumps(native,indent=2)+"\n")
        print(native)
    else:
        print("Native replay skipped because c++ was unavailable.")
