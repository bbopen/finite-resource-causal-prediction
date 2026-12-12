"""A global drift and stationary flux witness for the unbounded p53 chain."""
from fractions import Fraction as F
import json
from math import nextafter, inf
from time import perf_counter
from herman_verify import uncomment
from symbolic_verify import require, certificate_result


def op(symbol, l, r):
    return {"op":symbol, "left":l, "right":r}


def check(m):
    m = uncomment(m)
    a, = m["automata"]
    x,y,z = "p53","pMdm2","Mdm2"
    birth, basal, cat, precursor, conversion, loss, half = map(F, ["90",".002","1.7","1.1",".93",".96",".01"])
    rates = [birth, op("+",op("*",basal,x),op("*",cat,op("/",op("*",x,z),op("+",x,half)))),
             op("*",precursor,x), op("*",conversion,y), op("*",loss,z)]
    updates = [[(x,1)],[(x,-1)],[(y,1)],[(y,-1),(z,1)],[(z,-1)]]
    expected = []
    for rate,changes,guard in zip(rates, updates, [None,x,x,y,z]):
        dest = {"location":"l","probability":{"exp":op("/",rate,rate)},
                "assignments":[{"ref":s,"value":op("+" if step==1 else "-",s,1)} for s,step in changes]}
        row = {"location":"l","destinations":[dest],"rate":{"exp":rate}}
        if guard:
            row["guard"] = {"exp":op(">",guard,0)}
        expected.append(row)
    p, = [p for p in m["properties"] if p["name"]=="Steady1"]
    require(p["expression"] == {"op":"filter","fun":"values","states":{"op":"initial"},
                 "values":{"op":"Smin","exp":op("=",x,0)}} and
            set(m) == {"actions","automata","constants","features","jani-version","name",
                       "properties","restrict-initial","system","type","variables"} and
            m["type"]=="ctmc" and m["jani-version"]==1 and m["features"]==["derived-operators"]
            and m["actions"]==[] and m["restrict-initial"]=={"exp":True}
            and m["system"]=={"elements":[{"automaton":a["name"]}]}
            and m["variables"]==[{"name":v,"initial-value":i,"type":"int"} for v,i in zip((x,y,z),(70,30,60))]
            and a=={"edges":expected,"name":a["name"],"variables":[],"locations":[{"name":"l"}],
                    "initial-locations":["l"]}, "global reaction or stationary objective mismatch")
    # V = x + y/1000 + z/2000. All three negative coefficients must be strict.
    drift = [basal-precursor/1000, conversion/2000, loss/2000]
    require(min(drift)>0, "failed coercive drift")
    ez = precursor*birth/(loss*basal)
    # For p=pi{x=0}, stationarity applied to 1{x=0}/(1+z), followed
    # by Cauchy-Schwarz, gives (birth-loss)*p^2 <= cat*(1-p)*(p+ez).
    # cat dominates basal and cat/(1+half).
    require(basal<=cat and birth>loss, "flux bound failed")
    lo,hi=F(0),F(1)
    for _ in range(64):
        t=(lo+hi)/2
        if (birth-loss)*t*t > cat*(1-t)*(t+ez):
            hi=t
        else:
            lo=t
    return hi, dict(drift_slopes=list(map(str,drift)), mean_z_upper=str(ez),
                    level_zero_lower=f"exp(-{birth/basal})", stationary_upper=str(hi), lyapunov_weights=["1","1/1000","1/2000"])


def certify(path):
    start=perf_counter()
    hi, witness=check(json.loads(path.read_bytes(),parse_float=F))
    upper=float(hi)
    if F(upper)<hi:
        upper=nextafter(upper,inf)
    return certificate_result("global_p53_drift_and_flux",start,witness,L=0,U=upper,gap=upper)
