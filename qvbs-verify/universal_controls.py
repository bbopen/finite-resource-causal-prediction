"""End-to-end semantic regressions and deliberately false certificates."""
import json
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from jani_compile import compile_jani_to_qir
from symbolic_verify import require
from stopped_verify import check_actions
from stationary_verify import check as check_stationary
from herman_verify import validate

ROOT = Path(__file__).resolve().parent


def guarded_edge(src, dst, cost=None, rate=None):
    updates = [{"ref": "x", "value":dst}]
    if cost is not None:
        updates.append({"ref":"r", "value":cost})
    edge = {"location":"l", "guard":{"exp":{"op":"=","left":"x","right":src}},
            "destinations":[{"location":"l", "assignments":updates}]}
    if rate is not None:
        edge["rate"] = {"exp":rate}
    return edge


def model(cat, edges, objective, state_reward=0, cap=2):
    loc = {"name":"l"}
    if state_reward:
        loc["transient-values"] = [{"ref":"r","value":state_reward}]
    return {"jani-version":1,"name":"control","type":cat, "features":["derived-operators"],
            "variables":[{"name":"x","type":{"kind":"bounded","base":"int","lower-bound":0,"upper-bound":cap},
                          "initial-value":0},{"name":"r","type":"int","transient":True,"initial-value":0}],
            "automata":[{"name":"a","locations":[loc],"initial-locations":["l"],"edges":edges}],
            "system":{"elements":[{"automaton":"a"}], "syncs":[]},
            "properties":[{"name":"v","expression":{"op":"filter","fun":"values","states":{"op":"initial"},
                                                    "values":objective}}]}


def run_controls():
    records = []
    def record(name, rejected, detail):
        records.append(dict(case=name,rejected=bool(rejected),detail=detail))

    def expect_error(name, func, message):
        try:
            func()
        except ValueError as exc:
            record(name, message in str(exc), str(exc))
        else:
            record(name, False, "accepted")

    with TemporaryDirectory() as tmp:
        source, qir = Path(tmp)/"test.jani", Path(tmp)/"test.qir"
        def run(m, prefix=None):
            source.write_text(json.dumps(m))
            compile_jani_to_qir(str(source),str(qir),"v",{}, 2 if prefix is not None else None)
            cmd=[str(ROOT/"qvbs_engine"),str(qir)]
            if prefix is not None:
                cmd+=["--prefix-cap",str(prefix)]
            result=json.loads(subprocess.check_output(cmd,stderr=subprocess.PIPE))
            require(result["certified"], "failed positive control")
            return result

        reward = run(model("ctmc",[guarded_edge(0,0,3,5)],{"op":"Smin","exp":"r"},state_reward=2))
        record("bias/self_loop_impulse_omitted", reward["L"]==reward["U"]==17, reward)
        # Both recurrent actions are available at the same state.
        for direction,correct in (("Smin",2),("Smax",7)):
            r=run(model("mdp",[guarded_edge(0,0,2),guarded_edge(0,0,7)],{"op":direction,"exp":"r"}))
            record("bias/"+direction+"_wrong_extremum", r["L"]==r["U"]==correct,r)
        goal={"op":"=","left":"x","right":1}
        until={"op":"U","left":{"op":"¬","exp":goal},"right":goal,
               "time-bounds":{"lower":1,"lower-exclusive":False}}
        r=run(model("ctmc",[guarded_edge(0,1,rate=1)],{"op":"Pmin","exp":until}))
        with localcontext() as ctx:
            ctx.prec=60
            truth=Decimal(-1).exp()
            record("killed_prefix/unsafe_prefix_accepted",Decimal(r["L"])<=truth<=Decimal(r["U"])<1,r)
        until={"op":"U","left":True,"right":{"op":"=","left":"x","right":2},
               "time-bounds":{"upper":4}}
        r=run(model("ctmc",[guarded_edge(0,1,rate=1),guarded_edge(1,2,rate=1)],
                    {"op":"Pmin","exp":until}),prefix=0)
        with localcontext() as ctx:
            ctx.prec=60
            true=1-5*Decimal(-4).exp()
            esc=1-Decimal(-1).exp()
            killed=Decimal(-1).exp()*(1-4*Decimal(-3).exp())
            record("first_exit/discard_first_slab_escape",
                   Decimal(r["L_esc"])<=esc<=Decimal(r["U_esc"])
                   and abs(Decimal(r["L"])-killed)<Decimal("1e-12")
                   and Decimal(r["L"])<true<=Decimal(r["U"]),r)
        budget={"op":"U","left":True,"right":goal,"reward-bounds":[{"exp":"r","accumulate":["steps"],
                                                                    "bounds":{"upper":0}}]}
        loop=model("mdp",[guarded_edge(0,0,0),guarded_edge(0,1,0)],{"op":"Pmin","exp":budget})
        r=run(loop)
        record("budget/force_exit_from_zero_cost_cycle",r["L"]==r["U"]==0,r)
        loop["automata"][0]["edges"][1]["destinations"][0]["assignments"][1]["value"]=-1
        expect_error("budget/negative_cost",lambda:run(loop),"unsupported destination cost")
        source3=ROOT/"cache/dtmc/herman/herman.3.jani"
        compile_jani_to_qir(str(source3),str(qir),"steps",{})
        cross=subprocess.check_output([str(ROOT/"qvbs_engine"),"--ring-check",str(qir)],text=True).strip()
        ring=json.loads(source3.read_bytes())
        ring["automata"][0]["edges"][0]["destinations"][0]["probability"]["exp"]=0.6
        expect_error("factor/biased_coin",lambda:validate(ring),"transition")
        records[-1]["explicit_crosscheck"]=cross
    corrupt=subprocess.run([str(ROOT/"qvbs_engine"),"--ring-potential-control"],capture_output=True,text=True)
    record("factor/corrupt_exact_potential",corrupt.returncode==0,corrupt.stdout.strip())
    class Leaky:
        rows=[((),[(1,())]), ((),[(1,((0,1),))])]
    m=Leaky()
    expect_error("stopped/omitted_maximizing_action",
                 lambda:check_actions(m,b'\x00',1,0,lambda t,b:t[0]),"omitted")
    expect_error("stopped/leaky_end_component",
                 lambda:check_actions(m,b'\x00',3,0,lambda t,b:t[0]),"escaping")
    from fractions import Fraction
    p53=json.loads((ROOT/"cache/ctmc/p53/p53.jani").read_bytes(),parse_float=Fraction)
    p53["automata"][0]["edges"].pop()
    expect_error("global_stationary/missing_degradation",lambda:check_stationary(p53),"reaction")
    return records


if __name__ == "__main__":
    results=run_controls()
    print(json.dumps(results,indent=2))
    raise SystemExit(int(not all(r["rejected"] for r in results)))
