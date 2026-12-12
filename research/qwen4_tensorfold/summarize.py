"""Analyze paired rates and token equality using the block as the unit of replication."""
import gzip
import json
from math import expm1,log,sqrt
from pathlib import Path
from statistics import geometric_mean,mean,median,stdev
import sys

def read(root,file):
    with gzip.open(root/(file+".jsonl.gz"),"rt") as f:return [json.loads(s) for s in f]

def arm_stats(rows):
    return {
        "requests": len(rows),
        "decode_tps": median(r["tensorfold"]["tokens_per_second"] for r in rows),
        "ttft_ms": 1000 * median(r["tensorfold"]["time_to_first_token"] for r in rows),
        "accepted": sum(r["speculative"]["accepted"] for r in rows),
        "drafted": sum(r["speculative"]["drafted"] for r in rows),
        "rounds": sum(r["speculative"]["rounds"] for r in rows),
    }

def head_packing_interaction(groups):
    """Ratio of the head throughput effect with packed and stock projections."""
    log_ratios = []
    for group in groups.values():
        rates = {k: r["tensorfold"]["tokens_per_second"] for k, r in group.items()}
        stock = geometric_mean([rates["A"], rates["B"]])
        log_ratios.append(log((rates["J"] / rates["D"]) / (rates["H"] / stock)))
    center = mean(log_ratios)
    half_width = 2.200985 * stdev(log_ratios) / sqrt(len(log_ratios))
    return {
        "change_pct": 100 * expm1(center),
        "interval_pct": [100 * expm1(center - half_width), 100 * expm1(center + half_width)],
    }


def extra_checks(root, measured):
    gates = read(root, "gates")
    pristine = read(root, "pristine")
    long = read(root, "long")
    control_ids = {(r["prompt"], r["limit"], r["block"]): r["tensorfold"]["token_ids"]
                   for r in gates + measured if r["label"] == "A"}
    assert len(gates) == 12 and len(pristine) == 8 and len(long) == 8
    long_by_block = {(r["label"], r["block"]): r["tensorfold"] for r in long}
    long_gain = {arm: [100 * (long_by_block[arm, block]["tokens_per_second"]
                              / long_by_block["A", block]["tokens_per_second"] - 1)
                       for block in range(2)] for arm in "DHJ"}
    return {
        "pristine_vs_control": [dict(prompt=r["prompt"], block=r["block"], limit=r["limit"],
                                      same_ids=r["tensorfold"]["token_ids"] == control_ids[
                                          r["prompt"], r["limit"], 0 if r["limit"] == 128 else r["block"]])
                                for r in pristine],
        "pristine_256": arm_stats([r for r in pristine if r["limit"] == 256]),
        "long_by_arm": {arm: arm_stats([r for r in long if r["label"] == arm]) for arm in "ADHJ"},
        "long_gain_pct_by_block": long_gain,
        "long_packed_vs_combined_ids": all(long_by_block["D", i]["token_ids"] == long_by_block["J", i]["token_ids"]
                                            for i in range(2)),
        "long_runs": [{"label":r["label"], "block":r["block"], "tokens":r["usage"]["completion_tokens"],
                       "tps":r["tensorfold"]["tokens_per_second"],
                       "fetch_bytes": r["checkpoint_fetch_log_bytes"]} for r in long],
        "long_vs_control_ids": {
            arm: sum(r["tensorfold"]["token_ids"] == stock["tensorfold"]["token_ids"]
                     for r in long for stock in long
                     if r["label"] == arm and stock["label"] == "A" and r["block"] == stock["block"])
            for arm in "DHJ"},
    }

def analyze(root):
    rows=read(root,"measure")
    groups={}
    arms={}
    for r in rows:
        group=groups.setdefault((r["prompt"],r["block"]),{})
        assert r["label"] not in group
        group[r["label"]]=r
        tf=r["tensorfold"]; assert tf["drafts"] and tf["seconds"]>0
        assert len(tf["token_ids"])==r["usage"]["completion_tokens"]
        arms.setdefault(r["label"],[]).append(tf["tokens_per_second"])
    assert len(groups)==12 and all(set(g)==set("ABDHJF") for g in groups.values())
    result={}
    for method,base in [("D","stock"),("H","stock"),("J","stock"),("F","stock"),("D","F"),("J","D"),("J","H"),("B","A")]:
        ratios=[];same=0;between={}
        for (prompt,_),g in groups.items():
            t={k:v["tensorfold"]["tokens_per_second"] for k,v in g.items()}
            t["stock"]=geometric_mean([t["A"],t["B"]])
            ratio=t[method]/t[base];ratios.append(ratio)
            between.setdefault(prompt,[]).append(ratio)
            same+=g[method]["tensorfold"]["token_ids"]==g["A" if base=="stock" else base]["tensorfold"]["token_ids"]
        vals=list(map(log,ratios));mid=mean(vals);half=2.200985*stdev(vals)/sqrt(len(vals))
        result[method+"/"+base]=dict(gain_pct=100*expm1(mid),interval_pct=[100*expm1(mid-half),100*expm1(mid+half)],
           faster=sum(v>1 for v in ratios),blocks=len(ratios),identical_ids=same,
           by_prompt_pct={p:100*(geometric_mean(v)-1) for p,v in between.items()})
    ranges={}
    for prompt in ("count","prose"):
        grp=[g for (name,_),g in groups.items() if name==prompt]
        ranges[prompt]={lab:sorted({len(g[lab]["tensorfold"]["token_ids"]) for g in grp}) for lab in "ABDHJF"}
    io=[r.get("checkpoint_fetch_log_bytes") for r in rows]
    definitions = {"stock":"AB","D":"D","H":"H","J":"J","F":"F"}
    by_arm = {arm: arm_stats([r for r in rows if r["label"] in labels])
              for arm, labels in definitions.items()}
    by_prompt = {p: {arm: arm_stats([r for r in rows if r["label"] in labels and r["prompt"] == p])
                     for arm, labels in definitions.items()} for p in ranges}
    return {"per_prompt_output_lengths":ranges,
            "requests_with_checkpoint_fetch":sum(v>0 for v in io if v is not None),
            "io_observed_requests":sum(v is not None for v in io),
            "requests":len(rows),"tokens":sum(r["usage"]["completion_tokens"] for r in rows),
            "median_tps":{k:median(v) for k,v in arms.items()},"comparisons":result,
            "by_arm":by_arm, "by_prompt":by_prompt,
            "head_packing_interaction": head_packing_interaction(groups), **extra_checks(root, rows)}
if __name__=="__main__":print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
