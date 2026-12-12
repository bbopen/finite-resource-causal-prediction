"""Recognize the synchronized fair-coin ring before dispatching its tensor kernel."""
from fractions import Fraction
import gzip
import json
from symbolic_verify import require


def uncomment(obj):
    if isinstance(obj, list):
        return [uncomment(x) for x in obj]
    if isinstance(obj, dict):
        return {k: uncomment(v) for k, v in obj.items() if k != "comment"}
    return obj


def validate(m):
    m = uncomment(m)
    n = len(m["automata"])
    require(3 <= n <= 21 and n % 2 == 1, "unsupported ring width")
    bits = [f"x{i+1}" for i in range(n)]
    names = [f"process{i+1}" for i in range(n)]
    bounded = {"kind": "bounded", "base": "int", "lower-bound": 0, "upper-bound": 1}
    expected_vars = [{"name": "stable", "transient": True, "type": "bool", "initial-value": False},
                     {"name": "steps", "transient": True, "type": "real", "initial-value": 0}]
    expected_vars += [{"name": x, "type": bounded} for x in bits]
    prop = {"name": "steps", "expression": {"op": "filter", "fun": "max", "states": {"op": "initial"},
            "values": {"op": "Emin", "accumulate": ["exit"], "exp": "steps", "reach": "stable"}}}
    require(set(m) == {"actions","automata","constants","features","functions","jani-version","name",
                       "properties","restrict-initial","system","type","variables"}
            and m["type"] == "dtmc" and m["jani-version"] == 1 and m["variables"] == expected_vars
            and m["actions"] == [{"name":"step"}] and m["properties"] == [prop]
            and m["constants"] == [{"name":"p","value":Fraction(1,2),"type":"real"}]
            and set(m["features"]) == {"derived-operators","functions","state-exit-rewards"}
            and m["restrict-initial"] == {"exp": True}
            and m["system"] == {"elements":[{"automaton": a} for a in names],
                                "syncs":[{"synchronise":["step"]*n, "result":"step"}]}, "ring framing")
    f, = m["functions"]
    params = ["num_tokens__param__"+x for x in bits]
    require(f == {"name":"num_tokens", "type":"int", "body":f["body"],
                  "parameters":[{"name":x,"type":"int"} for x in params]}, "token function")
    def pairs(e):
        if e["op"] == "+" and set(e) == {"op","left","right"}:
            return pairs(e["left"]) + pairs(e["right"])
        eq = e["if"]
        require(e == {"op":"ite","if":eq,"then":1,"else":0} and
                eq == {"op":"=","left":eq["left"],"right":eq["right"]}, "token indicator")
        return [sorted([eq["left"], eq["right"]])]
    require(sorted(pairs(f["body"])) == sorted(sorted([x,params[i-1]]) for i,x in enumerate(params)),
            "incorrect stopping set")
    for i, (x,a) in enumerate(zip(bits,m["automata"])):
        prev = bits[i-1]
        eq = {"op":"=", "left":x, "right":prev}
        loc = {"name":"l"}
        if i == 0:
            loc["transient-values"] = [{"ref":"stable","value":{"op":"=", "right":1,"left":
                {"op":"call","function":"num_tokens","args":bits}}}, {"ref":"steps","value":1}]
        def dest(v):
            return {"location":"l", "assignments":[{"ref":x,"value":v}]}
        def edge(g, ds):
            return {"location":"l","action":"step","guard":{"exp":g},"destinations":ds}
        expected = [edge(eq, [dest(v) | {"probability":{"exp":Fraction(1,2)}} for v in [0,1]]),
                    edge({"op":"¬","exp":eq}, [dest(prev)])]
        require(a == {"name":names[i], "locations":[loc], "initial-locations":["l"],
                      "edges":expected, "variables":[]}, "local ring transition or reward mismatch")
    return n


def ring_width(path):
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return validate(json.loads(data, parse_float=Fraction))
