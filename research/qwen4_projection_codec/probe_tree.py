"""Recover the observed single-token accumulation tree with BF16 cancellation probes.

For (a,b,c), set leaves a,b to opposite large powers of two and c to one.
The result is one exactly when a and b merge before either merges with c.
The probes assume binary FP32 addition of exactly representable products.
"""
import argparse
import json
from pathlib import Path
import random
import torch
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch


def recover(rows, cols):
    rng = random.Random(413)
    w = torch.zeros(rows, cols, device='cuda', dtype=torch.bfloat16)
    x = torch.ones(1, cols, device='cuda', dtype=torch.bfloat16)
    arange = torch.arange(rows, device='cuda')
    total = 0
    def ask(tasks):
        nonlocal total
        total += len(tasks)
        answers = []
        for start in range(0,len(tasks),rows):
            chunk = tasks[start:start+rows]
            row = arange[:len(chunk)]
            a,b,c = torch.tensor(chunk,device='cuda').T
            w.zero_()
            w[row,a] = 2.**60
            w[row,b] = -2.**60
            w[row,c] = 1.
            y=bf16_gemm_dispatch(x,w,None)[0,:len(row)]
            assert ((y==0)|(y==1)).all()
            answers.extend(y.bool().tolist())
        return answers

    groups={0:list(range(cols))}
    tree = {}
    next_id = 1
    while groups:
        active = {}
        for key,g in groups.items():
            if len(g)==1: tree[key]=g[0]
            elif len(g)==2: tree[key]=[-g[0]-1,-g[1]-1]
            else:
                a,b=rng.sample(g,2)
                active[key]=[a,b,[t for t in g if t!=a and t!=b]]
        pending=dict(active)
        while pending:
            tasks=[(a,b,k) for a,b,ks in pending.values() for k in ks]
            ans=iter(ask(tasks));later={}
            for key,(a,b,ks) in pending.items():
                outside=[k for k in ks if next(ans)]
                if outside:
                    b=rng.choice(outside)
                    later[key]=[a,b,[k for k in outside if k!=b]]
                    active[key]=[a,b,[k for k in groups[key] if k not in (a,b)]]
            pending=later
        tasks=[(a,k,b) for a,b,ks in active.values() for k in ks]
        ans=iter(ask(tasks));groups={}
        for key,(a,b,ks) in active.items():
            left,right=[a],[b]
            for k in ks:
                (left if next(ans) else right).append(k)
            tree[key]=[next_id,next_id+1]
            groups[next_id]=left;groups[next_id+1]=right;next_id+=2
    def expand(key):
        if key<0:return -key-1
        v=tree[key]
        if isinstance(v,int):return v
        return [expand(i) for i in v]
    return dict(shape=[rows,cols],probes=total,tree=expand(0))


def verify_tree(obj):
    # Commuting the two children of an FP32 addition preserves finite values.
    def canonical(tree):
        if isinstance(tree,int):
            return tree, tree
        a,b = sorted((canonical(child) for child in tree),key=lambda child:child[0])
        return a[0], [a[1],b[1]]
    cols=obj['shape'][1]
    lanes=list(range(16))
    for i in range(16):
        for j in range(i+16,cols,16):
            lanes[i]=[lanes[i],j]
    for offset in (8,4,2,1):
        for i in range(offset):
            lanes[i]=[lanes[i],lanes[i+offset]]
    assert canonical(lanes[0])==canonical(obj['tree']), obj['shape']
    return dict(shape=obj['shape'],probes=obj['probes'],matches_expected_tree=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=[recover(n,k) for n,k in [(12352,2048),(2048,4096)]]
    for obj in out:print(verify_tree(obj))
    args.output.write_text(json.dumps(out))
