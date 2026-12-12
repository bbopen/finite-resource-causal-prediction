"""Interleave three batch-one decode graphs on one server and verify live outputs."""
import itertools
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

ROOT=Path.cwd()
API=os.environ.get('Q4_BENCH_URL','http://127.0.0.1:30000')
PROMPTS={
    'count':'Continue the list of consecutive integers in the same format.\n1, 2, 3, 4, 5, 6, 7, 8,',
    'prose':'Write a scene about two astronomers who disagree about a signal in their telescope data.',
    'code':'Write a Python function that merges two sorted iterators without materializing them. Include a short example.',
}
MODES=('stock','dense','packed')


def run(prompt,mode):
    tmp=ROOT/'mode.tmp'
    tmp.write_text(mode);os.replace(tmp,ROOT/'mode')
    with urlopen(Request(API+'/flush_cache',method='POST'),timeout=20) as f: f.read()
    body=json.dumps(dict(text=PROMPTS[prompt],sampling_params=dict(temperature=0,sampling_seed=234,max_new_tokens=96,ignore_eos=True),stream=True)).encode()
    request=Request(API+'/generate',data=body,headers={'Content-Type':'application/json'})
    events=[];ids=[];done=False
    start=perf_counter()
    with urlopen(request,timeout=180) as stream:
        for line in stream:
            now=perf_counter()-start
            if not line.startswith(b'data: '):continue
            if line[6:].strip()==b'[DONE]':done=True;break
            d=json.loads(line[6:]);new=d['output_ids']
            assert ids==new[:len(ids)]
            ids=new;meta=d['meta_info']
            events.append((len(ids),now))
    assert done and len(ids)==96 and meta['cached_tokens']==0
    first=next((n,t) for n,t in events if n>0)
    last=next((n,t) for n,t in events if n==len(ids))
    return dict(prompt=prompt,mode=mode,ids=ids,events=events,ttft=first[1],
                tps=(last[0]-first[0])/(last[1]-first[1]))


def main():
    rows=[]
    def record(prompt,mode,round_id):
        r=run(prompt,mode);r['round']=round_id;rows.append(r)
        (ROOT/'serving.json').write_text(json.dumps(dict(prompts=PROMPTS,runs=rows)))
        print(prompt,mode,round_id,round(r['tps'],3),flush=True)
    for mode in MODES:record('count',mode,'warmup')
    prompts=list(PROMPTS)
    orders=list(itertools.permutations(MODES))
    for prompt in prompts:record(prompt,'audit','audit')
    for i in range(6):
        for j in range(3):
            prompt=prompts[(i+j)%3]
            for mode in orders[(i+prompts.index(prompt)*2)%6]:
                record(prompt,mode,i)


if __name__=='__main__':main()
