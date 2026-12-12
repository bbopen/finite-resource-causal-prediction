"""Same-server greedy A/B on the recipe's MTP path. Record complete token IDs."""
import argparse
import json
from pathlib import Path
from random import Random
from time import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

API="http://127.0.0.1:19347/v1/chat/completions"
PROMPTS={"count":"Continue this comma-separated list of integers to 5000 without skipping any. Start with 1, 2, 3, 4, 5,",
         "prose":"Write a detailed field diary for seven nights at an astronomical observatory, describing the changing telescope readings for each night."}
MODES={"A":0,"B":0,"D":1,"H":2,"J":3,"F":4}
def request(prompt, label, block, limit, mode_path, drafts, fetch_log):
    # The bridge maps this byte; an atomic rename would leave its old inode mapped.
    if mode_path:
        with mode_path.open("r+b",buffering=0) as f: f.write(str(MODES[label]).encode())
    data=dict(model="q4-ablation",messages=[{"role":"user","content":PROMPTS[prompt]}],temperature=0,top_k=1,seed=234,
              max_tokens=limit,stream=False,return_token_ids=True,draft=drafts,chat_template_kwargs={"enable_thinking":False})
    monitor = fetch_log.is_file()
    before = fetch_log.stat().st_size if monitor else 0
    start=time()
    try:
        with urlopen(Request(API,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"}),timeout=240) as resp:
            reply=json.load(resp)
    except HTTPError as e: raise RuntimeError(e.read().decode()) from e
    tf=reply["tensorfold"]
    ids=tf["token_ids"]; assert ids and len(ids)==reply["usage"]["completion_tokens"] and tf["tokens_per_second"]>0
    return dict(label=label,mode=MODES[label],block=block,prompt=prompt,limit=limit,drafts_requested=drafts,
                start=start,end=time(),checkpoint_fetch_log_bytes=(fetch_log.stat().st_size-before) if monitor else None,
                tensorfold=tf,speculative=reply["speculative"],usage=reply["usage"],finish=reply["choices"][0]["finish_reason"])
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["pristine","gates","measure","long"])
    parser.add_argument("directory",type=Path)
    a=parser.parse_args();p=a.phase;root=a.directory
    labels=list(MODES); rng=Random(5605)
    orders=[[labels[(i+j)%6] for j in (0,1,5,2,4,3)] for i in range(6)]
    schedule=[]
    if p=="pristine":
        for limit in (128, 256):
            for name in PROMPTS:
                for i in range(2):schedule.append((name,"A",i,limit,True))
    elif p=="gates":
        for name in PROMPTS:
            for lab in ("A","H","F","D","J","B"):schedule.append((name,lab,0,128,True))
    elif p=="measure":
        by_prompt={name:rng.sample(orders,6) for name in PROMPTS}
        for i in range(6):
            for name in rng.sample(list(PROMPTS),2):
                for lab in by_prompt[name][i]:schedule.append((name,lab,i,256,True))
    else:
        for i,order in enumerate(["ADJH","HJDA"]):
            for lab in order:schedule.append(("count",lab,i,1024,True))
    with (root/(p+".jsonl")).open("x",buffering=1) as f:
        for name,lab,i,n,drafts in schedule:
            r=request(name,lab,i,n,None if p=="pristine" else root/"mode",drafts,root/"fast.log")
            f.write(json.dumps(r,separators=(",",":"))+"\n")
            print(p,name,lab,i,len(r["tensorfold"]["token_ids"]),round(r["tensorfold"]["tokens_per_second"],2),flush=True)
if __name__=="__main__":main()
