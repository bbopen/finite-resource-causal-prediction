"""Compile guards, updates, stochastic weights, and delete-relaxed closure from JANI."""
import sys,os,subprocess,gzip,json
from pathlib import Path
from fractions import Fraction as F
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent))
from policy_verify import Model, require
m=Model(D.parent/'cache/mdp/exploding-blocksworld/exploding-blocksworld.10.jani')
width=[(n-1).bit_length() for n in m.sizes]
shift=[sum(width[:i]) for i in range(len(width))]
def encode(pairs):
    sets=[0,0]; masks=[0,0]
    for i,v in pairs:
        off=shift[i]
        # Split strictly on a field boundary.
        hi=off>=shift[30]
        off-=shift[30]*hi
        masks[hi]|=((1<<width[i])-1)<<off
        sets[hi]|=v<<off
    return masks,sets
def state(pairs):
    return '{'+','.join(str(x)+'ULL' for x in encode(pairs)[1])+'}'
def guard(pairs):
    ms,vs=encode(pairs)
    return ' && '.join(f'(s.{k}&{mask}ULL)=={val}ULL' for k,mask,val in zip('ab',ms,vs) if mask) or 'true'
def update(u):
    ms,vs=encode(u)
    return 'State{'+','.join(f'(s.{k}&~{mask}ULL)|{v}ULL' for k,mask,v in zip('ab',ms,vs))+'}'
code='State init='+state(enumerate(m.init))+';\nbool goal(State s){return '+guard(m.goal)+';}\n'
code+='template<class F> void actions(State s,F fn){\n'
for a,(g,row) in enumerate(m.rows):
    p=int(10*row[0][0])
    require(sum(q for q,u in row)==1 and F(p,10)==row[0][0] and len(row)<=2,"stochasticity")
    code+=f'if({guard(g)}) fn({a},{p},{update(row[0][1])},{update(row[-1][1])});\n'
code+='}\n'
# Optimistic relaxed reachability. All atoms initially true can be retained,
# all dest additions unioned, no deletes. Unreachable goal facts imply zero.
offset=[sum(m.sizes[:i]) for i in range(len(width))]
def mask(pairs):
    b=sum(1<<(offset[i]+v) for i,v in set(pairs))
    return [int((b>>(64*i))%(1<<64)) for i in range((sum(m.sizes)+63)//64)]
groups=len(mask([]))
code+='bool possible(State s){\n'+'uint64_t '+','.join(f'f{i}=0' for i in range(groups))+';\n'
# Starting relaxed facts. Use table lookup to span word boundaries.
for i,w in enumerate(width):
    k='a' if i<30 else 'b'; off=shift[i]-(shift[30] if i>=30 else 0)
    for j in range(groups):
        table=[mask([(i,v)])[j] for v in range(m.sizes[i])]
        if any(table):
            code+=' {static constexpr uint64_t tab[]={'+','.join(str(n)+'ULL' for n in table)+f'}}; f{j}|=tab[(s.{k}>>{off})&{(1<<w)-1}];}}\n'
def test(pairs):
    return ' && '.join(f'(f{i}&{v}ULL)=={v}ULL' for i,v in enumerate(mask(pairs)) if v)
code+='for(;;){' + ''.join(f'auto old{i}=f{i};' for i in range(groups))+'\n'
for g,row in m.rows:
    code+=f'if({test(g)}){{'+''.join(f'f{i}|={v}ULL;' for i,v in enumerate(mask([u for p,us in row for u in us])) if v)+'}\n'
code+=f'if({test(m.goal)}) return true; if('+ ' && '.join(f'f{i}==old{i}' for i in range(groups))+')return false;} }\n'
def field(i):
    k='a' if i<30 else 'b'
    off=shift[i]-(shift[30] if i>=30 else 0)
    return f'int((s.{k}>>{off})&{(1<<width[i])-1})'
require(shift[30]<=64 and sum(width[30:])<=64,"packed field overflow")
code+='bool valid(State s){return true'
for word,bits in [('a',shift[30]),('b',sum(width[30:]))]:
    if bits<64:code+=f' && s.{word}<(1ULL<<{bits})'
code+=''.join(' && '+field(i)+'<'+str(n) for i,n in enumerate(m.sizes))+';}\n'
