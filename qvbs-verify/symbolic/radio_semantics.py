"""Check the local event reduction against JANI, before enumerating sender phases."""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
from fractions import Fraction as F
from itertools import product
import operator

def ast(e):
    if isinstance(e,(int,bool)):return repr(e)
    if type(e) is float:
        assert e.is_integer();return str(int(e))
    if isinstance(e,str):return e
    if e['op']=='call':return e['function']
    if e['op']=='ite':return f"({ast(e['then'])} if {ast(e['if'])} else {ast(e['else'])})"
    if e['op']=='min':return f"min({ast(e['left'])},{ast(e['right'])})"
    if e['op']=='¬':return f"(not {ast(e['exp'])})"
    op={'=':'==','<':'<','>':'>','≤':'<=','∧':'and','∨':'or','+':'+','-':'-'}[e['op']]
    return f"({ast(e['left'])} {op} {ast(e['right'])})"
def compile_row(row,args):
    def fn(e):return eval('lambda '+','.join(args)+':'+ast(e),{'min':min})
    return (row.get('action'),fn(row.get('guard',{'exp':True})['exp']),
        [(tuple((a['ref'],fn(a['value'])) for a in d.get('assignments',[]))) for d in row['destinations']])
def sync_check(m):
    recv,clock,sender,count=m['automata']
    assert [a['initial-locations'] for a in m['automata']]==[['l']]*4
    assert m['system']=={'elements':[{'automaton':a['name']} for a in m['automata']],
        'syncs':[{'result':'reply','synchronise':['reply','reply',None,'reply']},
                 {'result':'time','synchronise':['time']*4}]}
    prop=next(p['expression'] for p in m['properties'] if p['name']=='time')
    assert prop=={'op':'filter','fun':'max','states':{'op':'initial'},'values':{'op':'Emin','accumulate':['steps'],'exp':'time','reach':{'op':'=','left':'rec','right':'mrec'}}}
    # Initial restriction consists solely of these conjuncts and one disjunction.
    def flatten(e,op):
        return flatten(e['left'],op)+flatten(e['right'],op) if e['op']==op else [e]
    terms=flatten(m['restrict-initial']['exp'],'∧')
    eq={(e['left'],e['right']) for e in terms if e['op']=='='}
    disj,=[e for e in terms if e['op']!='=']
    assert eq=={('y1',0),('rec',0),('receiver',0),('train1',0),('t1',0),('f1',1),('freq1',0)}
    assert all(e['op']=='=' for e in flatten(disj,'∨'))
    assert {(e['left'],e['right']) for e in flatten(disj,'∨')}=={('send',1)}|{('freq',i) for i in range(2,17,2)}
    args=['receiver','y1','success','hear','f1','t1','freq1','train1']
    rows=[compile_row(e,args) for e in recv['edges']]
    for r,y,s,h in product(range(4),range(256),[False,True],[False,True]):
        # frequency/train fields are directly copied or reset; pin their syntax
        # independently with the file digest and test distinguishable values.
        vals=(r,y,s,h,9,1,6,0)
        enabled=[(a,b) for a,g,b in rows if g(*vals)]
        if r in (0,3) and y==0:
            action=None; update=({'receiver':1,'freq1':9,'train1':1} if s else {'receiver':0,'y1':1})
        elif r==1 and h:
            action=None;update={'y1':2,'receiver':2,'freq1':0,'train1':0}
        elif r==2 and y==0:
            action='reply';update=None
        elif (r==0 and y==1) or (r in (2,3) and y>0) or (r==1 and not h):
            action='time';update={'y1':y if r==1 else y-1,'time':2048 if r==0 else 1}
        else:
            assert not enabled;continue
        (a,branches),=enabled
        assert a==action
        outcomes=[{name:f(*vals) for name,f in b} for b in branches]
        assert outcomes==([update] if update is not None else [{'y1':2*j,'receiver':3} for j in range(128)])
    args=['z1','f1','t1','sleep']
    rows=[compile_row(e,args) for e in clock['edges']]
    for z,f,t,sleep in product(range(1,4097),range(1,17),range(2),[False,True]):
        vals=z,f,t,sleep
        for action,advance in [('reply',4096),('time',2048 if sleep else 1)]:
            b,=[b for a,g,b in rows if a==action and g(*vals)]
            dest,=b
            state={'z1':z,'f1':f,'t1':t}|{name:fn(*vals) for name,fn in dest}
            q=(t*16+f-1)*4096+z-1+advance
            assert (state['z1'],state['f1'],state['t1'])==(q%4096+1,q//4096%16+1,q//65536%2)
    rows=[compile_row(e,['rec','mrec']) for e in count['edges']]
    for mrec in [1,2]:
        for rec in range(mrec+1):
            enabled={a:[fn(rec,mrec) for name,fn in b[0]] for a,g,b in rows if g(rec,mrec)}
            assert enabled==({'time':[rec],'reply':[rec+1]} if rec<mrec else {None:[rec]})
    print('checked local events, two counter limits and 524288 clock updates')
