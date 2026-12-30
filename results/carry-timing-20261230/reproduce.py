"""Timing vs delivery. Fixed quarter budget within mesh and configuration.
Paired intervals conditional on the frozen ranks, not a deployed threshold.
"""
from pathlib import Path
import random,hashlib,statistics as st,collections,csv,json
def read(f):
 with open(f) as h:return list(csv.DictReader(h))
def emit(f,x):
 with open(f,'x') as h:
  w=csv.DictWriter(h,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
import tempfile,os,math
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'
for line in (BASE/'SHA256SUMS').read_text().splitlines():
 digest,name=line.split(maxsplit=1)
 assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest,name
scratch=tempfile.TemporaryDirectory()
os.chdir(scratch.name)
arms=['fast_short','fast_long','slow_short','slow_long','fast_pre']
rows=[]
r=read(DATA/'trials.csv')
assert len(r)==6480
for i in range(1296):
 a=r[5*i:5*i+5]
 assert all(int(j['index'])==i for j in a)
 assert [j['arm'] for j in a]==arms
 assert len({tuple(j[k] for k in ('prefix','shape','kg','mu','depth','offset','pose')) for j in a})==1
 assert all((j['success']=='True') == (j['carry']=='True' and j['anchor']=='True') for j in a)
 rows.append(dict(zip(arms,a)))
def label(i,k):return rows[i][arms[0]][k]
def cluster(i):return tuple(label(i,k) for k in ('mu','kg','depth','offset'))
def measure(i,m,k):
 a=rows[i][m];return int(a[k]=='True') if a[k] in ('True','False') else float(a[k])
ids=list(range(len(rows)))
assert len(rows)==1296 and len({cluster(i) for i in ids})==108
pop={'all':ids};cells=collections.defaultdict(list)
for i in ids:
 shape=label(i,'shape');pose=label(i,'pose')
 cells[shape,pose].append(i)
 for k in (shape,'pose'+pose,shape+label(i,'depth')):pop.setdefault(k,[]).append(i)
assert len(cells)==12 and all(len(v)==108 for v in cells.values())
rng=random.Random(30301)
sample=[rng.choices(range(108),k=108) for j in range(3000)]
def interval(jj,p):
 a=collections.defaultdict(float)
 for j,v in zip(jj,p):a[cluster(j)]+=v
 assert len(a)==108
 b=list(a.values())
 vals=sorted(sum(b[k] for k in sel)/len(p) for sel in sample)
 return vals[75],vals[-76]
def contrast(jj,ds,calc=True):
 lo,hi=interval(jj,ds) if calc else ('','')
 return dict(mean=st.mean(ds),lo=lo,hi=hi,plus=sum(d>0 for d in ds),minus=sum(d<0 for d in ds))
out=[];eff=[]
outcomes=['entry','transit','carry','arrival','anchor','seated','success','qualified']
for label0,jj in pop.items():
 for a in arms:
  rec=dict(group=label0,action=a,n=len(jj),**{m:sum(measure(i,a,m) for i in jj) for m in outcomes})
  for k in ['err_mm','peak_mg','peak_while_moving','start_ms']:rec[k]=st.mean(measure(i,a,k) for i in jj)
  out.append(rec)
  if label0=='all': print(label0,a,*[rec[k] for k in ('entry','carry','anchor','success','qualified')],round(rec['err_mm'],2))
 for a,b in [('fast_pre','fast_long'),('slow_short','fast_long'),('fast_short','fast_long'),('slow_short','slow_long'),('fast_short','slow_short'),('fast_long','slow_long'),('fast_pre','slow_short'),('fast_pre','fast_short')]:
  for m in ['entry','carry','success','qualified','err_mm']:
   ds=[measure(i,a,m)-measure(i,b,m) for i in jj];t=contrast(jj,ds,label0=='all')
   eff.append(dict(group=label0,a=a,b=b,metric=m,**t))
   if label0=='all' and m=='success':print(a,b,m,*[round(x,4) for x in t.values()])
emit('timing.csv',out);emit('timing_effects.csv',eff)
models=['Aperture','K','W','KW']
scores=collections.defaultdict(dict)
for a in read(DATA/'rank.csv'):
 k=(a['regime'],a['mode']);i=int(a['index'])
 assert a['prefix']==label(i,'prefix') and i not in scores[k]
 scores[k][i]=a
def rank(s,col='score'):
 sel=set()
 for jj in cells.values():
  ordered=sorted(jj,key=lambda i:(-float(s[i][col]),hashlib.sha256((label(i,'prefix')+'-timing').encode()).hexdigest()))
  sel.update(ordered[:27])
 assert len(sel)==324
 return sel
budget=[];contrasts=[];individual=[]
for regime in ('strict','known'):
 sel={a:rank(scores[regime,a]) for a in models}
 for i in ids:individual.append(dict(regime=regime,index=i,prefix=label(i,'prefix'),**{a:int(i in sel[a]) for a in sel}))
 for label0,jj in pop.items():
  if label0 not in ('all','milk','can','cereal'):continue
  for m in ['entry','carry','success','qualified','err_mm']:
   def run(a):return [measure(i,a,m) for i in jj]
   short=run('fast_short');long=run('fast_long')
   y={'never':long,'always':short,'random':[a*.25+b*.75 for a,b in zip(short,long)]}
   for a in sel:y[a]=[x if i in sel[a] else v for i,x,v in zip(jj,short,long)]
   for a,vals in y.items():
    budget.append(dict(regime=regime,group=label0,metric=m,method=a,n=len(jj),outcome=st.mean(vals) if m=='err_mm' else sum(vals),better_vs_never=sum(x>v for x,v in zip(vals,long)),worse_vs_never=sum(x<v for x,v in zip(vals,long))))
   for a,b in [(k,'random') for k in models]+[('KW','K'),('W','K'),('KW','Aperture')]:
    ds=[x-v for x,v in zip(y[a],y[b])];t=contrast(jj,ds,label0=='all')
    contrasts.append(dict(regime=regime,group=label0,metric=m,a=a,b=b,n=len(jj),**t))
   if label0=='all' and m in ('entry','carry','success'):print(regime,m,' '.join(k+' '+str(sum(v)) for k,v in y.items()))
emit('quarter.csv',budget);emit('quarter_effects.csv',contrasts);emit('selection.csv',individual)

def same(x,y):
 if x==y:return True
 try:return math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10)
 except ValueError:return False
for filename in ['timing.csv','timing_effects.csv','selection.csv','quarter.csv','quarter_effects.csv']:
 actual=read(filename);reference=read(DATA/filename)
 assert len(actual)==len(reference),filename
 for i,(output,ref) in enumerate(zip(actual,reference)):
  assert output.keys()==ref.keys() and all(same(output[k],ref[k]) for k in ref),(filename,i)
 print('verified',filename,len(reference))
os.chdir(BASE)
scratch.cleanup()
print('PASS | 6,480 trials | 1,296 matched groups | 108 clusters')
