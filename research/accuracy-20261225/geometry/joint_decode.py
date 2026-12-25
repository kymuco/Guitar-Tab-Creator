"""Audio event times and candidate positions from real GuiFiR audio/video. No label access in inference. Sparse frame matching is diagnostic, not full transcription F1."""
import json,math,pathlib,collections,random
import numpy as np
from scipy.optimize import linear_sum_assignment
P=pathlib.Path(__file__).parent;TUN=[64,59,55,50,45,40];L=648.;X20=L*(1-2**(-20/12));HOP=512/22050

def tc_scores(tc,t,cs):
 j0=max(0,int(round(t/HOP))-4);j1=min(len(tc),int(round(t/HOP))+5)
 if j0>=j1:return np.zeros(len(cs))
 # use all class posteriors, not only argmax; strongest nearby support, weighted by distance in time
 w=np.exp(-np.abs(np.arange(j0,j1)*HOP-t)/.10)
 return np.array([np.max(tc[j0:j1,s-1,f+1]*w) if f<20 else 0. for s,f in cs])

def video_at(obs,t,offset=0.):
 near=[(abs(q[0]-t-offset),q)for q in obs if abs(q[0]-t-offset)<=.30]
 if not near:return None,None
 a,q=min(near,key=lambda v:v[0]);
 if a<=.12:return q[1],np.array(q[2])
 return (min(q[1][0] for a,q in near),max(q[1][1] for a,q in near)),None

def geometry(cs,reg,tips):
 out=[]
 for s,f in cs:
  if f==0 or reg is None:out.append((0.,0.));continue
  # bounded range evidence, never exclude a candidate
  d=max(reg[0]-f,f-reg[1],0);range_pen=min(d/2,3)
  tip_pen=0.
  if tips is not None:
   a=L*(1-2**(-(f-1)/12));b=L*(1-2**(-f/12));x,y=tips[:,0],tips[:,1];u=np.clip(x,a,b);width=35.5+(47.-35.5)*u/X20;target=(.5-(s-1)/5)*width
   dx=np.maximum(np.maximum(a+.15*(b-a)-x,x-(b-.05*(b-a))),0);dy=y-target
   tip_pen=min(float(np.min(np.sqrt((dx/10)**2+(dy/6)**2))),3.)
  out.append((range_pen,tip_pen))
 return np.array(out)

def event_sources(bp,tc,source):
 base=list(bp['default']);short=bp['short'];out=[dict(e,source='BP')for e in base]
 if source=='short':return [dict(e,source='BP-short')for e in short]
 if source=='backfill':
  # additional short BP audio events if independent TC supports same pitch, no duplicate near default
  for e in short:
   if any(x['midi']==e['midi'] and abs(x['onset_us']-e['onset_us'])<=100000 for x in out):continue
   cs=[(s,e['midi']-p)for s,p in enumerate(TUN,1)if 0<=e['midi']-p<=20];a=tc_scores(tc,e['onset_us']/1e6,cs)
   if len(a) and max(a)>=.55:out.append(dict(e,source='BP-short+TC'))
 return sorted(out,key=lambda e:(e['onset_us'],e['midi']))

def feature_events(bp,tc,obs,source,offset=0.):
 out=[]
 for e in event_sources(bp,tc,source):
  pitch=e['midi'];cs=[(s,pitch-p)for s,p in enumerate(TUN,1)if 0<=pitch-p<=22]
  if not cs:continue
  t=e['onset_us']/1e6;ac=tc_scores(tc,t,cs);reg,tips=video_at(obs,t,offset);geo=geometry(cs,reg,tips);out.append({'e':e,'cs':cs,'audio':ac,'geo':geo,'region':reg})
 return out

def calc_cost(r,w,tip,gate):
 p=r['audio'];v=-np.log(np.maximum(p,.015));# small deterministic tie pref, lower fret (when TC is uninformative)
 v=v+np.array([.005*f for s,f in r['cs']]);a=np.sort(p)[::-1];strong=len(a)==1 or (a[0]>=gate and (len(a)<2 or a[0]>=2*a[1]));z=0 if strong else 1
 return v+z*(w*r['geo'][:,0]+tip*r['geo'][:,1])

def decode(rows,w,tip,gate,joint):
 pos=[r['cs'][int(np.argmin(calc_cost(r,w,tip,gate)))]for r in rows]
 if joint:
  a=0
  while a<len(rows):
   b=a+1
   while b<len(rows) and rows[b]['e']['onset_us']-rows[a]['e']['onset_us']<=65_000:b+=1
   if 1<b-a<=6:
    cost=np.full((b-a,6),1e6);choice={}
    for j,r in enumerate(rows[a:b]):
     for c,k in zip(calc_cost(r,w,tip,gate),r['cs']):cost[j,k[0]-1]=c;choice[j,k[0]-1]=k
    i,k=linear_sum_assignment(cost)
    if all(cost[j,t]<1e5 for j,t in zip(i,k)):
     for j,t in zip(i,k):pos[a+j]=choice[j,t]
   a=b
 # candidate ledger: every possible string/fret remains, even when visualization disagrees
 return [dict(r['e'],position=p,alternatives=r['cs'])for r,p in zip(rows,pos)]

def match(pred,labels):
 refs=[(i/30,s,f,TUN[s-1]+f)for i,rr in labels for s,f in rr];n=len(pred);m=len(refs)
 X=np.full((m,n+m),10000.);X[:,n:]=100.
 for i,(t,s,f,p) in enumerate(refs):
  for j,e in enumerate(pred):
   d=abs(e['onset_us']/1e6-t)
   if d<=.10 and p==e['midi']:X[i,j]=d
 a,b=linear_sum_assignment(X);pitch=exact=0;single=multi=singlen=multin=0;hits=collections.Counter()
 for i,j in zip(a,b):
  t,s,f,p=refs[i];
  if j<n and X[i,j]<100:
   pitch+=1;ok=tuple(pred[j]['position'])==(s,f);exact+=ok;hits[t]+=ok
  else:ok=False
  # count notes from single vs chord annotated frames
  frame=int(round(t*30));k=next(len(rr) for fr,rr in labels if fr==frame)
  if k==1:singlen+=1;single+=ok
  else:multin+=1;multi+=ok
 return {'ref':m,'pred':n,'pitch':pitch,'exact':exact,'single_ref':singlen,'single_exact':single,'multi_ref':multin,'multi_exact':multi,'exact_frames':sum(hits[i/30]==len(rr)for i,rr in labels),'frames':len(labels),'pool':sum(len(p['alternatives'])for p in pred)}

def run():
 man=json.loads((P/'joint_manifest_private.json').read_text());bp=json.loads((P/'joint_bp_private.json').read_text());vi=json.loads((P/'joint_vision_private.json').read_text());features={}
 for c,r in man.items():
  tc=np.load(P/'joint_tc_private'/(c+'.npy'));features[c]={s:feature_events(bp[c],tc,vi[c],s)for s in ['default','short','backfill']};features[c]['shifted']=feature_events(bp[c],tc,vi[c],'backfill',offset=2.)
 # Candidate grid chosen on disjoint-title dev only. Main test not used to choose model.
 arms=[]
 for source in ['default','backfill','short']:
  for joint in [False,True]:
   for w,tip in [(0.,0.),(.5,0.),(1.,0.),(.5,.35),(1.,.6),(0.,.6),(1.5,1.)]:
    for gate in [.65,1.1] if w or tip else [1.1]:arms.append((source,w,tip,gate,joint))
 def evaluate(split,arm,shift=False):
  source,w,tip,gate,joint=arm;total=collections.Counter();groups=[]
  for c,r in man.items():
   if r['split']!=split:continue
   q=features[c]['shifted' if shift else source];pr=decode(q,w,tip,gate,joint);z=match(pr,r['labels']);total.update(z);groups.append(z)
  return dict(total),groups
 grid=[]
 for arm in arms:
  total,_=evaluate('dev',arm);grid.append((total['exact'],total['pitch'],-total['pred'],arm))
 # select audio-only and AV separately with equal evaluation; retain audio-only if stronger on dev.
 best_a=max(x for x in grid if x[-1][1]==x[-1][2]==0);best_v=max(x for x in grid if x[-1][1] or x[-1][2]);chosen=max(grid)
 fixed=[('BP+TC_audio_default',('default',0.,0.,1.1,True)),('audio_dev_best',best_a[-1]),('AV_dev_best',best_v[-1]),('selected',chosen[-1]),('same_source_no_video',(best_v[-1][0],0.,0.,best_v[-1][3],best_v[-1][4]))]
 out={'dev_best_audio':best_a,'dev_best_av':best_v,'dev_best_overall':chosen,'dev_grid':sorted(grid,reverse=True),'test':{}}
 for name,arm in fixed:
  total,groups=evaluate('test',arm);out['test'][name]={'arm':arm,'total':total,'groups':groups};print(name,arm,total,flush=True)
 # compare shifted video with same backfill source, fixed configuration only
 for name,arm in [('backfill_av_shift_control',('backfill',best_v[-1][1],best_v[-1][2],best_v[-1][3],best_v[-1][4])),('backfill_audio_control',('backfill',0.,0.,1.1,best_v[-1][4]))]:
  out['test'][name]={'arm':arm,'total':evaluate('test',arm,shift=name=='backfill_av_shift_control')[0]}
 print('dev',best_a,best_v,chosen,flush=True);(P/'joint_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
