"""Continuous per-string sounding states from BP note/onset, TabCNN and hand geometry. An offline Viterbi prototype; touch/force not measured."""
from joint_decode import *
from pathlib import Path
import numba
from scipy.signal import find_peaks
from collections import Counter,defaultdict
P=Path(__file__).parent;D=P/'state_features_full';H=512/22050;N=24;PITCH=np.array([[m+f for f in range(23)]for m in TUN]);FRET=np.arange(23)

@numba.njit(cache=True)
def viterbi(em,on,enter,exit_,switch,move):
 T,N=em.shape;back=np.zeros((T,N),np.int16);prev=np.full(N,-1e9);prev[0]=0.
 for t in range(T):
  nxt=np.empty(N)
  for j in range(N):
   best=-1e12;bk=0
   for k in range(N):
    if k==j:c=0.
    elif j==0:c=exit_
    elif k==0:c=enter*(1.-.82*on[t,j-1])
    else:c=switch*(1.-.75*on[t,j-1])+move*min(abs(j-k),7)
    z=prev[k]-c
    if z>best:best=z;bk=k
   nxt[j]=best+em[t,j];back[t,j]=bk
  prev=nxt
 out=np.empty(T,np.int16);k=np.argmax(prev)
 for t in range(T-1,-1,-1):out[t]=k;k=back[t,k]
 return out

def logit(x):x=np.clip(x,.015,.985);return np.log(x/(1-x))

def geometry_grid(reg,tips):
 if reg is None:return np.zeros((6,23))
 f=np.arange(23);d=np.minimum(np.maximum(np.maximum(reg[0]-f,f-reg[1]),0)/2,3.);out=np.tile(d,(6,1));out[:,0]=0
 if tips is not None:
  x=tips[:,0][None,:];y=tips[:,1][None,:];a=L*(1-2**(-(f-1)/12));b=L*(1-2**(-f/12));lo=a+.15*(b-a);hi=b-.05*(b-a);xx=x # same mapping as geometry: target width evaluated at clamp(x,a,b)
  u=np.clip(xx,a[:,None],b[:,None]);width=35.5+(47.-35.5)*u/X20;dx=np.maximum(np.maximum(lo[:,None]-xx,xx-hi[:,None]),0);scale=(.5-np.arange(6)/5)[:,None,None];dy=y[None,:,:]-scale*width[None,:,:];cost=np.minimum(np.min(np.sqrt((dx[None,:,:]/10)**2+(dy/6)**2),axis=2),3.);out+=.65*cost;out[:,0]=0.
 return out

def features(c,tc,obs):
 raw=dict(np.load(D/(c+'_bp.npz')));bt=raw['times'];T=len(tc);ts=np.arange(T)*H;bp=np.zeros((T,6,23));on=np.zeros_like(bp);G=np.zeros_like(bp)
 for s in range(6):
  for f in range(23):
   m=PITCH[s,f]-21;bp[:,s,f]=np.interp(ts,bt,raw['note'][:,m],left=0,right=0)
   # onset support max within nearest 30ms, to align slightly different model time grids.
   j=np.searchsorted(bt,ts);q=np.clip(j,0,len(bt)-1)
   on[:,s,f]=np.maximum.reduce([raw['onset'][np.clip(q+d,0,len(bt)-1),m]for d in [-2,-1,0,1,2]])
 for i,t in enumerate(ts):
  reg,tips=video_at(obs,t)
  if reg is None:continue
  G[i]=geometry_grid(reg,tips)
 p=np.full((T,6,23),.004);p[:,:,:20]=tc[:,:,1:];odds=np.log(np.maximum(p,.004))-np.log(np.maximum(tc[:,:,0,None],.02));bp_log=logit(bp)-logit(.25)
 # Raw acoustic event peaks, used to split or retime an active run; no reference labels.
 peaks={}
 for midi in range(40,85):
  k=midi-21;j,_=find_peaks(raw['onset'][:,k],height=.35,distance=5);peaks[midi]=[(float(bt[i]),float(raw['onset'][i,k]))for i in j]
 return {'odds':odds,'bp_log':bp_log,'on':on,'geometry':G,'peaks':peaks,'tc':tc,'ts':ts,'duration':float(raw['duration'])/1e6}

def states(F,arm):
 beta,bias,vis,dup,trans,minframes,split_th=arm;T=len(F['ts']);em=np.zeros((T,6,N));em[:,:,1:]=F['odds']+beta*F['bp_log']-bias-vis*F['geometry'];em[:,:,1:]=np.where(PITCH[None,:,:]<=84,em[:,:,1:],-1e6);path=np.zeros((T,6),np.int16)
 # Framewise state ablation: no history, no coupling.
 if trans==0:
  return np.argmax(em,axis=-1)
 for s in range(6):path[:,s]=viterbi(em[:,s,:],F['on'][:,s,:],1.8*trans,.65*trans,2.2*trans,.13)
 # Soft competition between string hypotheses for the same acoustic pitch; unison still possible.
 if dup>0:
  for sweep in range(2):
   for s in (range(6)if sweep%2==0 else range(5,-1,-1)):
    e=em[:,s,:].copy()
    for k in range(6):
     if k==s:continue
     pth=path[:,k];p=TUN[k]+pth-1
     e[:,1:]-=dup*((pth[:,None]>0)&(p[:,None]==PITCH[s][None,:]))
    path[:,s]=viterbi(e,F['on'][:,s,:],1.8*trans,.65*trans,2.2*trans,.13)
 return path

def extract(F,path,arm,retime=True):
 minfr,split_th=arm[-2:];out=[];T=len(path)
 for s in range(6):
  i=0
  while i<T:
   f=int(path[i,s])-1;j=i+1
   while j<T and path[j,s]==path[i,s]:j+=1
   if f>=0 and j-i>=minfr:
    pitch=TUN[s]+f;t=i*H;u=min(j*H,F['duration']);pks=F['peaks'].get(pitch,[]);ca=[(abs(t-v),v,z)for v,z in pks if abs(v-t)<=.075 and z>=.40]
    if retime and ca:t=min(ca)[1]
    cuts=[t]+[v for v,z in pks if z>=split_th and t+.10<=v<=u-.055];kept=[cuts[0]]
    for v in cuts[1:]:
     if v-kept[-1]>=.095:kept.append(v)
    for a,b in zip(kept,kept[1:]+[u]):
     if b-a<.045:continue
     out.append({'midi':pitch,'onset_us':round(a*1e6),'offset_us':round(b*1e6),'position':(s+1,f),'alternatives':[(st,pitch-m)for st,m in enumerate(TUN,1)if 0<=pitch-m<=22]})
   i=j
 return sorted(out,key=lambda e:(e['onset_us'],e['midi'],e['position']))

def dense_labels(c):
 j=json.loads((P.parent/'guitarset/data'/(c[3:]+'.jams')).read_text());out=[]
 for a in j['annotations']:
  if a['namespace']!='note_midi':continue
  s=6-int(a['annotation_metadata']['data_source'])
  for r in a['data']:
   t,d,m=float(r['time']),float(r['duration']),int(round(r['value']));f=m-TUN[s-1]
   if 0<=t<44.8 and 40<=m<=84 and d>=.05 and 0<=f<=22:out.append((t,min(t+d,44.8),m,s,f))
 return sorted(out)

def dense_events(pred,ref,tol,exact):
 A=defaultdict(list);B=defaultdict(list)
 for t,u,p,s,f in ref:A[(p,s,f)if exact else p].append(t)
 for r in pred:
  t=r['onset_us']/1e6
  if 0<=t<44.8:
   k=(r['midi'],*r['position'])if exact else r['midi'];B[k].append(t)
 tp=0
 for k,aa in A.items():
  a=sorted(aa);b=sorted(B[k]);i=j=0
  while i<len(a)and j<len(b):
   d=b[j]-a[i]
   if d < -tol:j+=1
   elif d > tol:i+=1
   else:tp+=1;i+=1;j+=1
 return tp,sum(map(len,B.values())),len(ref)

def aggregate(vals):
 a,b,c=np.sum(vals,axis=0);return {'tp':int(a),'pred':int(b),'ref':int(c),'precision':float(a/max(b,1)),'recall':float(a/max(c,1)),'f1':float(2*a/max(b+c,1))}

def frame_metric(pred,ref,duration):
 # Fully labeled corpus: actual string/fret sounding intervals. Frame-based F1, distinct from event/onset F1.
 T=int(min(duration,44.8)/H);A=np.zeros((T,6,23),bool);B=np.zeros_like(A)
 for t,u,p,s,f in ref:A[max(0,int(np.ceil(t/H))):min(T,int(np.ceil(u/H))),s-1,f]=True
 for e in pred:
  s,f=e['position'];t=e['onset_us']/1e6;u=e['offset_us']/1e6;B[max(0,int(np.ceil(t/H))):min(T,int(np.ceil(u/H))),s-1,f]=True
 return int((A&B).sum()),int(B.sum()),int(A.sum())

def sparse_active(pred,labels):
 correct=0;notes=0
 for i,rr in labels:
  t=i/30;act={tuple(e['position'])for e in pred if e['onset_us']/1e6<=t<e['offset_us']/1e6};notes+=len(rr);correct+=sum(tuple(k)in act for k in rr)
 return correct,notes

def run():
 M=json.loads((P/'joint_manifest_private.json').read_text());G=json.loads((P.parent/'guitarset/state_manifest.json').read_text());B=json.loads((D/'events.json').read_text());V=json.loads((P/'joint_vision_private.json').read_text());F={};meta={};base={};refs={}
 for c,r in M.items():k='gui_'+c;meta[k]={'domain':'gui','split':r['split']};refs[k]=r['labels']
 for c,r in G.items():k='gs_'+c;meta[k]={'domain':'gs','split':r['split']};refs[k]=dense_labels(k)
 for c in refs:
  gui=c.startswith('gui_');clip=c[4:]if gui else c;tc=np.load(P/'joint_tc_private'/(clip+'.npy'))if gui else np.load(D/(c+'_tc.npy'));obs=V[clip]if gui else [];F[c]=features(c,tc,obs);events={k:[e for e in v if e['midi']<=84]for k,v in B[c].items()};base[c]={s:decode(feature_events(events,tc,obs,s),1.5 if gui else 0.,1. if gui else 0.,1.1,True)for s in ['default','short']};print('features',c,len(tc),flush=True)
 def cs(d,s):return [c for c,m in meta.items()if m['domain']==d and m['split']==s]
 def evaluate(pr,split,frames=False):
  dense=cs('gs',split);gui=cs('gui',split);out={'gs_exact':{str(t):aggregate([dense_events(pr[c],refs[c],t,True)for c in dense])for t in [.05,.10]},'gs_pitch':{str(t):aggregate([dense_events(pr[c],refs[c],t,False)for c in dense])for t in [.05,.10]},'gui':dict(sum((Counter(match(pr[c],refs[c]))for c in gui),Counter()))}
  if frames:
   out['gs_frame_state']=aggregate([frame_metric(pr[c],refs[c],F[c]['duration'])for c in dense]);a,b=np.sum([sparse_active(pr[c],refs[c])for c in gui],axis=0);out['gui_active_at_label']={'correct':int(a),'ref':int(b)}
  return out
 def predict(arm,split):return {c:extract(F[c],states(F[c],arm),arm)for c,m in meta.items()if m['split']==split}
 baseline_dev={s:evaluate({c:base[c][s]for c in refs},'dev')for s in ['default','short']};baseline_test={s:evaluate({c:base[c][s]for c in refs},'test',True)for s in ['default','short']}
 # Model grid chosen only on dev. Restrict sparse predictions to <=110% BP-short; optimize both dense F1 and sparse exact-hit rate.
 grid=[];arms=[(b,bias,v,.7,1.,3,.55)for b in [.65,1.2,1.8]for bias in [-.25,.5,1.25]for v in [.7,1.4]];arms +=[(1.2,.5,0.,.7,1.,3,.55),(1.2,.5,.7,0.,1.,3,.55),(1.2,.5,.7,.7,.6,2,.45),(1.2,.5,.7,.7,1.8,4,.65),(1.2,.5,.7,0.,0,3,.55),(0.,0.,0.,0.,0,3,1.1)]
 for arm in arms:
  pr=predict(arm,'dev');m=evaluate(pr,'dev');macro=.5*m['gs_exact']['0.05']['f1']+.5*m['gui']['exact']/m['gui']['ref'];grid.append((macro,arm,m));print('arm',arm,round(macro,4),m['gui']['exact'],m['gui']['pred'],round(m['gs_exact']['0.05']['f1'],4),flush=True)
 admissible=[x for x in grid if x[2]['gui']['pred']<=1.1*baseline_dev['short']['gui']['pred']];best=max(admissible or grid,key=lambda x:x[0]);dense_best=max(grid,key=lambda x:x[2]['gs_exact']['0.05']['f1']);gui_best=max(admissible or grid,key=lambda x:(x[2]['gui']['exact'],-x[2]['gui']['pred']));out={'baseline_dev':baseline_dev,'baseline_test':baseline_test,'grid':grid,'dev_selected':best,'dense_dev_selected':dense_best,'gui_dev_selected':gui_best,'test':{}}
 for name,x in [('joint_selected',best),('dense_selected',dense_best),('gui_selected',gui_best)]:
  pr=predict(x[1],'test');out['test'][name]={'arm':x[1],'metrics':evaluate(pr,'test',True)};print(name,out['test'][name],flush=True)
 (P/'continuous_state_result.json').write_text(json.dumps(out,indent=2));print('BASE',baseline_test,flush=True)
if __name__=='__main__':run()
