"""CPU multi-task residual temporal learner, honest weak positive-only masks. Research datasets only."""
from continuous_state_scaled import *
from pathlib import Path
from collections import defaultdict
P=Path(__file__).parent;D=P/'state_features_full';TUN=np.array([64,59,55,50,45,40]);H=512/22050;NF=23;NS=24

def load_labels(c):
 path=(P.parent/'guitarset/data'/(c[3:]+'.jams'))if c.startswith('gs_')else(P.parent/'chords/attack_data'/(c[3:]+'.jams'));j=json.loads(path.read_text());valid=[];excluded=[]
 for a in j['annotations']:
  if a['namespace']!='note_midi':continue
  s=6-int(a['annotation_metadata']['data_source'])
  for r in a['data']:
   t,d,p=float(r['time']),float(r['duration']),int(round(r['value']));f=p-int(TUN[s-1]);u=min(t+d,44.8)
   if 0<=t<44.8:
    if d>=.05 and 40<=p<=84 and 0<=f<=22:valid.append((t,u,p,s,f))
    else:excluded.append((t,u,s))
 return sorted(valid),excluded

def make_targets(ref,excluded,T):
 y=np.zeros((T,6),np.int16);o=np.zeros((T,6,NF),np.float32);valid=np.ones((T,6),bool);weak=np.full((T,6),-1,np.int16)
 for t,u,p,s,f in ref:
  l=max(0,int(np.ceil(t/H)));r=min(T,int(np.ceil(u/H)));k=s-1;z=y[l:r,k];conf=(z!=0)&(z!=f+1);valid[l:r,k]&=~conf;y[l:r,k]=f+1;i=int(round(t/H))
  if 0<=i<T:o[i,k,f]=1
  for h in [-1,1]:
   if 0<=i+h<T:o[i+h,k,f]=max(o[i+h,k,f],.25)
  # Artificially sparse positive supervision: a single, deterministic observed sounding-frame position per note.
  m=min(T-1,max(0,int(round((t+.35*(u-t))/H))));weak[m,k]=f+1 if weak[m,k]in[-1,f+1]else-1
 for t,u,s in excluded:
  l=max(0,int(np.floor(t/H)));r=min(T,int(np.ceil(u/H))+1);valid[l:r,s-1]=False
 y[~valid]=-1;weak[~valid]=-1;return y,o,valid,weak

def context(x):
 # Actual continuous neighboring frames, no references in features; ~±90ms plus the underlying frontend receptive field.
 n=len(x);idx=np.arange(n);left=np.mean([x[np.clip(idx+d,0,n-1)]for d in [-4,-3,-2,-1]],axis=0);right=np.mean([x[np.clip(idx+d,0,n-1)]for d in [1,2,3,4]],axis=0)
 return np.concatenate([x,left,right],axis=1).astype(np.float32)

def prep(c,tc):
 raw=dict(np.load(D/(c+'_bp.npz')));T=len(tc);ts=np.arange(T)*H;bt=raw['times'];n=np.stack([np.interp(ts,bt,raw['note'][:,m-21],left=0,right=0)for m in range(40,85)],1);q=np.stack([np.interp(ts,bt,raw['onset'][:,m-21],left=0,right=0)for m in range(40,85)],1);x=np.concatenate([np.log(np.maximum(tc,.004)).reshape(T,-1),logit(n),logit(q)],axis=1);X=context(x)
 # real raw prior, residual model learns deviations rather than replacing established model with random logits
 pc=np.full((T,6,NF),.004);pc[:,:,:20]=tc[:,:,1:];bp=np.zeros_like(pc);on=np.zeros_like(pc)
 for s,m in enumerate(TUN):
  for f in range(NF):
   if m+f<=84:bp[:,s,f]=n[:,m+f-40];on[:,s,f]=q[:,m+f-40]
 prior=np.zeros((T,6,NS));prior[:,:,1:]=np.log(np.maximum(pc,.004))-np.log(np.maximum(tc[:,:,0,None],.02))+.6*(logit(bp)-logit(.25));prior[:,:,1:]=np.where((TUN[:,None]+np.arange(NF))[None]<=84,prior[:,:,1:],-12.)
 po=.85*logit(on)+.30*logit(pc);return X,prior.astype(np.float32),po.astype(np.float32)

def softmax(z):e=np.exp(z-z.max(-1,keepdims=True));return e/np.maximum(e.sum(-1,keepdims=True),1e-9)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-25,25)))
class MultiTask:
 def __init__(self,d,seed=73,hidden=96):
  rng=np.random.default_rng(seed);self.w={'W':(rng.standard_normal((d,hidden))*np.sqrt(2/d)).astype(np.float32),'b':np.zeros(hidden,np.float32),'S':(rng.standard_normal((hidden,6*NS))*.001).astype(np.float32),'bs':np.zeros(6*NS,np.float32),'A':(rng.standard_normal((hidden,6*NF))*.001).astype(np.float32),'ba':np.zeros(6*NF,np.float32)};self.m={k:np.zeros_like(v)for k,v in self.w.items()};self.v={k:np.zeros_like(v)for k,v in self.w.items()};self.step=0
 def predict(self,X,ps,pa,scale=1.):
  h=np.maximum(X@self.w['W']+self.w['b'],0);s=softmax(ps+scale*(h@self.w['S']+self.w['bs']).reshape(-1,6,NS));a=sigmoid(pa+scale*(h@self.w['A']+self.w['ba']).reshape(-1,6,NF));return s,a
 def train(self,X,ps,pa,y,o,vm,rate=.001,lam=1.,weight=1.):
  w=self.w;h0=X@w['W']+w['b'];h=np.maximum(h0,0);s=softmax(ps+(h@w['S']+w['bs']).reshape(-1,6,NS));a=sigmoid(pa+(h@w['A']+w['ba']).reshape(-1,6,NF));mask=y>=0;target=np.maximum(y,0);ii,jj=np.indices(y.shape);loss=-np.log(np.maximum(s[ii,jj,target],1e-8));Ls=(loss*mask).sum()/max(mask.sum(),1);gs=s.copy();gs[ii,jj,target]-=1;gs*=mask[...,None]/max(mask.sum(),1)
  wt=(1+15*o)*vm[:,:,None];den=max(float(wt.sum()),1.);La=float((-(o*np.log(np.maximum(a,1e-8))+(1-o)*np.log(np.maximum(1-a,1e-8)))*wt).sum()/den);ga=(a-o)*wt/den*lam;gs=gs.reshape(len(X),-1)*weight;ga=ga.reshape(len(X),-1)*weight;dh=(gs@w['S'].T+ga@w['A'].T)*(h0>0);gr={'S':h.T@gs,'bs':gs.sum(0),'A':h.T@ga,'ba':ga.sum(0),'W':X.T@dh,'b':dh.sum(0)};self.step+=1
  for k,g in gr.items():
   if k in ['S','A','W']:g=g+1e-4*w[k]
   self.m[k]=.9*self.m[k]+.1*g;self.v[k]=.999*self.v[k]+.001*g*g;w[k]-=rate*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-7)
  return float(Ls),La

def decode_heads(s,a,duration,minfr=3,cut=.55,backfill=False):
 out=[];T=len(s);path=np.zeros((T,6),np.int16)
 for k in range(6):path[:,k]=viterbi(np.log(np.maximum(s[:,k],1e-7)),a[:,k],1.8,.65,2.2,.13)
 for k in range(6):
  i=0
  for f in range(NF):
   pass
  peaks={f:find_peaks(a[:,k,f],height=cut,distance=4)[0]for f in range(NF)}
  while i<T:
   f=int(path[i,k])-1;j=i+1
   while j<T and path[j,k]==path[i,k]:j+=1
   if f>=0 and j-i>=minfr and TUN[k]+f<=84:
    pk=peaks[f];near=[q for q in pk if abs(q-i)<=3];start=min(near,key=lambda q:abs(q-i))if near else i;cuts=[start]+[q for q in pk if q>=start+4 and q<=j-3];u=min(j*H,duration);last=cuts[0];good=[last]
    for q in cuts[1:]:
     if q-last>=4:good.append(q);last=q
    for q,v in zip(good,good[1:]+[j]):
     t=q*H;off=min(v*H,u)
     if off-t>=.045:out.append({'midi':int(TUN[k]+f),'onset_us':round(t*1e6),'offset_us':round(off*1e6),'position':(k+1,f),'alternatives':[(k+1,f)]})
   i=j
  if backfill:
   for f,pk in peaks.items():
    for q in pk:
     if a[q,k,f]<max(cut,.78)or np.max(s[q:min(T,q+6),k,f+1],initial=0)<.45:continue
     t=q*H;p=int(TUN[k]+f)
     if p>84 or any(e['position']==(k+1,f)and abs(e['onset_us']/1e6-t)<=.095 for e in out):continue
     end=q+1
     while end<T and end-q<86 and s[end,k,f+1]>=.2:end+=1
     off=min(max(q+3,end)*H,duration)
     if off-t>=.045:out.append({'midi':p,'onset_us':round(t*1e6),'offset_us':round(off*1e6),'position':(k+1,f),'alternatives':[(k+1,f)]})
 return sorted(out,key=lambda e:(e['onset_us'],e['midi']))

def run():
 GS=json.loads((P.parent/'guitarset/state_manifest.json').read_text());GT=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={};data={};refs={}
 for c,r in GS.items():meta['gs_'+c]={'domain':'gs','split':r['split'],'player':r['player']}
 for c in GT:meta['gt_'+c]={'domain':'gt','split':'test'if c.startswith('P2')else('dev'if c.endswith('chords_Set2_min')or c.endswith('scales_A')else'train'),'player':c[:2]}
 for c,m in meta.items():
  tc=np.load(D/(c+'_tc.npy'));x,ps,pa=prep(c,tc);r,excluded=load_labels(c);refs[c]=r;y,o,valid,weak=make_targets(r,excluded,len(tc));raw=dict(np.load(D/(c+'_bp.npz')));dur=float(raw['duration'])/1e6;data[c]={'x':x,'ps':ps,'pa':pa,'y':y,'o':o,'valid':valid,'weak':weak,'tc':tc,'duration':dur};print('data',c,len(x),len(r),flush=True)
 def cs(d,s):return [c for c,m in meta.items()if m['domain']==d and m['split']==s]
 assert {meta[c]['player']for c in cs('gs','train')}.isdisjoint({meta[c]['player']for c in cs('gs','test')})
 assert {meta[c]['player']for c in cs('gt','train')}.isdisjoint({meta[c]['player']for c in cs('gt','test')})
 # Fit scaler to acoustic training only, same feature transform across all arms.
 train_gs=cs('gs','train');train_gt=cs('gt','train');X=np.concatenate([data[c]['x']for c in train_gs]);mu=X.mean(0);sd=np.maximum(X.std(0),.2);del X
 for v in data.values():v['x']=np.clip((v['x']-mu)/sd,-6,6).astype(np.float32)
 # aggregate metrics exact-onset, pitch-onset and frame activity.
 def eval_(pr,split,frame=False):
  out={}
  for d in ['gs','gt']:
   ca=cs(d,split);out[d]={'exact':{str(t):aggregate([dense_events(pr[c],refs[c],t,True)for c in ca])for t in [.05,.10]},'pitch':{str(t):aggregate([dense_events(pr[c],refs[c],t,False)for c in ca])for t in [.05,.10]}}
   if frame:
    out[d]['frame']=aggregate([frame_metric(pr[c],refs[c],data[c]['duration'])for c in ca])
    out[d]['per_clip']={c:{'exact50':aggregate([dense_events(pr[c],refs[c],.05,True)]),'pitch50':aggregate([dense_events(pr[c],refs[c],.05,False)]),'player':meta[c]['player']}for c in ca}
  return out
 baseline={};state0={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c in meta:
  if meta[c]['split']=='train':continue
  tc=data[c]['tc'];ev={k:[e for e in v if e['midi']<=84]for k,v in B[c].items()};baseline[c]=decode(feature_events(ev,tc,[],'default'),0.,0.,1.1,True);F=features(c,tc,[]);state0[c]=extract(F,states(F,fixed),fixed)
 out={'protocol':{'train_steps':360,'batch_size':128,'seed':73,'cutoff_seconds':44.8,'baseline_prior_weights':'previous 20s pilot, no retraining, original dev decoder','full_model_fixed_decoder_comparison':'same original pilot decoder','dev_search':'full 6 GS and 2 GT dev clips only'},'splits':{f'{d}_{s}':{'clips':len(cs(d,s)),'references':sum(len(refs[c])for c in cs(d,s)),'players':sorted({meta[c]['player']for c in cs(d,s)}),'frames':sum(len(data[c]['x'])for c in cs(d,s)),'audio_seconds':sum(data[c]['duration']for c in cs(d,s))}for d in ['gs','gt']for s in ['train','dev','test']},'baseline_dev':eval_(baseline,'dev'),'fixed_state_dev':eval_(state0,'dev'),'baseline':eval_(baseline,'test',True),'fixed_state':eval_(state0,'test',True),'models':{}}
 pilot=json.loads((P/'scale_snapshot/learned_temporal_result.json').read_text())
 specs=[('gs_dense_only','none',1.),('gs_plus_weak_gt','weak',1.),('gs_plus_dense_gt','full',1.),('pooled_state_only','full',0.)]
 for name,mode,lam in specs:
  rng=np.random.default_rng(73);model=MultiTask(len(mu));history=[];weakframes={c:np.flatnonzero(np.any(data[c]['weak']>=0,axis=1))for c in train_gt}
  for epoch in range(8):
   loss=[]
   for step in range(45):
    gt=mode!='none'and step%3==0;c=rng.choice(train_gt if gt else train_gs);v=data[c];isweak=gt and mode=='weak';pool=weakframes[c]if isweak else np.arange(len(v['x']));idx=rng.choice(pool,128,replace=True);y=v['weak'][idx]if isweak else v['y'][idx];valid=np.zeros_like(v['valid'][idx])if isweak else v['valid'][idx];loss.append(model.train(v['x'][idx],v['ps'][idx],v['pa'][idx],y,v['o'][idx],valid,rate=.001*(1-.6*epoch/8),lam=lam,weight=.6 if isweak else 1.))
   history.append(np.mean(loss,axis=0).tolist());print('train',name,epoch+1,history[-1],flush=True)
  # Evaluate the previous trained model on the exact same full test set, with its original decoder.
  w0=np.load(P/'scale_snapshot'/(name+'_weights.npz'));old=MultiTask(len(mu));old.w={k:w0[k] for k in old.w};old_arm=pilot['models'][name]['dev_best'][1];old_preds={}
  for c,v in data.items():
   if meta[c]['split']!='test':continue
   # Recover original unstandardized features from source features, not clipped standardized arrays.
   x0,ps0,pa0=prep(c,v['tc']);z0=np.clip((x0-w0['mu'])/w0['sd'],-6,6).astype(np.float32)
   old_preds[c]=decode_heads(*old.predict(z0,ps0,pa0,old_arm[0]),v['duration'],*old_arm[1:])
  old_test=eval_(old_preds,'test',True)
  # Compute posterior outputs once for each control weight on dev/test, select decoding thresholds by dev.
  preds={}
  for scale in [.5,1.]:
   preds[scale]={c:model.predict(v['x'],v['ps'],v['pa'],scale)for c,v in data.items()if meta[c]['split']!='train'}
  def predict(arm,split):
   scale,nf,cut,add=arm;return {c:decode_heads(*preds[scale][c],data[c]['duration'],nf,cut,add)for c,m in meta.items()if m['split']==split}
  grid=[]
  for arm in [(s,n,t,a)for s in [.5,1.]for n in [2,3,4]for t in [.45,.65]for a in [False,True]]:
   m=eval_(predict(arm,'dev'),'dev');grid.append((float(np.mean([m[d]['exact']['0.05']['f1']for d in ['gs','gt']])),arm,m))
  best=max(grid,key=lambda x:x[0]);test=eval_(predict(best[1],'test'),'test',True);fixed_test=eval_(predict(old_arm,'test'),'test',True);out['models'][name]={'history':history,'dev_best':best,'test':test,'pilot_decoder':old_arm,'pilot_full_test':old_test,'full_same_decoder_test':fixed_test,'params':sum(x.size for x in model.w.values()),'weak_positive_cells':sum(int((data[c]['weak']>=0).sum())for c in train_gt)if mode=='weak'else 0};print('TEST',name,best[0],best[1],[(d,test[d]['exact']['0.05']['f1'],test[d]['frame']['f1'])for d in ['gs','gt']],flush=True)
  np.savez_compressed(P/(name+'_scaled_weights.npz'),mu=mu,sd=sd,**model.w);(P/'learned_temporal_scaled_result.json').write_text(json.dumps(out,indent=2))
 print('BASE',[(d,out['baseline'][d]['exact']['0.05']['f1'],out['fixed_state'][d]['exact']['0.05']['f1'])for d in ['gs','gt']],flush=True)
if __name__=='__main__':run()
