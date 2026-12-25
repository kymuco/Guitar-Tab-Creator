"""Frozen source union, position-independent attack selection, strict assignment.
Model fitting and thresholds: old six P1 clips only. Existing recordings analyzed numerically."""
from joint_reselect import *
from pitch_first_core import select_pitch,assign_positions,attack_key
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import pickle
def acoustic_design(groups,raw,tc,B):
 flat,X=group_features(groups,raw,tc,B)
 # Positions enter raw_features only in own-string fields 7 and 9 and their
 # rank equivalents. Remove them, leaving maximum support across all strings.
 cols=[i for i in range(X.shape[1])if i not in (7,9,25,27)]
 a=X[:,cols];rows=[];ts=raw['times']
 for e in flat:
  t=e['onset_us']/1e6;u=e['offset_us']/1e6;k=e['midi']-21
  n=raw['note'][:,k];o=raw['onset'][:,k]
  def win(x,l,r):
   ix=(ts>=t+l)&(ts<=t+r);return x[ix] if ix.any() else np.zeros(1)
  pre=win(n,-.11,-.025);early=win(n,-.025,.09);later=win(n,.07,.18);on=win(o,-.045,.045);near=(ts>=t-.10)&(ts<=t+.10)
  delta=float(ts[np.flatnonzero(near)[np.argmax(o[near])]]-t)if near.any()else .15
  rows.append([np.max(early),np.mean(early),np.max(pre),np.mean(pre),np.mean(later),np.mean(early)-np.mean(pre),np.max(on),np.mean(on),delta,abs(delta),np.mean(early>=.3),np.mean(later>=.3),np.max(win(o,-.10,-.04)),np.max(win(o,.04,.10))])
 b=np.asarray(rows,float);rank=np.stack([rankdata(b[:,i])/len(b)for i in range(b.shape[1])],axis=1)
 return flat,a,np.column_stack([a,b,rank])
def train_model(sets,cs,arm):
 X=np.concatenate([sets[c][arm]for c in cs]);Y=np.concatenate([sets[c]['labels']for c in cs]);W=np.concatenate([sets[c]['weights']/max(1e-12,sets[c]['weights'].sum())for c in cs]);sc=StandardScaler().fit(X,sample_weight=W);m=LogisticRegression(C=.3,max_iter=500).fit(sc.transform(X),Y,sample_weight=W*len(W)/W.sum())
 return sc,m
def prob(v,m,arm):
 s,a=m;return a.predict_proba(s.transform(v[arm]))[:,1]
def detect(v,p,arm):
 mode,thr,sep=arm
 return select_pitch(v['groups'],p,thr,int(sep*1e6),anchors=v['base']if mode=='augment'else [])
def pitch_metrics(sets,cs,p,arm):
 m=[];w=[];count=0;per={}
 for c in cs:
  v=sets[c];x=detect(v,p[c],arm);a=dense_events(x,v['ref'],.05,False);b=dense_events(x,v['ref'],.1,False);m.append(a);w.append(b);count+=len(x);per[c]=aggregate([a])
 return {'pitch50':aggregate(m),'pitch100':aggregate(w),'selected':count,'per_clip':per}
def assign(v,x,trim):
 if not x:return [],[],{'optimal':True,'resolved':0,'held':0,'trimmed':0,'conflicts':0,'variables':0}
 sc,_=scores_for_events(x,v['audio'],v['bank']);prior=v['z'][[e['_idx']for e in x]];pref={attack_key(e):tuple(e['position'])for e in v['base']}
 a,b,info=assign_positions(x,prior+20*sc,allow_trim=trim,preferred=pref,margin=.5)
 return a,b,info
def evaluate_fixed(sets,cs,p,arm,trim):
 led=[];res=[];status=Counter();detail={};held_tp=0
 for c in cs:
  v=sets[c];x=detect(v,p[c],arm);out,held,info=assign(v,x,trim);l={'pitch50':dense_events(x,v['ref'],.05,False),'pitch100':dense_events(x,v['ref'],.1,False)};r=metrics(out,v['ref']);led.append(l);res.append(r);status.update(info)
  tp=dense_events(x,v['ref'],.05,False)[0]-r['pitch50'][0];held_tp+=tp;detail[c]={'ledger50':aggregate([l['pitch50']]),'resolved':combine([r]),'info':info,'reference_matches_lost_to_unresolved':tp}
 return {'ledger50':aggregate([x['pitch50']for x in led]),'ledger100':aggregate([x['pitch100']for x in led]),'resolved':combine(res),'info':dict(status),'reference_matches_lost_to_unresolved':held_tp,'per_clip':detail}
def run():
 B=json.load(open(D/'events.json'));M=json.load(open(P.parent/'reselect_manifest.json'));w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 dev=['gt_'+c for c in M['dev']];test=['gt_'+c for c in M['test']]
 for c in dev+test:
  y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);bank=banks[c[3:5]];base,raw,groups,q,z=frozen_base(c,y,bank,learner,w,qm,rw,B);tc=np.load(D/(c+'_tc.npy'))
  flat,a,b=acoustic_design(groups,raw,tc,B[c]);ref=load_labels(c)[0];labels,weight=candidate_targets(groups,flat,ref)
  sets[c]=dict(base=base,groups=groups,q=q,z=z,audio=y,bank=bank,ref=ref,core=a,extended=b,labels=labels,weights=weight);print('DATA',c,len(base),len(flat),a.shape[1],b.shape[1],flush=True)
 # Save private evaluation state for subsequent local tests, never export identified note events or audio.
 with open(P/'pitch_first_private_cache.pkl','wb')as f:pickle.dump((sets,dev,test),f)
 db=combine([metrics(sets[c]['base'],sets[c]['ref'])for c in dev]);tb=combine([metrics(sets[c]['base'],sets[c]['ref'])for c in test]);assert tb['pitch50']['tp']==489 and tb['exact50']['tp']==359
 out={'protocol':'Frozen union/residual-joint baseline, acoustic event selection independent of string/fret. Remove own-position feature columns 7,9/25,27. Core and extended (raw BP temporal shape) trained on old P1 six clips, clip-level leave-one-out, no test fit. Stage2 strict assignment with explicit unresolved events, calibrated spectral score + position prior. Two modes replace or augment baseline anchors; candidate count and pitch-only ledger separately from resolved tab metric. No publication.','baseline_dev':db,'baseline_test':tb,'stage1':{},'stage2':[],'test':{}}
 prob_dev={};prob_test={};models={}
 prob_dev['prior']={c:sigmoid(sets[c]['q'])for c in dev};prob_test['prior']={c:sigmoid(sets[c]['q'])for c in test}
 for feature in ['core','extended']:
  prob_dev[feature]={c:prob(sets[c],train_model(sets,[k for k in dev if k!=c],feature),feature)for c in dev};m=train_model(sets,dev,feature);models[feature]=m;prob_test[feature]={c:prob(sets[c],m,feature)for c in test}
  s,l=m;np.savez_compressed(P/('pitch_first_'+feature+'_weights.npz'),mean=s.mean_,scale=s.scale_,coef=l.coef_,intercept=l.intercept_)
 chosen=[]
 for name in ['prior','core','extended']:
  out['stage1'][name]={}
  for mode in ['replace','augment']:
   grid=[]
   for thr,sep in product([.10,.20,.30,.40,.50,.55,.60,.70,.80,.90],[.035,.055,.080,.100]):
    arm=(mode,thr,sep);r=pitch_metrics(sets,dev,prob_dev[name],arm);grid.append({'arm':arm,'dev':{k:r[k]for k in ['pitch50','pitch100','selected']}})
   valid=[a for a in grid if a['dev']['pitch50']['precision']>=db['pitch50']['precision']-.01 and a['dev']['pitch50']['f1']>db['pitch50']['f1']]
   # A full-stage candidate for each family only when it passes acoustic gate.
   best=max(valid,key=lambda a:(a['dev']['pitch50']['f1'],a['dev']['pitch100']['f1']),default=None)
   out['stage1'][name][mode]={'grid':grid,'selection':best}
   if best:chosen.append((name,best['arm']))
   print('STAGE1',name,mode,best,flush=True)
 # Evaluate stage2 only chosen families, not all 240 arms. No test outcome steering.
 for name,arm in chosen:
  for trim in [False,True]:
   r=evaluate_fixed(sets,dev,prob_dev[name],arm,trim);row={'model':name,'arm':arm,'trim':trim,'dev':r}
   row['admissible']=r['resolved']['pitch50']['precision']>=db['pitch50']['precision']-.01 and r['resolved']['pitch50']['f1']>=db['pitch50']['f1'] and r['resolved']['exact50']['f1']>=db['exact50']['f1'] and r['info'].get('held',0)==0
   out['stage2'].append(row);print('STAGE2',name,arm,trim,'admissible',row['admissible'],r['ledger50'],r['resolved']['pitch50'],r['resolved']['exact50'],r['info'],flush=True)
 ok=[r for r in out['stage2']if r['admissible']];best=max(ok,key=lambda r:(r['dev']['resolved']['pitch50']['f1'],r['dev']['resolved']['exact50']['f1']),default=None)
 out['selection']={k:best[k]for k in ['model','arm','trim']}if best else None
 # Report best pitch-only architecture as research even if positions have not passed,
 # frozen dev choice (top family by audio F1), never select from test.
 pitchbest=max(chosen,key=lambda a:pitch_metrics(sets,dev,prob_dev[a[0]],a[1])['pitch50']['f1'],default=None)
 if pitchbest:
  name,arm=pitchbest;out['pitch_only_choice']={'model':name,'arm':arm,'test':pitch_metrics(sets,test,prob_test[name],arm)}
  # fixed trim arm selected on dev only, by exact F1 within this family.
  candidates=[r for r in out['stage2']if r['model']==name and r['arm']==arm]
  if candidates:
   row=max(candidates,key=lambda r:(r['dev']['resolved']['pitch50']['f1'],r['dev']['resolved']['exact50']['f1']))
   out['pitch_only_choice']['assigned_test']=evaluate_fixed(sets,test,prob_test[name],arm,row['trim'])
 if best:
  name,arm,trim=best['model'],best['arm'],best['trim'];out['test']['selected']=evaluate_fixed(sets,test,prob_test[name],arm,trim)
 else:out['test']['selected']={'fallback':'unchanged frozen baseline','resolved':tb,'ledger50':tb['pitch50']}
 print('FINAL',out['selection'],'BASE',tb['pitch50'],tb['exact50'],'SELECTED',out['test']['selected']['resolved']['pitch50'],out['test']['selected']['resolved']['exact50'],flush=True)
 if pitchbest:print('PITCH_ONLY',out['pitch_only_choice']['test']['pitch50'],out['pitch_only_choice']['assigned_test']['resolved']['exact50'],out['pitch_only_choice']['assigned_test']['info'],flush=True)
 (P/'pitch_first_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
