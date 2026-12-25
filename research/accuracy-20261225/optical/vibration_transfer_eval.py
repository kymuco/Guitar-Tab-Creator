"""Development selection on one existing A-string file, then frozen test.
Metrics: intended sounding-string window proxy; other strings not intended,
not independent ground truth of vibration. No pitch/attack/score output."""
import numpy as np,json,pathlib,sys
P=pathlib.Path(__file__).parent
LIST={'acoustic_A':1,'acoustic_E':0,'acoustic_D':3,'acoustic_G':2,'acoustic_A2':1,'electric_D':2,'electric_E':0,'electric_G':3}
def windows(key,rate=240):
 f=np.load(P/(key+f'_{rate}_private.npz'));ids=f['ids'];j=json.load(open(P/(key+'_intervals.json')));on=np.array(j['BBOnsets'])-1;off=np.array(j['BBOffsets'])-1
 assert len(on)==len(off)==13 and 240<on.min() and off.max()<f['n_frames']
 # 1s quiet prefix for all clips, evaluated at independent 100ms centers
 cal=ids<216
 ix=np.arange(0,len(ids),max(1,round(24/(ids[1]-ids[0]))));t=ids[ix]
 active=np.any((t[:,None]>=on+24)&(t[:,None]<=off-24),axis=1)
 gap=np.all((t[:,None]<on-24)|(t[:,None]>off+24),axis=1)&(t>=240)
 return f,cal,ix,active,gap
def assess(key,feature,margin,rate=240):
 f,cal,ix,active,gap=windows(key,rate);x=f[feature];c=x[cal];mu=np.median(c,axis=0);rng=np.quantile(c,.9,axis=0)-mu;floor=max(1e-10,float(np.median(rng))*.15)
 z=(x-mu)/np.maximum(rng,floor);th=np.quantile(z[cal],.99,axis=0)+margin
 y=z[ix]-th;mask=y>0;tar=LIST[key];top=np.argmax(y,axis=1)
 tp=int(np.sum(mask[active,tar]));positive=int(active.sum());fp_other=int(mask[active].sum()-tp);fp_gap=int(mask[gap].sum());fp=fp_other+fp_gap
 return {'active':positive,'gaps':int(gap.sum()),'lanes':x.shape[1],'tp':tp,'fp_other':fp_other,'fp_gap':fp_gap,'gap_any':int(mask[gap].any(axis=1).sum()),'top_correct':int((top[active]==tar).sum()),'target_top_detected':int(np.sum((top[active]==tar)&mask[active,tar])),'recall':tp/max(1,positive),'precision':tp/max(1,tp+fp),'f1':2*tp/max(1,positive+tp+fp)}
def combine(rows):
 from collections import Counter
 c=Counter()
 for v in rows:
  c.update({k:v[k]for k in ['active','gaps','tp','fp_other','fp_gap','gap_any','top_correct','target_top_detected']})
 c=dict(c);fp=c['fp_other']+c['fp_gap'];c.update(recall=c['tp']/max(1,c['active']),precision=c['tp']/max(1,c['tp']+fp),f1=2*c['tp']/max(1,c['active']+c['tp']+fp));return c
def select():
 f=np.load(P/'acoustic_A_240_private.npz');arms=[]
 for name in f.files:
  if name in ['ids','n_frames']:continue
  for m in [0.,.5,1.,2.,3.,5.,8.]:
   a=assess('acoustic_A',name,m)
   arms.append(dict(feature=name,margin=m,dev=a))
 good=[a for a in arms if a['dev']['recall']>=.65 and a['dev']['gap_any']/max(1,a['dev']['gaps'])<=.25]
 best=max(good,key=lambda r:(r['dev']['f1'],r['dev']['recall'],-r['margin'])) if good else max(arms,key=lambda r:r['dev']['f1'])
 report={'protocol':'A source only selected before transfer evaluation. Same pre-attack 1s quiet calibration, 100ms centers, ±100ms exclusion near annotation boundaries. All strings independently thresholded, no winner-take-all. GT intended string and visual-spectrogram time intervals, no actual vibration truth of other strings. 40 features x7 margins. Select max F1 with recall>=.65 and gap-any <=.25 if feasible; otherwise exploratory max F1. No production changes.', 'arms':len(arms),'passing_gate':len(good),'selected':best,'baseline':assess('acoustic_A','center_abs_mean',0),'top10':sorted(arms,key=lambda a:-a['dev']['f1'])[:10]}
 json.dump(report,open(P/'vibration_frozen_selection.json','w'),indent=2)
 print(json.dumps(report,indent=2))
def evaluate():
 r=json.load(open(P/'vibration_frozen_selection.json'));s=r['selected'];base=('center_abs_mean',0.)
 out={'frozen_dev':r,'clips':{},'missing':[],'excluded':{'electric_D':'author intervals end beyond video; audio QC failed, fixed shift did not transfer'}}
 for key in LIST:
  if key in out['excluded']:continue
  if not (P/(key+'_240_private.npz')).exists():out['missing'].append(key);continue
  out['clips'][key]={'baseline':assess(key,*base),'selected':assess(key,s['feature'],s['margin']),**{'ablation_'+k:assess(key,v['feature'],v['margin'])for k,v in r.get('ablations',{}).items()}}
 for names,tag in [([k for k in LIST if k!='acoustic_A'],'heldout'),([k for k in LIST if k.startswith('acoustic_')and k!='acoustic_A'],'acoustic_transfer'),([k for k in LIST if k.startswith('electric')],'electric_transfer')]:
  names=[k for k in names if k in out['clips']]
  out[tag]={v:combine([out['clips'][k][v]for k in names])for v in out['clips'][names[0]]} if names else {}
 for rate in [120,60]:
  out[f'dev_subsample_{rate}']={'baseline':assess('acoustic_A',*base,rate),'selected':assess('acoustic_A',s['feature'],s['margin'],rate)}
 print(json.dumps({k:v for k,v in out.items()if k!='frozen_dev'},indent=2));json.dump(out,open(P/'vibration_transfer_result.json','w'),indent=2)
if __name__=='__main__':{'select':select,'eval':evaluate}[sys.argv[1]]()
