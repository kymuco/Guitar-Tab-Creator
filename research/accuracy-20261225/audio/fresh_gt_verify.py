"""Frozen transfer test on 12 previously unused Guitar-TECHS exercise recordings.
No model fitting or threshold selection on new recordings; no audio rendering.
"""
from residual_learned import *
from pathlib import Path
import hashlib

def frozen_predict(pp,weights):
 X=(design(pp)-weights['mean'])/weights['scale'];return np.column_stack([sigmoid((X@weights[k+'_coef'].T+weights[k+'_intercept']).ravel())for k in ['pitch','exact']])

def metrics(pred,ref):
 return {'pitch50':dense_events(pred,ref,.05,False),'exact50':dense_events(pred,ref,.05,True),'pitch100':dense_events(pred,ref,.1,False),'exact100':dense_events(pred,ref,.1,True),'chords':chord_completeness(pred,ref)}

def combine(rows):
 out={k:aggregate([a[k]for a in rows])for k in ['pitch50','exact50','pitch100','exact100']};out['chords']=list(map(int,np.sum([a['chords']for a in rows],axis=0)));return out

def run():
 B=json.loads((P/'fresh_gt_features/events.json').read_text());man=json.loads((P.parent/'idmt/fresh_gt_manifest.json').read_text());assert set(B)=={'gt_'+k for k in man};assert not(set(man)&set(json.loads((P.parent/'chords/attack_manifest.json').read_text())))
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};rows={};diags={};annotation={};hashes={}
 arm=(.95,.75)
 for c in B:
  p=c[3:5];src=P.parent/'chords/attack_data'/(c[3:]+'.wav');jp=src.with_suffix('.jams');an=json.load(open(jp));annotation[c]=all(a.get('sandbox',{}).get('strum_annotated') is True for a in an['annotations']if a['namespace']=='note_midi');assert annotation[c],c;hashes[c]={'wav_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'jams_sha256':hashlib.sha256(jp.read_bytes()).hexdigest()}
  y=read_audio(src,45);ev,raw,status,groups,q,z=baseline(c,y,banks[p],learner,w,qm,B,True);assert status=='calibrated',status
  plain,_=choose(*build_options(groups,q,z,3),.55,1.,'greedy');assert event_signature(plain)==event_signature(ev)
  pp=proposals(ev,y,banks[p],raw,groups,q,z);v={'ev':ev,'proposals':pp};pr=frozen_predict(pp,rw)if pp else np.empty((0,2));added,n=select_learned(v,arm,pr);joint=added;info={'optimal':True,'moved':0}
  if n:
   sc,_=scores_for_events(added,y,banks[p]);pri=z[[e['_idx']for e in added]];candidate,info=solve_graph(added,pri+20*sc,np.ones(len(added)),margin=.5,allow_drop=False,allow_trim=False)
   assert event_signature(candidate)==event_signature(added)
   if info['optimal']:joint=candidate
  ref=load_labels(c)[0];rows[c]={k:metrics(a,ref)for k,a in [('union',plain),('calibrated',ev),('residual',added),('residual_joint',joint)]};diags[c]={'ref':len(ref),'added':n,'moved':info['moved'],'optimal':bool(info['optimal']),'proposal_variants':len(pp),'union_pool_pitch50':len(group_matching(groups,ref,.05)),'union_pool_pitch100':len(group_matching(groups,ref,.10)),'union_pool_exact_top3_50':len(group_matching(groups,ref,.05,z,3)),'candidate_pool_pitch_upper_gain':dense_events(ev+pp,ref,.05,False)[0]-dense_events(ev,ref,.05,False)[0]};print('CLIP',c,diags[c],rows[c]['calibrated']['pitch50'],rows[c]['residual_joint']['pitch50'],rows[c]['calibrated']['exact50'],rows[c]['residual_joint']['exact50'],flush=True)
 out={'protocol':'12 preselected new Guitar-TECHS exercise recordings from same two known instruments and performers; previous 14 clips excluded; frozen calibration from their separate scales_A, previously learned weights and thresholds .95/.75, 20/.5 joint. No retuning. No geometry. JAMS strum_annotated true for all 6 strings in every clip; original MIDI annotation synchronization may differ by up to 100ms. 44.8s cutoff and 50/100ms onset tolerance.','hashes':hashes,'annotation':annotation,'per_clip':rows,'diagnostic':diags,'aggregates':{}}
 for name,cs in [('all',list(rows)),('P1',[c for c in rows if c.startswith('gt_P1')]),('P2',[c for c in rows if c.startswith('gt_P2')]),('chords',[c for c in rows if '_chords_'in c]),('scales',[c for c in rows if '_scales_'in c])]:
  a={k:combine([rows[c][k]for c in cs])for k in ['union','calibrated','residual','residual_joint']};out['aggregates'][name]=a;print('AGG',name,a,flush=True)
 (P/'fresh_gt_verify_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
