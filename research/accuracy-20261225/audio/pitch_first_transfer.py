"""Frozen transfer to 12 additional, previously unused Guitar-TECHS drills.
No ref data used for model fit, threshold, or assignment."""
from pitch_first_compare import *
def run():
 M=json.load(open(P.parent/'pitch_first_transfer_manifest.json'));B=json.load(open(D/'events.json'));w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};ww=dict(np.load(P/'pitch_first_extended_weights.npz'))
 S=json.load(open(P/'pitch_first_result.json'))['selection'];assert S=={'model':'extended','arm':['replace',.4,.1],'trim':False}
 out={'protocol':'12 newly selected disjoint drill clips from same two performers/guitars, fixed earlier weights and .4/.1 threshold/separation; no recalibration beyond same scales_A profiles. Compare frozen baseline and new pitch-first strict assignment, no test fit; 44.8s cutoff, 50/100ms.','selection':S,'per_clip':{}}
 rows={};counts=Counter()
 for n in M['test']:
  c='gt_'+n;y=read_audio(P.parent/'chords/attack_data'/(n+'.wav'),45);bank=banks[n[:2]];base,raw,groups,q,z=frozen_base(c,y,bank,learner,w,qm,rw,B);tc=np.load(D/(c+'_tc.npy'));flat,a,b=acoustic_design(groups,raw,tc,B[c]);ref=load_labels(c)[0]
  v={'base':base,'groups':groups,'z':z,'audio':y,'bank':bank,'ref':ref,'extended':b}
  p=frozen_prob(v,ww);x=detect(v,p,S['arm']);new,held,info=assign(v,x,S['trim']);d=compare_events(v,new);counts.update(d);m1=metrics(base,ref);m2=metrics(new,ref);ml=dense_events(x,ref,.05,False);rows[n]=(m1,m2,ml,info)
  out['per_clip'][n]={'baseline':combine([m1]),'new':combine([m2]),'pitch_ledger':aggregate([ml]),'assignment':info,'changes':d};print('CLIP',n,'base/new pitch',m1['pitch50'],m2['pitch50'],'exact',m1['exact50'],m2['exact50'],'info',info,flush=True)
 out['aggregate']={}
 for s,cs in [('all',list(rows)),('P1',[k for k in rows if k.startswith('P1')]),('P2',[k for k in rows if k.startswith('P2')]),('chords',[k for k in rows if '_chords_'in k]),('scales',[k for k in rows if '_scales_'in k])]:
  ag=[rows[c]for c in cs];ii=Counter()
  for _,_,_,info in ag:ii.update(info)
  out['aggregate'][s]={'baseline':combine([v[0]for v in ag]),'new':combine([v[1]for v in ag]),'pitch_ledger':aggregate([v[2]for v in ag]),'assignment':dict(ii)}
  print('AGG',s,out['aggregate'][s],flush=True)
 out['changes']=dict(counts);(P/'pitch_first_transfer_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
