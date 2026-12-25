from learned_guard_verifier import *
import hashlib
def main():
 r=json.load(open(P/'learned_guard_verifier_result.json'));best=r['selected'];assert best
 sets,dev,test,transfer,fresh=pickle.load(open(P/'guard_private_cache.pkl','rb'));prep_data(sets)
 train_cs=[c for c in dev+test+transfer if c.startswith('gt_P1')];p2=[c for c in test+transfer if c.startswith('gt_P2')]
 sc,m=train(sets,train_cs,best['C']);path=P/'guard_candidate_verifier_weights.npz'
 np.savez_compressed(path,mean=sc.mean_,scale=sc.scale_,coef=m.coef_,intercept=m.intercept_,threshold=np.array(best['threshold']),require_repeat=np.array(best['repeat']))
 w=np.load(path)
 def frozen(v):return sigmoid(((v['Xg']-w['mean'])/w['scale']@w['coef'].T+w['intercept']).ravel())
 checks={}
 for title,cs in [('P2',p2),('fresh',fresh)]:
  z=eval(sets,cs,{c:frozen(sets[c])for c in cs},float(w['threshold']),bool(w['require_repeat']))
  assert z==r['results'][title],title;checks[title]=z
 out={'weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reproduced':checks,'features':['source_probability','observed_onset','raw_peak_source','strict_pair','old_pair','post_note_max','post_note_mean','pre_note_max','pre_note_mean','post_minus_pre_mean','late_note_mean','local_onset_max','same_pitch_gap','other_pitch_gap','separate_repeat','spectral_residual_gain','position_score','position_margin','duration','free_positions'],'auto_apply':False}
 print('frozen reproducible',out['weights_sha256'],flush=True);json.dump(out,open(P/'guard_frozen_verification.json','w'),indent=2)
if __name__=='__main__':main()
