from guard_integration_experiment import *
def main():
 sets,dev,test,transfer,fresh=pickle.load(open(P/'guard_private_cache.pkl','rb'))
 for c,v in sets.items():v['guard_candidates'],_=candidates(v)
 # Compare exactly the previous guard against new strict evidence separately.
 # Novel-only arm masks existing baseline pair evidence, never uses labels in candidate selection.
 splits={'dev':dev,'old':test,'transfer':transfer,'fresh':fresh};out={}
 for mode in ('base','strict','novel'):
  original={c:list(v['guard_candidates'])for c,v in sets.items()}
  if mode=='novel':
   for c,v in sets.items():v['guard_candidates']=[x for x in v['guard_candidates']if x['strict']and not x['base']]
  arm=(mode if mode!='novel'else'strict',.1,.1,.25,0)
  out[mode]={'aggregate':{},'fp_taxonomy':{}}
  for split,cs in splits.items():
   out[mode]['aggregate'][split]=scores(sets,cs,arm)
   cls=Counter()
   for c in cs:
    v=sets[c];pred,added=apply(v,arm);ref=v['ref'];before=v['frozen'];oldp=set(paired(before,ref).values());matchp=paired(pred,ref)
    newmap={(e['_idx'],e['onset_us'],e['midi']):i for i,e in enumerate(pred)}
    for e in added:
     i=newmap[(e['_idx'],e['onset_us'],e['midi'])]
     if i in matchp:cls['true_pitch_time']+=1;continue
     t=e['onset_us']/1e6;p=e['midi'];near=[j for j,r in enumerate(ref)if r[2]==p and abs(r[0]-t)<=.1]
     wider=[j for j,r in enumerate(ref)if r[2]==p and abs(r[0]-t)<=.25]
     if any(j not in oldp for j in near):cls['near_missed_ref_50_to_100']+=1
     elif any(j in oldp for j in near):cls['near_already_matched']+=1
     elif any(j not in oldp for j in wider):cls['wider_missed_ref_100_to_250']+=1
     elif wider:cls['wider_already_matched']+=1
     else:cls['no_same_pitch_ref_within250']+=1
   out[mode]['fp_taxonomy'][split]=dict(cls)
   print(mode,split,out[mode]['aggregate'][split]['metrics']['pitch50'],dict(cls),flush=True)
  for c,v in sets.items():v['guard_candidates']=original[c]
 json.dump(out,open(P/'guard_attribution_result.json','w'),indent=2)
if __name__=='__main__':main()
