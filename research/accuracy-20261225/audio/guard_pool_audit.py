from guard_integration_experiment import *
def run():
 sets,dev,test,transfer,fresh=pickle.load(open(P/'guard_private_cache.pkl','rb'));out={}
 for title,cs in [('old',test),('transfer',transfer),('fresh',fresh)]:
  counts=Counter();per={}
  for c in cs:
   v=sets[c];r=v['ref'];base=v['frozen'];matched=set(paired(base,r).values());pool=[(e,float(v['stage1_probs'][e['_idx']]))for g in v['groups']for e in g]+[(e,float(p))for e,p in zip(v['proposals'],v['peak_probs'])]
   cc=Counter(ref=len(r),matched=len(matched))
   for j,x in enumerate(r):
    if j in matched:continue
    t,u,m,s,f=x;cc['missing']+=1
    raw=[(e,p)for e,p in pool if e['midi']==m and abs(e['onset_us']/1e6-t)<=.05]
    if not raw:cc['no_source_candidate']+=1;continue
    cc['source_candidate']+=1
    raw=[(e,p)for e,p in raw if p>=.1]
    if not raw:cc['all_below_floor']+=1;continue
    good=[e for e,p in raw if guard_eligible(v['raw'],base,e,'strict',.25)]
    rev=[e for e,p in raw if guard_eligible(v['raw'],base,e,'review',.25)]
    if rev:cc['review_pair_support']+=1
    if not good:cc['no_strict_pair_support']+=1;continue
    cc['strict_pair_support']+=1
    free=[(e,positions(v,e))for e in good]
    if any(o for e,o in free):cc['strict_free_position']+=1
    else:cc['strict_blocked']+=1
    if any(any((ss,ff)==(s,f)for rank,g,ss,ff in o)for e,o in free):cc['strict_true_position_free']+=1
   counts.update(cc);per[c]=dict(cc)
  out[title]={'aggregate':dict(counts),'per_clip':per};print(title,dict(counts),flush=True)
 json.dump(out,open(P/'guard_pool_audit_result.json','w'),indent=2)
if __name__=='__main__':run()
