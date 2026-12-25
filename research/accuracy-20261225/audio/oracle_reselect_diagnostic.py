"""Reference-assisted diagnostics only, never a deployable decoder."""
from joint_reselect import *
import pickle

def run():
 sets,dev,test=pickle.load(open(P/'reselect_private_cache.pkl','rb'));counts=Counter();rows=[];base=[];per={}
 for c in test:
  v=sets[c];ev=v['base'];ref=v['ref'];mods=v['mods'];match=paired(ev,ref);miss=[r for i,r in enumerate(ref)if i not in set(match.values())];p0=dense_events(ev,ref,.05,False);e0=dense_events(ev,ref,.05,True);valid=[]
  for m in mods:
   p=m['event'];kind=m['kind'];new=apply_mod(ev,m);p1=dense_events(new,ref,.05,False);e1=dense_events(new,ref,.05,True);dp=p1[0]-p0[0];de=e1[0]-e0[0]
   if dp>=0 and de>=0 and (dp>0 or de>0) and not (kind=='replace' and abs(m['gap'])>.1 and not m['same_pitch']):valid.append((m,dp,de))
  # Oracle chooses nonoverlapping safe one-step modifications, prioritizing exact improvement.
  selected=[]
  for m,dp,de in sorted(valid,key=lambda a:(-a[2],-a[1],-a[0]['delta'])):
   if all(not mod_conflict(ev,m,q)for q in selected):selected.append(m)
  rem={m['block']for m in selected if m['kind']=='replace'};trim={m['block']:m['event']['onset_us']-5000 for m in selected if m['kind']=='trim'};out=[dict(x,offset_us=trim[i])if i in trim else x for i,x in enumerate(ev)if i not in rem]+[m['event']for m in selected];out=sorted(out,key=lambda x:(x['onset_us'],x['midi'],x['position']));assert feasible(out)or not feasible(ev)
  a=metrics(out,ref);rows.append(a);base.append(metrics(ev,ref));counts['safe_oracle_variants']+=len(valid);counts['oracle_selected']+=len(selected)
  d=Counter(missing=len(miss))
  for t,u,p,s,f in miss:
   cs=[m for m in mods if m['event']['midi']==p and abs(m['event']['onset_us']/1e6-t)<=.05]
   if not cs:continue
   d['proposal_match']+=1
   if any(tuple(m['event']['position'])==(s,f)for m in cs):d['proposal_exact']+=1
   if max(.25*m['rp']+.75*m['re'] for m in cs)>=.95:d['residual_score_ge_095']+=1
   if max(m['delta']for m in cs)>=.005:d['counterfactual_improves_fit']+=1
   if any((m['kind']=='add' or m['kind']=='trim' or (abs(m['gap'])<=.1 or m['same_pitch']))and m['delta']>=.005 and .25*m['rp']+.75*m['re']>=.85 for m in cs):d['combined_gate_085']+=1
   if any(m['event']['midi']==p and abs(m['event']['onset_us']/1e6-t)<=.05 for m,dp,de in valid if dp>0):d['truth_safe_mod_exists']+=1
  counts.update(d);per[c]={'diagnostic':dict(d),'oracle':combine([a])}
 out={'warning':'Uses true references to select modifications, a diagnostic upper-potential example only; not an actual deployable inference, not globally optimal. One-step safe edits selected greedily and scored with true references.','baseline':combine(base),'oracle_example':combine(rows),'counts':dict(counts),'per_clip':per};print(json.dumps(out,indent=2),flush=True);(P/'oracle_reselect_diagnostic_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
