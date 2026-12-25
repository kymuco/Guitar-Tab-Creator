"""Pitch first: preserve attack ledger even when string assignment is infeasible.
No audio rendering or notation export. Numeric analysis of existing recordings."""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
TUN=np.array([64,59,55,50,45,40])
def attack_key(e):return int(e['midi']),int(e['onset_us']),int(e['_idx'])
def pitch_record(e,confidence,anchored=False):
 return {k:e[k]for k in ('_idx','midi','onset_us','offset_us','source')}|{'pitch_confidence':float(confidence),'anchored':bool(anchored)}
def select_pitch(groups,scores,threshold,min_sep_us,anchors=()):
 # This decision does not read string/fret, assignment confidence, or interval collision.
 out=[pitch_record(e,scores[e['_idx']],True)for e in anchors];seen=set(e['_idx']for e in anchors);active_groups=set()
 variants=[]
 for i,g in enumerate(groups):
  if any(v['_idx']in seen for v in g):active_groups.add(i)
  for v in g:variants.append((float(scores[v['_idx']]),i,v))
 variants.sort(key=lambda r:(-r[0],r[2]['onset_us'],r[2]['midi'],r[2]['_idx']))
 for prob,i,v in variants:
  if prob<threshold:break
  if i in active_groups or v['_idx']in seen:continue
  if any(x['midi']==v['midi']and abs(x['onset_us']-v['onset_us'])<min_sep_us for x in out):continue
  out.append(pitch_record(v,prob));active_groups.add(i);seen.add(v['_idx'])
 return sorted(out,key=lambda x:(x['onset_us'],x['midi'],x['_idx']))
def valid(m):return [s for s,a in enumerate(TUN)if 0<=m-a<=22]
def collides(a,b):
 if a['position'][0]!=b['position'][0]:return False
 return min(a['offset_us'],b['offset_us'])-max(a['onset_us'],b['onset_us'])>30000 or abs(a['onset_us']-b['onset_us'])<25000
def assign_positions(events,scores,allow_trim=False,preferred=None,margin=.5):
 if not events:return [],[],{'optimal':True,'resolved':0,'held':0,'trimmed':0,'variables':0,'conflicts':0}
 preferred=preferred or {};n=len(events);opts=[];per=[[]for _ in events];t=np.array([a['onset_us']for a in events]);u=np.array([a['offset_us']for a in events])
 for i,a in enumerate(events):
  strings=valid(a['midi']);end=[int(u[i])]
  if allow_trim:
   cut=np.unique(t[(t>=t[i]+50000)&(t<u[i]-30000)])
   if len(cut)>3:cut=cut[[0,len(cut)//2,-1]]
   end+=list(map(int,cut))
  if not strings:continue
  best=max(scores[i,s]for s in strings)
  for s in strings:
   for en in end:
    z=float(np.clip(scores[i,s]-best,-25,0));hint=preferred.get(attack_key(a));moved=bool(hint and hint[0]!=s+1)
    trim=0 if en==u[i]else .2+.8*(u[i]-en)/max(1,u[i]-t[i])
    # Cardinality dominates position score; existing pitch anchors preferred if unresolved.
    reward=10000.+z-margin*moved-trim+(.8 if a.get('anchored')else 0)+.2*float(a.get('pitch_confidence',0))
    opt=dict(a,position=(s+1,int(a['midi']-TUN[s])),offset_us=en,assignment_status='resolved',duration_trimmed=bool(en!=u[i]))
    per[i].append(len(opts));opts.append((i,opt,reward))
 rows=[];cols=[];row=0
 for ii in per:rows.extend([row]*len(ii));cols.extend(ii);row+=1
 for i in range(n):
  for j in range(i+1,n):
   if t[j]>u[i]+25000:break
   for a in per[i]:
    for b in per[j]:
     if collides(opts[a][1],opts[b][1]):
      rows.extend([row,row]);cols.extend([a,b]);row+=1
 if opts:
  A=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(row,len(opts))).tocsc()
  sol=milp(-np.array([a[2]for a in opts]),integrality=np.ones(len(opts)),bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,1),options={'time_limit':3.,'mip_rel_gap':0.0})
  if sol.success and sol.x is not None:chosen=list(np.flatnonzero(sol.x>.5));optimal=True
  else:
   chosen=[];seen=set()
   for a in sorted(range(len(opts)),key=lambda i:-opts[i][2]):
    i,v,_=opts[a]
    if i not in seen and all(not collides(v,opts[b][1])for b in chosen):chosen.append(a);seen.add(i)
   optimal=False
 else:chosen=[];optimal=True
 together={opts[a][0]:opts[a][1]for a in chosen};out=[together[i]for i in sorted(together)];held=[dict(e,assignment_status='unresolved',reason='no_feasible_position_in_selected_assignment')for i,e in enumerate(events)if i not in together]
 assert len(out)+len(held)==n
 assert not any(collides(a,b)for i,a in enumerate(out)for b in out[i+1:])
 assert {attack_key(a)for a in out+held}=={attack_key(a)for a in events}
 return out,held,{'optimal':optimal,'resolved':len(out),'held':len(held),'trimmed':sum(x['duration_trimmed']for x in out),'variables':len(opts),'conflicts':0}
