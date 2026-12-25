from joint_decode import *
M=json.loads((P/'joint_manifest_private.json').read_text());B=json.loads((P/'joint_bp_private.json').read_text());V=json.loads((P/'joint_vision_private.json').read_text());R=json.loads((P/'joint_result.json').read_text());src,w,tip,gate,joint=R['dev_best_av'][-1];totals=collections.defaultdict(collections.Counter);paired=collections.Counter();per=[]
for c,r in M.items():
 if r['split']!='test':continue
 tc=np.load(P/'joint_tc_private'/(c+'.npy'));feat=feature_events(B[c],tc,V[c],src);arms={'audio':decode(feat,0,0,gate,joint),'region_only':decode(feat,w,0,gate,joint),'tips_only':decode(feat,0,tip,gate,joint),'both':decode(feat,w,tip,gate,joint),'confidence_gate':decode(feat,w,tip,.65,joint),'no_joint':decode(feat,w,tip,gate,False)}
 for shift in [.3,2.,-2.]:arms[f'shift_{shift}']=decode(feature_events(B[c],tc,V[c],src,offset=shift),w,tip,gate,joint)
 for name,pr in arms.items():totals[name].update(match(pr,r['labels']))
 # identical event list/time and pitch => identical correspondence for AV vs audio
 a=arms['audio'];v=arms['both'];assert [(e['midi'],e['onset_us'])for e in a]==[(e['midi'],e['onset_us'])for e in v]
 refs=[(i/30,s,f,TUN[s-1]+f)for i,rr in r['labels']for s,f in rr];X=np.full((len(refs),len(a)+len(refs)),10000.);X[:,len(a):]=100.
 for i,(t,s,f,p)in enumerate(refs):
  for j,e in enumerate(a):
   d=abs(e['onset_us']/1e6-t)
   if d<=.10 and p==e['midi']:X[i,j]=d
 ii,jj=linear_sum_assignment(X);cp=collections.Counter()
 for i,j in zip(ii,jj):
  if j>=len(a)or X[i,j]>=100:continue
  _,s,f,_=refs[i];x=tuple(a[j]['position'])==(s,f);y=tuple(v[j]['position'])==(s,f);cp[('corrected'if y else 'regressed') if x!=y else ('both_correct'if x else 'both_wrong')]+=1
 paired.update(cp);per.append(dict(cp))
out={'metrics':{k:dict(v)for k,v in totals.items()},'paired':dict(paired),'per_clip':per};print(json.dumps(out,indent=2));(P/'joint_controls.json').write_text(json.dumps(out,indent=2))
