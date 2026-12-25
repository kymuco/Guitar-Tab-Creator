"""Downsample original image strips BEFORE motion measurement. No new audio.
Frame selection/box averaging are proxies, not a real 60fps camera."""
import pathlib,json,sys,numpy as np
from scipy.ndimage import uniform_filter1d
from vibration_features import decode_patches,local_delta
from alias_spectra import spectra
from alias_match_core import *
from alias_eval import remap,assign,summary,TARGET,OLD,FRESH
from collections import Counter
P=pathlib.Path(__file__).parent
CONFIGS=[(240,'sample',200),(240,'sample',100),(120,'sample',200),(120,'sample',100),(60,'sample',200),(60,'sample',100),(120,'box',200),(60,'box',200)]
def frames(p,rate,kind):
 step=240//rate
 if kind=='sample':return p[::step]
 return p[:len(p)//step*step].reshape(-1,step,*p.shape[1:]).mean(1,dtype=np.float32)
def features(key):
 geom=json.load(open(P/'lanes.json'))[key];p=decode_patches(P/geom['file'],geom)
 # exact previous timeline; only centers available under every config
 ids=np.arange(36,len(p)-36,24);data={'ids':ids}
 for rate,kind in dict.fromkeys((r,k) for r,k,n in CONFIGS):
  q=frames(p,rate,kind);d=local_delta(q);del q
  centers=ids//(240//rate);cal=ids<216
  if rate==240 and kind=='sample':
   a=uniform_filter1d(np.abs(d['relative_shift']).mean(axis=2),24,axis=0,mode='nearest')
   # original dense quiet grid, exactly as prior baseline
   ii=np.arange(12,len(a)-12+1,6);x=a[ii];quiet=x[ii<216]
   mu=np.median(quiet,0);rng=np.quantile(quiet,.9,axis=0)-mu
   z=(a-mu)/np.maximum(rng,max(1e-10,float(np.median(rng))*.15))
   data['old']=remap(key,np.clip((z[ids]-np.quantile(z[ii[ii<216]],.99,axis=0))/8.,0,1))
  for r,k,ms in CONFIGS:
   if (r,k)!=(rate,kind):continue
   n=round(rate*ms/1000)
   # dense quiet calibration with matching grid phase; only optical data.
   grid=np.arange(n//2,len(d['local_shift'])-(n-n//2)+1,max(1,round(rate*.025)))
   calgrid=grid[grid<.9*rate]
   c=np.unique(np.concatenate([centers,calgrid]))
   hz=np.fft.rfftfreq(128,1/rate)
   x,_=spectra(d['local_shift'][:,:,::2],c,n);bg,_=spectra(d['background_shift'][:,:,::2],c,n)
   mask=alias_masks(PITCHES,hz,n,fs=rate)
   s=score_spectra(x,bg,mask,c<.9*rate,hz)
   sel=np.searchsorted(c,centers)
   for metric in ['snr','unconditioned']:
    data[f'{rate}_{kind}_{ms}_{metric}']=remap(key,s[metric][sel])
  del d
  print('rate',key,rate,kind,flush=True)
 np.savez_compressed(P/(key+'_rates_private.npz'),**data)
def rows(key):
 v=np.load(P/(key+'_rates_private.npz'));a=np.load(P/(key+'_audio_private.npz'));b=np.load(P/(key+'_tabcnn_private.npz'))
 j=json.load(open(P/(key+'_intervals.json')));ref=json.load(open(P/'selected_scale_reference_frequencies_private.json'))[key]
 on=np.array(j['BBOnsets'])-1;off=np.array(j['BBOffsets'])-1;mid=np.rint(69+12*np.log2(np.array(ref)/440)).astype(int)
 out=[];old_all=v['old'];at=a['times'];bt=b['times'];an=a['note'];bp=b['probs']
 for i,t in enumerate(v['ids']):
  refi=np.flatnonzero((t>=on+24)&(t<=off-24));gap=bool(np.all((t<on-24)|(t>off+24)) and t>=240)
  if not len(refi) and not gap:continue
  ka=abs(at-t/240)<=.05;kb=abs(bt-t/240)<=.05
  if not ka.any() or not kb.any():continue
  p=an[ka].max(0);pred=[m for m in range(40,89)if p[m-21]>=.5]
  pr=bp[kb].max(0)[::-1,1:];old=np.zeros(6);old[:old_all.shape[1]]=old_all[i]
  truth=(TARGET[key],int(mid[refi[0]])) if len(refi)==1 else None
  out.append((i,dict(ref=truth,p=pred,pr=pr,old=old,gap=gap,segment=int(refi[0])if truth else None)))
 return out,v
def evaluate():
 qc=json.load(open(P/'alias_audio_qc.json'));out={'protocol':'All previously seen clips are repeated diagnostic, not fresh validation. Fixed previous weight2 and SNR; box average approximates exposure, not actual phone. Common window grid, fixed audio candidates.','clips':{},'metrics':{},'excluded':{}}
 conf=[f'{r}_{k}_{n}_{m}'for r,k,n in CONFIGS for m in ['snr','unconditioned']]
 for key in OLD+FRESH:
  if not qc[key]['qualified']:continue
  if not all((P/(key+s)).exists()for s in ['_rates_private.npz','_audio_private.npz','_tabcnn_private.npz']):out['excluded'][key]='missing inputs';continue
  rr,v=rows(key);stats={};segments={};cache={a:v[a] for a in conf}
  for arm in ['audio','old']+conf:
   c=Counter();seg={}
   for i,row in rr:
    f=None
    if arm in conf:
     x=cache[arm][i];f=np.zeros((6,len(PITCHES)));f[:len(x)]=x
    pred=assign(row,f,2 if f is not None else 0,2 if arm=='old' else 0);ref=row['ref'];hit=ref is not None and ref in pred
    c.update(windows=1,ref=int(ref is not None),pred=len(pred),tp=int(hit),gap=int(row['gap']),gap_positive=int(row['gap']and bool(pred)))
    if ref is not None:
     z=seg.setdefault(row['segment'],[0,0]);z[0]+=1;z[1]+=int(hit)
   stats[arm]=dict(c);segments[arm]={'segments':len(seg),'any':sum(k>0 for n,k in seg.values()),'majority':sum(k*2>=n for n,k in seg.values())}
  out['clips'][key]={'stats':stats,'segments':segments}
 for group,keys in [('all',OLD+FRESH),('previous_fresh',FRESH),('previous_dev',OLD)]:
  use=[out['clips'][k]for k in keys if k in out['clips']]
  out['metrics'][group]={arm:summary([x['stats'][arm]for x in use])for arm in ['audio','old']+conf}
 json.dump(out,open(P/'rate_stress_result.json','w'),indent=2)
 for g,xx in out['metrics'].items():print(g,{k:(v['tp'],v['ref'],round(v['f1'],3))for k,v in xx.items()})
if __name__=='__main__':
 if sys.argv[1]=='eval':evaluate()
 else:features(sys.argv[1])
