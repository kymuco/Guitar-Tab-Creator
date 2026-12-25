"""Silent visual measurements of string strips. No soundtrack decoding.
All geometric calibration is from a quiet still, no target string is used.
Research features only; actual vibration/other-string labels not available."""
import numpy as np, json, pathlib,subprocess,sys
from scipy.ndimage import uniform_filter1d
P=pathlib.Path(__file__).parent
def decode_patches(path,geom):
 w,h=geom['width'],geom['height'];ys=np.rint(np.linspace(geom['y0'],geom['y1'],67)).astype(int);ay=np.array(geom['anchor_y']);ax=np.array(geom['anchor_x'])
 xs=np.array([np.rint(np.polyval(np.polyfit(ay,s,2),ys)).astype(int)for s in ax])
 xx=xs[:,:,None]+np.arange(-17,18)[None,None,:];yy=np.broadcast_to(ys[None,:,None],xx.shape)
 trans=geom.get('transpose',False);lw,lh=(h,w)if trans else (w,h)
 assert xx.min()>=0 and xx.max()<lw and yy.min()>=0 and yy.max()<lh
 cmd=['ffmpeg','-v','error','-threads','2','-i',str(path),'-an','-f','rawvideo','-pix_fmt','gray','-']
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE);patch=[]
 while True:
  b=proc.stdout.read(w*h)
  if not b:break
  if len(b)!=w*h:raise RuntimeError('partial frame')
  img=np.frombuffer(b,np.uint8).reshape(h,w);patch.append((img.T if trans else img)[yy,xx])
 assert proc.wait()==0
 return np.array(patch,np.uint8)
def local_delta(p):
 # frame-to-frame intensity and displacement estimates. A small translation
 # produces intensity difference proportional to its spatial gradient.
 p=p.astype(np.float32)
 d=np.diff(p,axis=0,prepend=p[:1]);g=np.gradient(p,axis=-1)
 g=(g+np.roll(g,1,axis=0))/2
 center=np.arange(13,22);side=np.r_[0:9,26:35]
 def shift(idx):
  D=d[...,idx];G=g[...,idx]
  D=D-D.mean(axis=-1,keepdims=True);G=G-G.mean(axis=-1,keepdims=True)
  denom=np.sum(G*G,axis=-1)
  return np.clip(-np.sum(D*G,axis=-1)/(denom+50),-5,5),denom
 cs,cw=shift(center);bs,bw=shift(side)
 # robust shared transverse motion estimate per frame across all strips.
 common=np.median(bs,axis=(1,2))[:,None,None]
 relative=cs-common
 local=cs-bs
 # signed average central change after subtracting local side intensity.
 signed=d[...,14:21].mean(axis=-1)-d[...,side].mean(axis=-1)
 center_abs=np.abs(d[...,14:21]).mean(axis=-1);side_abs=np.abs(d[...,side]).mean(axis=-1)
 return dict(center_abs=center_abs,side_abs=side_abs,local_abs=np.maximum(center_abs-side_abs,0),center_shift=cs,background_shift=bs,relative_shift=relative,local_shift=local,signed_local=signed,common=common[:,0,0],gradient_weight=cw)
def spec_windows(x,indices,n,rate):
 # x: time × string × positions. Overlap of 100 ms windows, window starts
 # constrained to actual recorded frames. No knowledge of pitch.
 X=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[indices-n//2]
 X=X-X.mean(axis=-1,keepdims=True);F=np.fft.rfft(X*np.hanning(n),axis=-1)
 hz=np.fft.rfftfreq(n,1/rate);k=(hz>=10)&(hz<=rate/2)
 pow=np.abs(F[...,k])**2
 avg=pow.mean(axis=2);maxp=avg.max(axis=-1);total=avg.sum(axis=-1)
 # phase coherence can be unreliable near vibration nodes, so separate.
 coherent=np.abs(F[...,k].mean(axis=2))**2
 cmax=coherent.max(axis=-1)
 return maxp,total,cmax,maxp/np.maximum(total,1e-9)
def features(p,fps,rate):
 step=fps//rate;assert fps%rate==0
 v=p[::step];n=round(.1*rate);m=round(.025*rate);m=max(1,m)
 ids=np.arange(n//2,len(v)-(n-n//2)+1,m);times=ids*step
 d=local_delta(v);out={}
 for k in ['center_abs','side_abs','local_abs','center_shift','relative_shift','local_shift','signed_local','background_shift']:
  a=np.abs(d[k]);out[k+'_mean']=uniform_filter1d(a.mean(axis=2),n,axis=0,mode='nearest')[ids]
  out[k+'_median']=uniform_filter1d(np.median(a,axis=2),n,axis=0,mode='nearest')[ids]
 for k in ['center_shift','relative_shift','local_shift','signed_local','background_shift']:
  a,b,c,z=spec_windows(d[k],ids,n,rate);out[k+'_peak']=a;out[k+'_power']=b;out[k+'_coherent']=c;out[k+'_concentration']=z
 # pattern comparator; suppress broadband motion and background contamination
 out['center_peak_excess']=np.maximum(out['center_shift_peak']-out['background_shift_peak'],0)
 out['center_power_excess']=np.maximum(out['center_shift_power']-out['background_shift_power'],0)
 out['relative_peak_excess']=np.maximum(out['relative_shift_peak']-out['background_shift_peak'],0)
 out['center_common_rejected']=np.maximum(out['center_abs_mean']-np.median(out['center_abs_mean'],axis=1)[:,None],0)
 return times,out
def main(key):
 cfg=json.load(open(P/'lanes.json'))[key];path=P/cfg['file'];p=decode_patches(path,cfg);print('DECODED',key,len(p),flush=True)
 # Persist only local (not delivery) numeric features and shape metadata
 for rate in ([240,120,60] if key=='acoustic_A' else [240]):
  ids,f=features(p,240,rate);np.savez_compressed(P/(key+f'_{rate}_private.npz'),ids=ids,n_frames=len(p),**f);print('FEATURES',key,rate,len(ids),len(f),flush=True)
if __name__=='__main__':main(sys.argv[1])
