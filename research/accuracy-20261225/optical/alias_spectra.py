"""Numerical vibration spectra from real silent images of author chromatic exercises.
No sound synthesis, playback or score output. Source camera is instrument-mounted.
Alias candidates in later inference come from actual audio model, not reference.
"""
import numpy as np,json,pathlib,sys
from scipy.ndimage import uniform_filter1d
from vibration_features import decode_patches,local_delta
P=pathlib.Path(__file__).parent
FPS=240
def alias_frequency(f,fs=FPS):
 return abs((np.asarray(f,dtype=float)+fs/2)%fs-fs/2)
def spectra(signal,centers,length,nfft=128):
 """Mean power over transverse measurements; do not average complex phase
 across points because physical string modes may be out of phase."""
 h=np.hanning(length).astype(np.float32);out=[];coh=[]
 offs=np.arange(length)-length//2
 for i in range(0,len(centers),24):
  C=centers[i:i+24];x=signal[C[:,None]+offs[None,:]] # windows,time,strings,samples
  x=x-x.mean(axis=1,keepdims=True);x=x*h[None,:,None,None]
  X=np.fft.rfft(x,n=nfft,axis=1);pow=np.abs(X)**2
  out.append(pow.mean(axis=3).transpose(0,2,1).astype(np.float32))
  coh.append((np.abs(X.mean(axis=3))**2).transpose(0,2,1).astype(np.float32))
 return np.concatenate(out),np.concatenate(coh)
def main(key):
 geom=json.load(open(P/'lanes.json'))[key];p=decode_patches(P/geom['file'],geom);print('decoded',key,len(p),flush=True)
 d=local_delta(p);del p
 # Exact same prior feature as previous experiment, not retuned.
 for rate in [240]:
  ids=np.arange(12,len(d['relative_shift'])-12+1,6)
  amp=uniform_filter1d(np.abs(d['relative_shift']).mean(axis=2),24,axis=0,mode='nearest')[ids]
  old=uniform_filter1d(d['center_abs'].mean(axis=2),24,axis=0,mode='nearest')[ids]
  np.savez_compressed(P/(key+'_alias_base_private.npz'),ids=ids,n_frames=len(d['relative_shift']),relative_shift_mean=amp,center_abs_mean=old)
  for n in [24,48]:
   # Keep exactly the old window grid, excluding unavailable boundary windows only.
   ii=ids[(ids>=n//2)&(ids<=len(d['relative_shift'])-(n-n//2))]
   a={}
   for name in ['center_shift','relative_shift','local_shift','signed_local','background_shift']:
    x,y=spectra(d[name][:,:,::2],ii,n);a[name]=x
    if name in ['relative_shift','signed_local']:a[name+'_coherent']=y
   np.savez_compressed(P/(key+f'_alias_{n}_private.npz'),ids=ii,hz=np.fft.rfftfreq(128,1/rate),**a)
   print('spectra',key,n,len(ii),flush=True)
if __name__=='__main__':main(sys.argv[1])
