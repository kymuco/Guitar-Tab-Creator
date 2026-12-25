"""Audio-conditioned visual vibration spectra. Numerical features only."""
import numpy as np
PITCHES=np.arange(40,93)
TUN=np.array([40,45,50,55,59,64])
def alias_frequency(f,fs=240.):
 return abs((np.asarray(f,dtype=float)+fs/2)%fs-fs/2)

def alias_masks(pitches,hz,n,fs=240.):
 """Expected folded fundamental and two harmonics, ignoring near-DC aliases.
 The Gaussian band is deliberately no narrower than the true window resolution;
 zero-padding does not create additional frequency information."""
 f=440*2**((np.asarray(pitches)-69)/12)
 sigma=max(2.5,fs/n*.5);z=np.zeros((len(f),len(hz)),float)
 for h,w in [(1,.6),(2,.25),(3,.15)]:
  a=alias_frequency(h*f,fs);ok=a>=8.
  q=np.exp(-.5*((hz[None,:]-a[:,None])/sigma)**2)
  q[:,hz<8]=0;q*=ok[:,None];q=q/np.maximum(q.sum(axis=1,keepdims=True),1e-12)
  z+=w*q
 return z/np.maximum(z.sum(axis=1,keepdims=True),1e-12)

def score_spectra(power,background,masks,cal,hz):
 """Return bounded per-window per-lane per-pitch evidence. Quiet calibration is
 per recording only, no test notes or string labels. Frequencies and weights
 originate in physical audio candidates. Three prespecified score families."""
 p=np.maximum(power,0.);bg=np.maximum(background,0.)
 target=p@masks.T;back=bg@masks.T
 q=np.median(target[cal],axis=0);qb=np.median(back[cal],axis=0)
 floor=max(1e-11,float(np.median(q))*.05);bfloor=max(1e-11,float(np.median(qb))*.05)
 sr=target/(q[None]+floor);br=back/(qb[None]+bfloor)
 sn=np.clip(np.log1p(np.maximum(sr-1,0))/np.log(25),0,1)
 bsn=np.clip(np.log1p(np.maximum(br-1,0))/np.log(25),0,1)
 avg=p[...,hz>=8].mean(axis=-1,keepdims=True)
 specificity=np.clip(target/(avg+floor)/3,0,1)
 joint=sn*specificity
 reject=np.maximum(joint-.5*bsn,0)
 # Unconditioned amplitude control: all pitch hypotheses on a string receive
 # the same evidence (matched masks are deliberately not used).
 base=np.median(avg[cal],axis=0);am=np.clip(np.log1p(np.maximum(avg/(base+floor)-1,0))/np.log(25),0,1)
 amplitude=np.broadcast_to(am,sn.shape).copy()
 return {'snr':sn.astype(np.float32),'joint':joint.astype(np.float32),'reject':reject.astype(np.float32),'unconditioned':amplitude.astype(np.float32)}
