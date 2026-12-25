"""Real-frame coarse fret region. Board corners calibrated once per clip; compare to annotated corners separately. No tab labels in prediction. Open strings retained."""
import collections,json,tarfile,hashlib,pathlib,math
import numpy as np,cv2,mediapipe as mp
P=pathlib.Path(__file__).resolve().parent;S=np.array([640.,360.]);TIPS=np.array([8,12,16,20]);L=648.;X20=L*(1-2**(-20/12));Q=np.float32([[0,-17.75],[0,17.75],[X20,-23.5],[X20,23.5]])
cv2.setNumThreads(1)

def map_points(px,quad):
 H=cv2.getPerspectiveTransform(np.float32(quad),Q);return cv2.perspectiveTransform(np.float32(px)[None],H)[0]

def region(hands,quad):
 if quad is None:return None
 arr=[]
 for h in hands:
  m=map_points(h,quad);x=m[TIPS,0];y=m[TIPS,1];width=17.75+(23.5-17.75)*np.clip(x/X20,0,1);dist=np.hypot(np.maximum(np.maximum(-x,x-X20),0),np.maximum(abs(y)-width,0));good=dist<25
  if good.sum()<2:continue
  ff=-12*np.log2(np.maximum(1-np.clip(x[good],0,X20)/L,1e-5));arr.append((int(good.sum()),float(np.median(dist)),ff))
 if not arr:return None
 ff=max(arr,key=lambda v:(v[0],-v[1]))[2];return (int(np.floor(ff.min())),int(np.ceil(ff.max())))

def points(gray,q):
 mask=np.zeros(gray.shape,np.uint8);cv2.fillConvexPoly(mask,np.int32(q[[0,1,3,2]]),255)
 return cv2.goodFeaturesToTrack(gray,200,.005,3,mask=mask,blockSize=5)

class Tracker:
 def __init__(self,g,q):self.g=g;self.q=q.copy();self.pts=points(g,q);self.active=True
 def step(self,g):
  if not self.active:return None
  if self.pts is None or len(self.pts)<8:self.active=False;return None
  p=self.pts;n,s,_=cv2.calcOpticalFlowPyrLK(self.g,g,p,None,winSize=(21,21),maxLevel=3)
  if n is None:self.active=False;return None
  b,r,_=cv2.calcOpticalFlowPyrLK(g,self.g,n,None,winSize=(21,21),maxLevel=3)
  if b is None:self.active=False;return None
  good=(s.ravel()==1)&(r.ravel()==1)&(np.linalg.norm((p-b)[:,0],axis=1)<1.2)
  a=p[good,0];z=n[good,0]
  if len(a)<8:self.active=False;return None
  M,i=cv2.estimateAffinePartial2D(a,z,method=cv2.RANSAC,ransacReprojThreshold=2.)
  if M is None or i is None or i.sum()<8 or i.mean()<.55:self.active=False;return None
  inl=i.ravel().astype(bool);a=a[inl];z=z[inl];m=map_points(a,self.q);span=np.ptp(m[:,0]);scale=np.linalg.norm(M[:,0]);
  if span<.22*X20 or not .88<scale<1.14:self.active=False;return None
  self.q=cv2.transform(self.q[None].astype(np.float32),M)[0];self.g=g;self.pts=z[:,None].astype(np.float32)
  # Conservative replenishment only after a verified transform. Can drift; compare with annotation in audit.
  if len(self.pts)<45:
   new=points(g,self.q)
   if new is not None:self.pts=new
  return self.q.copy()

def run():
 tar=P/'GuiFiR.tar';assert hashlib.file_digest(open(tar,'rb'),'sha256').hexdigest()=='fb41df99e239a2aaa4a2f1cb1ff00083494c6702c5289d40827e2f60ebc1ff59'
 stats=collections.defaultdict(collections.Counter);errs=[];eligible=0;groups=[]
 with tarfile.open(tar) as t:
  row=[json.loads(l) for l in t.extractfile('GuiFiR/annotations/guifir_test_coco_anno_box.jsonl')]
  by=collections.defaultdict(list)
  for r in row:by[r['filename'].split('/')[0]].append(r)
  opts=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(P.parent/'user_guitar/hand_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2)
  with mp.tasks.vision.HandLandmarker.create_from_options(opts) as model:
   for clip,rr in sorted(by.items()):
    if {r['frame_capo'] for r in rr}!={0}:continue
    assert '/' not in clip and '\\' not in clip
    p=P/'clip.mp4';p.write_bytes(t.extractfile('GuiFiR/raw_clips/'+clip+'.mp4').read());co=cv2.VideoCapture(str(p));fps=co.get(cv2.CAP_PROP_FPS)
    if not 29.8<=fps<=30.2:co.release();continue
    lookup={int(r['filename'].rsplit('_',1)[1].split('.')[0])-1:r for r in rr};lookup={i:r for i,r in lookup.items() if i>=0};i0=min(lookup);last=max(lookup);tr=None;n=0
    for i in range(last+1):
     ok,bgr=co.read()
     if not ok:break
     if i<i0:continue
     bgr=cv2.resize(bgr,(640,360));g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
     if i==i0:
      q=np.float32([lookup[i]['frame_gt_pose'][k] for k in ['rt','rb','lt','lb']]);tr=Tracker(g,q);continue # no scoring on calibration frame
     qt=tr.step(g)
     if i not in lookup:continue
     r=lookup[i];fs=[f for f in r['frame_tab'] if f!=20]
     if not fs:continue
     q=np.float32([r['frame_gt_pose'][k] for k in ['rt','rb','lt','lb']]);l=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))));hands=[np.array([[p.x*640,p.y*360] for p in h]) for h in l.hand_landmarks];eligible+=1;n+=1
     if qt is not None:errs.append(float(np.mean(np.linalg.norm(qt-q,axis=1))))
     for method,board in [('annotated_board',q),('tracked_board',qt)]:
      reg=region(hands,board);s=stats[method];s['n']+=1;s['available']+=reg is not None
      for m in [0,1,2,3]:
       cand=set(range(23)) if reg is None else {0}|set(range(max(1,reg[0]-m),min(22,reg[1]+m)+1))
       s[f'm{m}_all_covered']+=all(f in cand for f in fs);s[f'm{m}_total_frets']+=len(cand)
       if reg is not None:s[f'm{m}_observed_covered']+=all(f in cand for f in fs)
     
    co.release();groups.append(n);print('clip',len(groups),n,'total',eligible,'available',stats['tracked_board']['available'],flush=True)
 out={'groups':groups,'eligible':eligible,'metrics':{m:dict(s) for m,s in stats.items()},'tracked_corner_mean_error_px':{'n':len(errs),'median':float(np.median(errs)) if errs else None,'p95':float(np.percentile(errs,95)) if errs else None}}
 (P/'region_video_result.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':run()
