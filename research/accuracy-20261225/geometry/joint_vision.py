import json,pathlib,numpy as np,cv2,mediapipe as mp
from region_video import Tracker,region,map_points,TIPS,X20
P=pathlib.Path(__file__).parent
manifest=json.loads((P/'joint_manifest_private.json').read_text());out={}
opts=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(P.parent/'user_guitar/hand_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2)
with mp.tasks.vision.HandLandmarker.create_from_options(opts) as model:
 for c,r in manifest.items():
  co=cv2.VideoCapture(str(P/'joint_videos'/(c+'.mp4')));fps=co.get(cv2.CAP_PROP_FPS);tr=None;obs=[];i=-1
  while True:
   ok,bgr=co.read();i+=1
   if not ok:break
   if i<r['i0']:continue
   bgr=cv2.resize(bgr,(640,360));g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
   if i==r['i0']:q=np.float32(r['quad']);tr=Tracker(g,q)
   else:q=tr.step(g)
   if q is None or i%3:continue
   lm=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))))
   hands=[np.array([[p.x*640,p.y*360] for p in h]) for h in lm.hand_landmarks];reg=region(hands,q)
   if reg is None:continue
   # use same hand selection as region estimator, store only mapped tips, not raw images
   ranked=[]
   for h in hands:
    tips=map_points(h,q)[TIPS];x,y=tips[:,0],tips[:,1];w=17.75+(23.5-17.75)*np.clip(x/X20,0,1);d=np.hypot(np.maximum(np.maximum(-x,x-X20),0),np.maximum(abs(y)-w,0));good=d<25
    if good.sum()>=2:ranked.append((int(good.sum()),-float(np.median(d)),tips))
   tips=max(ranked,key=lambda x:x[:2])[2]
   obs.append([i/fps,reg,tips.tolist()])
  co.release();out[c]=obs;print('vision',len(out),len(obs),flush=True)
(P/'joint_vision_private.json').write_text(json.dumps(out))
