import pathlib,json,sys,subprocess,numpy as np,hashlib
P=pathlib.Path(__file__).parent;sys.path[:0]=[str(P/'upstream'),str(P/'upstream/src')];D=P/'state_features_full';D.mkdir(exist_ok=True)
def wave(p):return np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-t','45','-ac','1','-ar','22050','-f','f32le','pipe:1']),dtype='<f4').copy()
def inputs():
 for c,r in json.loads((P.parent/'guitarset/state_manifest.json').read_text()).items():yield 'gs_'+c,P.parent/'guitarset/data'/(c+'.wav'),r['split']
 for c,r in json.loads((P.parent/'chords/attack_manifest.json').read_text()).items():yield 'gt_'+c,P.parent/'chords/attack_data'/(c+'.wav'),r
def bp():
 from benchmarks.basic_pitch_onnx import BasicPitchOnnx,note_candidates,PROFILES,frame_times
 b=BasicPitchOnnx(P/'nmp.onnx');out={}
 for c,p,spl in inputs():
  y=wave(p);dur=round(len(y)/22050*1e6);old=P/'state_features_full_incomplete'/(c+'_bp.npz')
  if old.exists() and int(np.load(old)['duration'])==dur:
   a0=np.load(old);a={k:a0[k] for k in ['note','onset']};print('CACHE',c,flush=True)
  else:a=b.infer(y)
  np.savez_compressed(D/(c+'_bp.npz'),note=a['note'],onset=a['onset'],times=frame_times(len(a['note'])),duration=dur);out[c]={k:[e for e in note_candidates(a,dur,v)if 40<=e['midi']<=86]for k,v in PROFILES.items()};print('BP',len(out),c,len(out[c]['short']),flush=True)
 (D/'events.json').write_text(json.dumps(out))
def tc():
 import librosa,onnxruntime as ort
 assert hashlib.sha256((P/'tabcnn-gpfx.onnx').read_bytes()).hexdigest()=='8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7';o=ort.SessionOptions();o.intra_op_num_threads=o.inter_op_num_threads=1;s=ort.InferenceSession(str(P/'tabcnn-gpfx.onnx'),sess_options=o,providers=['CPUExecutionProvider']);n=0
 for c,p,spl in inputs():
  y=wave(p);C=np.abs(librosa.cqt(y,sr=22050,hop_length=512,n_bins=192,bins_per_octave=24,fmin=librosa.note_to_hz('C1')));z=librosa.amplitude_to_db(C,ref=np.max);z=(z-z.min())/(z.max()-z.min()+1e-9);x=np.lib.stride_tricks.sliding_window_view(np.pad(z,((0,0),(4,4))),9,axis=1).transpose(1,0,2)[...,None];pr=np.exp(np.concatenate([s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x[i:i+256],dtype=np.float32)})[0]for i in range(0,len(x),256)],axis=0))[:,::-1,:];assert pr.shape==(len(x),6,21);np.save(D/(c+'_tc.npy'),pr);n+=1;print('TC',n,c,flush=True)
if __name__=='__main__':{'bp':bp,'tc':tc}[sys.argv[1]]()
