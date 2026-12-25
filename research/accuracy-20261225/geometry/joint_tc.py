import json,pathlib,numpy as np,subprocess,hashlib,librosa,onnxruntime as ort
P=pathlib.Path(__file__).parent
assert hashlib.sha256((P/'tabcnn-gpfx.onnx').read_bytes()).hexdigest()=='8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7'
o=ort.SessionOptions();o.intra_op_num_threads=o.inter_op_num_threads=1;s=ort.InferenceSession(str(P/'tabcnn-gpfx.onnx'),sess_options=o,providers=['CPUExecutionProvider']);out=P/'joint_tc_private';out.mkdir(exist_ok=True)
for c in json.loads((P/'joint_manifest_private.json').read_text()):
 y=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(P/'joint_videos'/(c+'.mp4')),'-ac','1','-ar','22050','-f','f32le','pipe:1']),dtype='<f4').copy()
 C=np.abs(librosa.cqt(y,sr=22050,hop_length=512,n_bins=192,bins_per_octave=24,fmin=librosa.note_to_hz('C1')));z=librosa.amplitude_to_db(C,ref=np.max);z=(z-z.min())/(z.max()-z.min()+1e-9);x=np.lib.stride_tricks.sliding_window_view(np.pad(z,((0,0),(4,4))),9,axis=1).transpose(1,0,2)[...,None];p=np.exp(np.concatenate([s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x[i:i+256],dtype=np.float32)})[0] for i in range(0,len(x),256)],axis=0))[:,::-1,:];assert p.shape==(len(x),6,21) and np.max(abs(p.sum(axis=-1)-1))<1e-4
 np.save(out/(c+'.npy'),p);print('TC',len(list(out.glob('*.npy'))),len(p),flush=True)
