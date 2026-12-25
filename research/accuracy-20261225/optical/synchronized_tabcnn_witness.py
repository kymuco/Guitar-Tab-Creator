"""Audio-only numeric position evidence for author's chromatic drill videos."""
import pathlib,json,hashlib,subprocess,sys
import numpy as np,librosa,onnxruntime as ort
P=pathlib.Path(__file__).parent
def main(keys):
 model=P.parent/'av'/'tabcnn-gpfx.onnx'
 assert hashlib.sha256(model.read_bytes()).hexdigest()=='8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7'
 opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1;s=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider'])
 geom=json.load(open(P/'lanes.json'))
 for k in keys:
  y=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(P/geom[k]['file']),'-vn','-ac','1','-ar','22050','-f','f32le','pipe:1']),dtype='<f4').copy()
  C=np.abs(librosa.cqt(y,sr=22050,hop_length=512,n_bins=192,bins_per_octave=24,fmin=librosa.note_to_hz('C1')));z=librosa.amplitude_to_db(C,ref=np.max);z=(z-z.min())/(z.max()-z.min()+1e-9)
  x=np.lib.stride_tricks.sliding_window_view(np.pad(z,((0,0),(4,4))),9,axis=1).transpose(1,0,2)[...,None]
  pr=np.exp(np.concatenate([s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x[j:j+256],dtype=np.float32)})[0]for j in range(0,len(x),256)],axis=0))[:,::-1,:]
  np.savez_compressed(P/(k+'_tabcnn_private.npz'),times=np.arange(len(pr))*512/22050,probs=pr);print(k,len(pr),flush=True)
if __name__=='__main__':main(sys.argv[1:])
