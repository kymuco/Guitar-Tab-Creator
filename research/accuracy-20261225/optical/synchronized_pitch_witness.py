"""Analyze embedded audio of author's chromatic-scale exercise only, numerically.
Do not save/replay audio, MIDI, individual pitch predictions, or musical excerpts."""
import subprocess,pathlib,json,hashlib,sys
import numpy as np
from benchmarks.basic_pitch_onnx import BasicPitchOnnx,frame_times
P=pathlib.Path(__file__).parent
KEYS=['acoustic_A','acoustic_E','acoustic_D','acoustic_G','acoustic_A2','electric_D','electric_E','electric_G']
def main():
 model=P.parent/'av'/'nmp.onnx';assert hashlib.sha256(model.read_bytes()).hexdigest()=='2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'; b=BasicPitchOnnx(model)
 geom=json.load(open(P/'lanes.json'));report={}
 for k in KEYS:
  try:
   path=P/geom[k]['file'];y=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vn','-ac','1','-ar','22050','-f','f32le','pipe:1']),dtype='<f4').copy()
   amp=float(np.max(np.abs(y)));rms=float(np.sqrt(np.mean(y*y)));r=b.infer(y)
   np.savez_compressed(P/(k+'_audio_private.npz'),times=frame_times(len(r['note'])),note=r['note'],onset=r['onset'])
   report[k]={'duration_s':len(y)/22050,'peak':amp,'rms':rms,'frames':len(r['note'])};print(k,report[k],flush=True)
  except Exception as e:report[k]={'error':repr(e)};print('ERROR',k,repr(e),flush=True)
 json.dump(report,open(P/'audio_witness_metadata.json','w'),indent=2)
if __name__=='__main__':main()
