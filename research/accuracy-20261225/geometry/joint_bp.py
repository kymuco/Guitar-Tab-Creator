import sys,pathlib,json,subprocess,numpy as np
P=pathlib.Path(__file__).parent;sys.path[:0]=[str(P/'upstream/src'),str(P/'upstream')]
from benchmarks.basic_pitch_onnx import BasicPitchOnnx,note_candidates,PROFILES
s=BasicPitchOnnx(P/'nmp.onnx');out={}
for c in json.loads((P/'joint_manifest_private.json').read_text()):
 y=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(P/'joint_videos'/(c+'.mp4')),'-ac','1','-ar','22050','-f','f32le','pipe:1']),dtype='<f4').copy();a=s.infer(y);dur=round(len(y)/22050*1e6)
 out[c]={'default':[e for e in note_candidates(a,dur,PROFILES['default']) if 40<=e['midi']<=84],'short':[e for e in note_candidates(a,dur,PROFILES['short']) if 40<=e['midi']<=84]};print('BP',len(out),len(out[c]['default']),len(out[c]['short']),flush=True)
(P/'joint_bp_private.json').write_text(json.dumps(out))
