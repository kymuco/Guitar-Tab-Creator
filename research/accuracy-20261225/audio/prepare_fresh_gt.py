import pathlib,json,sys,shutil
import state_features_scaled as s
P=pathlib.Path(__file__).parent;M=json.load(open(P.parent/'idmt/fresh_gt_manifest.json'));s.D=P/'fresh_gt_features';s.D.mkdir(exist_ok=True);s.inputs=lambda:((f'gt_{n}',P.parent/'chords/attack_data'/(n+'.wav'),'fresh')for n in M)
{'bp':s.bp,'tc':s.tc}[sys.argv[1]]()
for f in s.D.glob('*_bp.npz' if sys.argv[1]=='bp'else'*_tc.npy'):shutil.copy2(f,P/'state_features_full'/f.name)
