import pathlib,json,sys
import state_features_scaled as s
P=pathlib.Path(__file__).parent;M=json.load(open(P.parent/'reselect_manifest.json'));names=M['dev']+M['test'];s.inputs=lambda:((f'gt_{n}',P.parent/'chords/attack_data'/(n+'.wav'),'research')for n in names)
{'bp':s.bp,'tc':s.tc}[sys.argv[1]]()
