import pathlib,json,sys
import state_features_scaled as s
P=pathlib.Path(__file__).parent;M=json.load(open(P.parent/'reselect_manifest.json'));T=json.load(open(P.parent/'pitch_first_transfer_manifest.json'));F=json.load(open(P.parent/'guard_transfer_manifest.json'))
s.inputs=lambda:((f'gt_{n}',P.parent/'chords/attack_data'/(n+'.wav'),'research')for n in M['dev']+M['test']+T['test']+F['test'])
{'bp':s.bp,'tc':s.tc}[sys.argv[1]]()
