import pathlib,json,sys
import state_features_scaled as s
P=pathlib.Path(__file__).parent;M=json.load(open(P.parent/'reselect_manifest.json'));s.inputs=lambda:((f'gt_{n}',P.parent/'chords/attack_data'/(n+'.wav'),'research')for n in M['dev'])
# BP writes events.json; preserve the previous test cache and merge results.
if sys.argv[1]=='bp':
 f=s.D/'events.json';old=json.load(open(f));s.bp();new=json.load(open(f));f.write_text(json.dumps({**old,**new}))
else:s.tc()
