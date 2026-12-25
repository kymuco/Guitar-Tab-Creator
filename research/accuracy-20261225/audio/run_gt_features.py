import sys,state_features_scaled as s
x=list(s.inputs());s.inputs=lambda:(a for a in x if a[0].startswith('gt_'))
{'bp':s.bp,'tc':s.tc}[sys.argv[1]]()
