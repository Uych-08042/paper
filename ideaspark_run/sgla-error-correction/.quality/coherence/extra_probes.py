# Additional probes, preserving the primary raw results.
import json,math,runpy,contextlib,io
from pathlib import Path
p=Path(r'E:/Program Files/paper/paper/ideaspark_run/sgla-error-correction/.quality/coherence/raw_trace.json')
with contextlib.redirect_stdout(io.StringIO()):
    ns=runpy.run_path(str(p.parent/'trace.py'))
r=json.loads(p.read_text(encoding='utf-8'))
# Empty candidate rectangle: original softmax weights remain .7311/.2689.
q0=math.exp(1)/(math.exp(1)+1)
global_total=.1+.09+.81*q0
r['empty_renormalization_dual_reading']={'global_density_renorm':{'beta_weight':.1/global_total,'q_surviving_weight':.81*q0/global_total},'renorm_q_within_group':{'beta_weight':.1,'q_surviving_weight':.81},'both_normalized':True,'reading':'global total matches primary trace mixture(); within-group variant is alternative reading only'}
r['tied_control']={'scores':[0,0],'permutation_changes_q':False,'derivation':'softmax of tied scores remains (1/2,1/2); swapping association changes no density','auc_no_op_if_all_other_inputs_fixed':True}
thin,_=ns['mixture']([ns['low'],ns['high']],[math.log(.000001/.999999),0],ns['frame'],alpha=1,beta=.001)
r['finite_resolution_probe']={'N':12,'beta':.001,'alpha':1,'q_low':.000001,'low_marginal_mass':.001+.999*.000001,'first_midpoint':.5/12,'low_grid_sites':ns['summary'](thin)['counts']['low'],'classification':'parameter; increasing beta, or resolving lattice more finely, permits samples; no retention guarantee claimed'}
r['uniform_identity_probe']={'uniform_rect':[0,12,0,12],'F_inv_midpoint_first':ns['inv']([(1.,ns['frame'])],.5/12),'F_inv_midpoint_last':ns['inv']([(1.,ns['frame'])],11.5/12),'F_inv_F_roundtrip':ns['summary']([(1.,ns['frame'])])['roundtrip'],'classification':'forced algebraic check, no tracking evidence'}
p.write_text(json.dumps(r,indent=2),encoding='utf-8')
print(json.dumps({k:r[k] for k in ['empty_renormalization_dual_reading','tied_control','finite_resolution_probe','uniform_identity_probe']},indent=2))

