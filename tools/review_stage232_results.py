"""Recompute cached diagnostic tables, additive gains, calibration and bias tests."""
import argparse
import json
from pathlib import Path
import sys
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage232_gain_diagnostic as run
from review_stage230_results import parse
from review_stage224_results import compare,digest


def review(path):
    raw,d,p,t=parse(path,'stage232')
    assert d['schema']==p['schema']==run.SCHEMA and d['status']=='REVIEW_CACHED_GAIN_DIAGNOSTIC' and d['plan_fingerprint']==p['fingerprint']
    assert d['cases']==644 and d['probe_reconstruction_passed'] and d['target_parameters_exact'] and set(t)==set(run.TABLES)
    assert p['design']==dict(primary='held_full_prediction_bias',calibration_quantiles=[.25,.5,.75],z_tail=3,closed_form_tolerance=1e-12,new_training=0)
    code=dict(exact=[],lf_only=[],different=[])
    for n,h in p['code_sha256'].items():
        b=(REPO/n).read_bytes();cat='exact' if digest(b)==h else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==h else 'different');code[cat].append(n)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    parents={}
    for cohort in ('dev','uav123'):
        for stage in (230,231):
            source_path=run.prior.BUNDLES[cohort] if stage==230 else run.BUNDLES[cohort]
            _,dd,pp,tt=parse(source_path,f'stage{stage}');key=f'{stage}_{cohort}';parents[key]=(dd,pp,tt)
            assert p['sources'][key]==dd['fingerprint']
    dev=parents['231_dev'][1];uav=parents['231_uav123'][1]
    assert uav['probe_source']==parents['231_dev'][0]['fingerprint']
    expected=set();byseq={}
    for phase in ('fit','held','uav123'):
        entries=dev['entries'] if phase!='uav123' else uav['entries']
        for fold in dev['folds']:
            ee=[e for e in entries if phase=='uav123' or e['group'] in fold[phase]]
            for e in ee:
                byseq[phase,e['sequence']]=e
                for s in run.prior.source.SEEDS:expected.add((phase,e['sequence'],e['group'],fold['fold'],s))
    identity=('phase','sequence','group','model_fold','seed')
    key=lambda r:tuple(r[k] for k in identity)
    assert len(expected)==644
    cases=t['case_metrics'];assert len(cases)==644 and {key(r) for r in cases}==expected
    replay=t['source_replay'];assert len(replay)==644 and {key(r) for r in replay}==expected
    assert all(r['probe_actions_exact'] and r['source231_auc_reproduced']==(r['phase']!='fit') for r in replay)
    for r in cases:
        e=byseq[r['phase'],r['sequence']];n=e['tracked_frames'] if r['phase']!='uav123' else len(e['frames'])-1
        assert r['frames']==r['valid_frames']==n
        assert r['oracle_auc']+1e-10>=max(r['native_auc'],r['half_auc'],r['full_auc'])
        if r['phase']=='fit':continue
        tt=parents['231_dev' if r['phase']=='held' else '231_uav123'][2]['seed_video']
        for a in ('native','half','full','probe','oracle','fit_best'):
            f,s=(-1,0) if a=='native' else (r['model_fold'],r['seed'])
            rr=next(v for v in tt if (v['sequence'],v['arm'],v['model_fold'],v['seed'])==(r['sequence'],a,f,s))
            assert abs(rr['auc']-r[a+'_auc'])<=1e-10
            if a in ('probe','oracle'):assert abs(rr['trigger_fraction']-r[a+'_trigger'])<1e-12
    recon=t['probe_reconstruction'];assert len(recon)==4 and {(r['model_fold'],r['seed']) for r in recon}=={(f,s) for f in (0,1) for s in run.prior.source.SEEDS}
    for r in recon:
        fold=next(f for f in dev['folds'] if f['fold']==r['model_fold'])
        assert r['fit_groups'].split('|')==fold['fit'] and r['held_groups'].split('|')==fold['held'] and 0<=r['closed_form_max_abs_error']<=1e-12 and r['target_parameters_exact']
        for cohort,col in [('dev','probe_sha256'),('uav123','target_probe_sha256')]:
            rr=next(v for v in parents['231_'+cohort][2]['probe_scope'] if (v['model_fold'],v['seed'])==(r['model_fold'],r['seed']))
            assert r[col]==rr['state_sha256'] and r['fit_frames']==rr['fit_frames']
        for col in ('half_edges','full_edges'):
            edges=list(map(float,r[col].split('|')));assert len(edges)==3 and edges==sorted(edges)
    errors=t['gain_errors'];assert len(errors)==1288 and {(key(r),r['target']) for r in errors}=={(k,a) for k in expected for a in run.c.TARGETS}
    for r in errors:
        assert abs(r['bias']-(r['predicted_gain']-r['actual_gain']))<1e-12 and r['mse']+1e-12>=r['bias']**2
        assert abs(r['pred_positive']-r['true_positive']-r['false_positive'])<1e-12
        assert abs(r['actual_positive']-r['true_positive']-r['missed_positive'])<1e-12
    gsrc,gsum=run.c.aggregate(errors,('target',),run.c.ERROR_KEYS)
    osrc,osum=run.c.aggregate(t['oracle_decomposition'],('partition','stratum'),run.c.ORACLE_KEYS)
    _,fsum=run.c.aggregate(t['feature_shift'],('feature',),run.c.FEATURE_KEYS)
    _,csum=run.c.aggregate(t['calibration'],('target','bin'),run.c.CALIB_KEYS)
    for r in csum:
        for a,b in (('conditional_actual_gain','actual_contribution'),('conditional_predicted_gain','predicted_contribution'),('conditional_bias','bias_contribution')):
            r[a]=r[b]/r['frame_fraction'] if r['frame_fraction'] else ''
    err={n:compare(v,t[n],ks) for n,v,ks in (
        ('gain_error_source',gsrc,('phase','target','group')),('gain_error_summary',gsum,('phase','target')),
        ('oracle_source',osrc,('phase','partition','stratum','group')),('oracle_summary',osum,('phase','partition','stratum')),
        ('feature_summary',fsum,('phase','feature')),('calibration_summary',csum,('phase','target','bin')))}
    case_index={key(r):r for r in cases};gain_index={(key(r),r['target']):r for r in errors}
    assert len(t['oracle_decomposition'])==4508 and len(t['calibration'])==5152 and len(t['feature_shift'])==2576
    for k,r in case_index.items():
        for partition in ('native_quality','oracle_action'):
            rr=[v for v in t['oracle_decomposition'] if key(v)==k and v['partition']==partition]
            assert len(rr)==(4 if partition=='native_quality' else 3)
            assert abs(sum(v['frame_fraction'] for v in rr)-1)<1e-12
            assert abs(sum(v['gain_over_full_auc'] for v in rr)-(r['oracle_auc']-r['full_auc']))<1e-10
            assert abs(sum(v['gain_over_native_auc'] for v in rr)-(r['oracle_auc']-r['native_auc']))<1e-10
        for target in run.c.TARGETS:
            rr=[v for v in t['calibration'] if key(v)==k and v['target']==target];gg=gain_index[k,target]
            assert len(rr)==4 and {v['bin'] for v in rr}==set(range(4)) and abs(sum(v['frame_fraction'] for v in rr)-1)<1e-12
            for a,b in [('actual_contribution','actual_gain'),('predicted_contribution','predicted_gain'),('bias_contribution','bias')]:assert abs(sum(v[a] for v in rr)-gg[b])<1e-12
    pairs=[]
    for phase in run.c.PHASES:
        for target in run.c.TARGETS:
            rr=[r for r in gsrc if r['phase']==phase and r['target']==target]
            pairs.append(dict(contrast='prediction_bias_vs_zero',phase=phase,target=target,metric='bias',primary=(phase,target)==('held','full'),exploratory=phase=='uav123',**run.source.protocol.contrast([r['bias'] for r in rr])))
    for target in run.c.TARGETS:
        idx={(r['phase'],r['group']):r for r in gsrc if r['target']==target};groups=sorted({r['group'] for r in gsrc if r['phase']=='fit'})
        for metric in ('actual_gain','predicted_gain','bias'):
            pairs.append(dict(contrast='held_minus_fit',phase='dev_paired_source_different_adapter_fold',target=target,metric=metric,primary=False,exploratory=False,
                **run.source.protocol.contrast([idx['held',g][metric]-idx['fit',g][metric] for g in groups])))
    err['paired']=compare(pairs,t['paired'],('contrast','phase','target','metric'))
    primary=next(r for r in pairs if r['primary']);compare([primary],[d['primary']],('contrast','phase','target','metric'))
    assert d['held_full_optimism_nominal_ci']==(primary['ci_low']>0)
    ex=t['execution'];assert len(ex)==1
    for k,v in dict(analysis_cases=644,closed_form_reconstructions=4,new_predictors=0,new_adapter_updates=0,new_trajectories=0,new_image_reads=0,cpu_only=True,offline=True).items():assert ex[0][k]==v
    shares=[]
    for phase in run.c.PHASES:
        qual=[r for r in osum if r['phase']==phase and r['partition']=='native_quality'];act=[r for r in osum if r['phase']==phase and r['partition']=='oracle_action']
        full=sum(r['gain_over_full_auc'] for r in qual);native=sum(r['gain_over_native_auc'] for r in qual)
        good=next(r for r in qual if r['stratum']=='good_ge_05');protect=next(r for r in act if r['stratum']=='native')
        shares.append(dict(phase=phase,oracle_minus_full_auc=full,oracle_minus_native_auc=native,
            native_good_share_of_oracle_minus_full=good['gain_over_full_auc']/full,native_good_share_of_oracle_minus_native=good['gain_over_native_auc']/native,
            native_action_share_of_oracle_minus_full=protect['gain_over_full_auc']/full))
    return dict(date='2026-11-30',schema='stage232_review_v1',bundle_sha256=digest(raw),bundle_bytes=len(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        table_hashes_verified=15,code=code,protocol_design_sources_verified=True,row_counts={n:len(v) for n,v in t.items()},
        derived_max_abs_errors=err,case_partitions_additive=True,calibration_sums_reconcile=True,primary=primary,
        probe_reconstruction=t['probe_reconstruction'],gain_error_summary=gsum,oracle_summary=osum,oracle_shares=shares,
        calibration_summary=csum,feature_summary=fsum,paired=pairs,execution=ex,referenced_internal_files=len(d['artifact_sha256']),
        limitations=['Only TXT supplied. Actual feature/GT/parameter/action arrays not independently replayed; reconstruction/copy equality are server reports now bound to source hashes.',
            'GT strata are descriptive, not online eligibility or causal error types. Both benefit and damage can occur on native-good frames.',
            'Fit residual mean near zero follows the regression intercept. Paired fit/held same source uses different adapter folds; not a causal overfitting test.',
            'Repeated development data and exploratory UAV123; supporting intervals nominal; marginal feature shifts do not establish OOD detection.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.bundle);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('bundle_sha256','row_counts','derived_max_abs_errors','primary','oracle_shares','referenced_internal_files')},indent=2))


if __name__=='__main__':main()
