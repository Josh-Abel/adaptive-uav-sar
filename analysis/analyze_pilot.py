"""Descriptive Phase 6 pilot analysis; never executes simulations."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEY = ['corruption_id','row','col','sensor_seed','strategy','epsilon_id']
PAIR = KEY[:4]
DEADLINES = (5000,10000,15000,20000)
BASE = ['S1','S2','S3','S4','S6']  # E0 aliases S5/S7 excluded from pooled rates.

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)

def unique_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse label/group duplication, never collapse distinct named policies."""
    require(frame.groupby(KEY,dropna=False).source_episode_id.nunique().le(1).all(), 'Conflicting physical aliases')
    return frame.drop_duplicates(KEY).copy()

def metrics(frame: pd.DataFrame) -> dict:
    """Equal weight per named condition; failed searches retain their denominator."""
    d = frame.distance_to_detection
    success = frame.success
    budget = frame.search_budget
    penalty = d.where(success,budget)
    return dict(n=len(frame), physical_ids=frame.source_episode_id.nunique(), failures=int((~success).sum()), success_rate=success.mean(), failure_rate=(~success).mean(), successful_mean=d[success].mean(), successful_median=d[success].median(), penalized_mean=penalty.mean(), auc=(1-penalty/budget).mean(), coverage=frame.coverage_fraction.mean(), **{f'detected_by_{t}':(success & d.le(t)).mean() for t in DEADLINES})

def summarize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows=[]
    for key,g in frame.groupby(columns,dropna=False):
        rows.append(dict(zip(columns,key if isinstance(key,tuple) else (key,)),**metrics(g)))
    return pd.DataFrame(rows)

def paired(left: pd.DataFrame,right: pd.DataFrame) -> pd.DataFrame:
    """Positive improvement favors right policy; reject incomplete matching."""
    cols=PAIR+['success','distance_to_detection','search_budget','source_episode_id']
    p=left[cols].merge(right[cols],on=PAIR,how='outer',suffixes=('_left','_right'),validate='one_to_one',indicator=True)
    require(p._merge.eq('both').all(),'Incomplete matched comparison')
    for side in ('left','right'):
        p['penalty_'+side]=p['distance_to_detection_'+side].where(p['success_'+side],p['search_budget_'+side])
    p['gain']=p.penalty_left-p.penalty_right
    p['success_gain']=p.success_right.astype(int)-p.success_left.astype(int)
    return p

def run(inputs: Path,exports: Path,out: Path) -> None:
    out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((exports/'export_summary.json').read_text())
    paths={n:exports/n for n in ['analysis_results.csv','episode_results.csv']}
    for n in ['belief_diagnostics.csv','region_history.csv']:
        paths['histories/'+n]=exports/'histories'/n
    for n,p in paths.items():
        require(hashlib.sha256(p.read_bytes()).hexdigest()==summary['file_sha256'][n],f'Checksum mismatch: {n}')
    a=pd.read_csv(paths['analysis_results.csv'],low_memory=False); e=pd.read_csv(paths['episode_results.csv'],low_memory=False)
    m=pd.read_csv(inputs/'manifest.csv'); t=pd.read_csv(inputs/'matched_targets.csv')
    require(a.request_id.is_unique and e.episode_id.is_unique and m.request_id.is_unique,'Duplicate primary IDs')
    pd.testing.assert_frame_equal(a[m.columns].sort_values('request_id').reset_index(drop=True),m.sort_values('request_id').reset_index(drop=True),check_dtype=False)
    require(a.result_available.all() and a.execution_status.eq('completed').all(),'Incomplete results')
    require(set(a.source_episode_id)==set(e.episode_id),'Physical inventory mismatch')
    require(a.distance_to_detection.notna().eq(a.success).all(),'Invalid detection distance')
    require(a.search_budget.eq(20000).all(),'Unexpected budget')
    require(a.sensor_seed.isin([1000,1001,1002]).all(),'Unexpected seed')
    require(len(a)==summary['completed_analysis_requests'] and len(e)==summary['completed_physical_episodes'],'Count mismatch')
    b=unique_conditions(a[a.group.eq('B')]); z=b[b.epsilon_id.eq('E0')]; base=z[z.strategy.isin(BASE)]
    require(set(map(tuple,b[['corruption_id','row','col']].drop_duplicates().values))==set(map(tuple,t[['corruption_id','row','col']].values)),'Target inventory mismatch')
    require(z.groupby(['corruption_id','row','col','strategy']).sensor_seed.nunique().eq(3).all() and len(z)==7*45*7*3,'Unbalanced baseline')
    # Verify all request outcomes against canonical physical outcomes.
    check=a.merge(e[['episode_id','success','distance_to_detection','failure_class']],left_on='source_episode_id',right_on='episode_id',suffixes=('','_physical'),validate='many_to_one')
    require(check.success.eq(check.success_physical).all() and check.failure_class.eq(check.failure_class_physical).all() and np.allclose(check.distance_to_detection,check.distance_to_detection_physical,equal_nan=True),'Outcome mismatch')
    def save(frame: pd.DataFrame,name: str)->None: frame.to_csv(out/name,index=False)
    save(pd.DataFrame([dict(group=g,requests=len(f),named_conditions=len(unique_conditions(f)),physical_ids=f.source_episode_id.nunique()) for g,f in a.groupby('group')]),'population_summary.csv')
    save(summarize(z,['strategy','corruption_id']),'strategy_summary.csv')
    save(summarize(z,['strategy']),'strategy_totals.csv')
    save(summarize(base,['corruption_id']),'corruption_summary.csv')
    family=base.copy(); family.loc[family.corruption_id.eq('C0'),'corruption_family']='uncorrupted_control'; save(summarize(family,['corruption_family']),'family_summary.csv')
    aa=a[a.group.eq('A') & a.epsilon_id.eq('E0')].drop_duplicates(KEY+['requested_label'])
    save(summarize(aa,['requested_label','strategy']),'scenario_summary.csv')
    save(t.groupby(['corruption_id','eligibility_labels'],dropna=False).size().rename('n').reset_index(),'target_balance.csv')
    save(b[['corruption_id','corruption_family','alpha','map_total_variation','map_jensen_shannon_divergence_bits','map_lost_reference_mass']].drop_duplicates(),'map_summary.csv')
    comparisons=[]
    for l,r in [('S2','S3'),('S1','S3'),('S4','S3'),('S6','S3')]:
        p=paired(z[z.strategy.eq(l)],z[z.strategy.eq(r)])
        for c,g in list(p.groupby('corruption_id'))+[('ALL',p)]:
            comparisons.append(dict(left=l,right=r,corruption_id=c,n=len(g),mean_gain=g.gain.mean(),success_gain=g.success_gain.mean(),right_only=int(g.success_gain.eq(1).sum()),left_only=int(g.success_gain.eq(-1).sum()),right_better=int(g.gain.gt(1e-8).sum()),left_better=int(g.gain.lt(-1e-8).sum()),ties=int(g.gain.abs().le(1e-8).sum())))
    pc=pd.DataFrame(comparisons);save(pc,'paired_comparisons.csv')
    c=unique_conditions(a[a.group.eq('C')]); f=c[c.strategy.isin(['S5','S7'])].copy()
    f['support']=np.where(f.corrupted_region_mass.eq(0),'zero_region',np.where(f.corrupted_probability.eq(0),'zero_cell','positive'))
    # Common four-level cohort avoids changing target mix across epsilon.
    common=f.groupby(PAIR+['strategy']).epsilon_id.transform('nunique').eq(4)
    ff=f[common]; save(summarize(ff,['support','strategy','epsilon_id']),'floor_summary.csv')
    save(summarize(f,['support','strategy','epsilon_id']),'floor_all_available.csv')
    floor_pairs=[]
    for (support,s,eps),g in f.groupby(['support','strategy','epsilon_id']):
        ref=f[(f.support==support)&(f.strategy==s)&(f.epsilon_id=='E0')].merge(g[PAIR],on=PAIR,validate='one_to_one')
        p=paired(ref,g); floor_pairs.append(dict(support=support,strategy=s,epsilon_id=eps,n=len(p),mean_gain=p.gain.mean(),success_gain=p.success_gain.mean()))
    save(pd.DataFrame(floor_pairs),'floor_paired.csv')
    failure=base.groupby(['strategy','corruption_id','failure_class']).size().rename('count').reset_index(); failure['rate']=failure['count']/failure.groupby(['strategy','corruption_id'])['count'].transform('sum');save(failure,'failure_summary.csv')
    save(e.groupby('failure_class').size().rename('count').reset_index(),'physical_failures.csv')
    save(z[~z.success][KEY+['source_episode_id','failure_class','first_target_region_entry_distance','first_target_cell_observation_distance','target_cell_observation_count']],'failed_baseline_conditions.csv')
    plots=out/'plots';plots.mkdir()
    def finish(name: str)->None: plt.tight_layout();plt.savefig(plots/name,dpi=160);plt.close()
    mat=z.groupby(['strategy','corruption_id']).success.mean().unstack();plt.figure(figsize=(8,4));plt.imshow(mat,vmin=0.75,vmax=1);plt.colorbar(label='Detection fraction');plt.xticks(range(7),mat.columns);plt.yticks(range(7),mat.index)
    for i in range(7):
        for j in range(7):plt.text(j,i,f'{mat.iloc[i,j]:.0%}',ha='center',va='center',fontsize=9)
    plt.title('Group B, E0');finish('success_heatmap.png')
    for s,g in base.groupby('strategy'):
        d=np.sort(g.distance_to_detection.dropna());plt.step(np.r_[0,d,20000],np.r_[0,np.arange(1,len(d)+1)/len(g),len(d)/len(g)],where='post',label=s)
    plt.xlabel('Distance (cell units)');plt.ylabel('Cumulative detection fraction');plt.legend();finish('detection_curves.png')
    q=pc[(pc.left=='S2')&(pc.right=='S3')&(pc.corruption_id!='ALL')];plt.bar(q.corruption_id,q.mean_gain);plt.axhline(0,color='black');plt.ylabel('S2 minus S3 penalized distance');finish('paired_gain.png')
    for (support,s),g in summarize(ff,['support','strategy','epsilon_id']).groupby(['support','strategy']):plt.plot(g.epsilon_id,g.success_rate,marker='o',label=f'{support} {s}')
    plt.ylabel('Detection fraction');plt.legend(fontsize=7);finish('floor_sensitivity.png')
    tab=base.groupby(['strategy','failure_class']).size().unstack(fill_value=0).drop(columns='success').reindex(BASE,fill_value=0);(tab/945).plot.bar(stacked=True);plt.ylabel('Failure fraction');finish('failure_rates.png')
    # Choose one failed and one successful S3 case with the same map/target if available.
    h=pd.read_csv(paths['histories/belief_diagnostics.csv']);rh=pd.read_csv(paths['histories/region_history.csv']);require(set(h.episode_id)==set(e.episode_id) and set(rh.episode_id).issubset(set(e.episode_id)),'History inventory mismatch')
    s3=z[z.strategy.eq('S3')]; fail=s3[~s3.success].sort_values(PAIR).iloc[0]; same=s3[(s3.corruption_id==fail.corruption_id)&(s3.row==fail.row)&(s3.col==fail.col)&s3.success]; ok=(same if len(same) else s3[s3.success]).sort_values(PAIR).iloc[0]
    examples=pd.DataFrame([fail,ok]);save(examples,'belief_examples.csv')
    for _,r in examples.iterrows():
        g=h[h.episode_id.eq(r.source_episode_id)&h.belief_is_operational].sort_values('ordinal');plt.step(g.total_distance,g.target_region_rank,where='post',label=f'{r.corruption_id} ({r.row},{r.col}) seed {r.sensor_seed} success={r.success}')
    plt.gca().invert_yaxis();plt.xlabel('Distance');plt.ylabel('Target region rank');plt.legend(fontsize=7);finish('belief_examples.png')
    (out/'analysis_summary.json').write_text(json.dumps(dict(experiment_id=summary['experiment_id'],requests=len(a),named_conditions=len(unique_conditions(a)),physical=len(e),baseline_named=len(z),pooled_baseline_named=len(base),physical_failures=int((~e.success).sum()),notes='Descriptive only; pooled corruption rates exclude E0 aliases S5/S7. Floor curves use common four-level cohort. No simulations.'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--exports',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();run(args.inputs,args.exports,args.output)
