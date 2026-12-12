"""Analyze the audited Phase 6 controlled experiment without replaying searches.

All inference is conditional on fixed selected maps and coordinates. Seed blocks
are shared across comparisons; coordinate resampling is a sensitivity exercise.
Run from the repository root; see CONTROLLED_ANALYSIS.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from .analyze_pilot import KEY, PAIR, BASE, DEADLINES, require, unique_conditions, paired
else:
    from analyze_pilot import KEY, PAIR, BASE, DEADLINES, require, unique_conditions, paired

COORD = ['row', 'col']
CONDITION = ['corruption_id', *COORD]
SEEDS = tuple(range(1000, 1030))
BUDGET = 20000
EPS = ['E0', 'E1', 'E2', 'E3']
STRATEGIES = [f'S{i}' for i in range(1, 8)]
FAILURES = ['region_coverage_failure', 'cell_coverage_failure', 'sensor_failure', 'abnormal_termination']
BOOTSTRAPS = 10000
BOOT_SEED = 613


def digest(path: Path) -> str:
    """Hash large files without allocating their entire contents."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def blocks(seeds: Iterable[int], repetitions: int = BOOTSTRAPS) -> np.ndarray:
    """One multinomial weight vector per resample of complete seed blocks."""
    n = len(tuple(seeds))
    return np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1/n), size=repetitions)


def interval(samples: np.ndarray) -> tuple[float, float]:
    """Pointwise percentile interval; missing replicates stay undefined."""
    samples = np.asarray(samples)
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return np.nan, np.nan
    return tuple(float(x) for x in np.quantile(valid, [.025, .975]))


def wilson(hits: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for one fixed target/map/policy condition."""
    if not n:
        return np.nan, np.nan
    z = 1.959963984540054
    p = hits/n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., center-half), min(1., center+half)


def seed_matrix(frame: pd.DataFrame, values: list[str], seeds: tuple[int, ...],
                condition: list[str] = CONDITION) -> np.ndarray:
    """Equal condition weighting, requiring exactly one row per condition/seed.

    Include strategy/epsilon in condition for intentionally policy-weighted pools.
    Reject missing or duplicate cells rather than silently changing the weights.
    """
    require(not frame.duplicated(condition+['sensor_seed']).any(), 'Duplicate condition/seed')
    counts = frame.groupby(condition, dropna=False).sensor_seed.nunique()
    require(len(counts)>0 and counts.eq(len(seeds)).all() and set(frame.sensor_seed)==set(seeds),
            'Unbalanced seed population')
    return frame.groupby('sensor_seed')[values].mean().reindex(seeds).to_numpy(float)


def stats(frame: pd.DataFrame, seeds: tuple[int, ...], weights: np.ndarray,
          condition: list[str] = CONDITION) -> dict:
    """Point estimates and seed-block intervals on a balanced named population."""
    f = frame.copy()
    f['penalty'] = f.distance_to_detection.where(f.success, f.search_budget)
    f['hit'] = f.success.astype(float)
    f['hit_distance'] = f.distance_to_detection.fillna(0.)
    f['auc'] = 1-f.penalty/f.search_budget
    for d in DEADLINES:
        f[f'detected_by_{d}'] = (f.success & f.distance_to_detection.le(d)).astype(float)
    for failure in FAILURES:
        f[failure] = f.failure_class.eq(failure).astype(float)
    cols = ['hit','penalty','auc',*[f'detected_by_{d}' for d in DEADLINES],*FAILURES]
    matrix = seed_matrix(f, cols+['hit_distance'], seeds, condition)
    sims = weights @ matrix / len(seeds)
    names = ['success_rate','penalized_mean','auc',*cols[3:]]
    result = dict(n=len(f), target_map_conditions=len(f[CONDITION].drop_duplicates()),
                  coordinates=len(f[COORD].drop_duplicates()), physical_ids=f.source_episode_id.nunique(),
                  seeds=len(seeds), failures=int((~f.success).sum()))
    for i,name in enumerate(names):
        result[name] = float(matrix[:,i].mean())
        result[name+'_lo'], result[name+'_hi'] = interval(sims[:,i])
    result['failure_rate'] = 1-result['success_rate']
    result['failure_rate_lo'] = 1-result['success_rate_hi']
    result['failure_rate_hi'] = 1-result['success_rate_lo']
    result['success_interval_degenerate'] = bool(np.isclose(result['success_rate_lo'],result['success_rate_hi'],rtol=0,atol=1e-12))
    result['successful_mean'] = f.loc[f.success,'distance_to_detection'].mean()
    result['successful_median'] = f.loc[f.success,'distance_to_detection'].median()
    ratio = np.divide(sims[:,-1],sims[:,0],out=np.full(len(sims),np.nan),where=sims[:,0]>0)
    result['successful_mean_lo'],result['successful_mean_hi'] = interval(ratio)
    result['successful_mean_valid_bootstraps'] = int(np.isfinite(ratio).sum())
    for col in ['coverage_fraction','transit_distance','sweep_distance','region_revisits','immediate_revisits',
                'unique_regions_completed','unique_valid_cells_observed','completed_sweeps']:
        result[col+'_mean'] = f[col].mean()
    return result


def grouped(frame: pd.DataFrame, keys: list[str], seeds: tuple[int, ...], weights: np.ndarray,
            condition: list[str] = CONDITION) -> pd.DataFrame:
    rows = []
    for key,g in frame.groupby(keys,dropna=False,sort=True):
        if not isinstance(key,tuple): key=(key,)
        rows.append(dict(zip(keys,key), **stats(g,seeds,weights,condition)))
    return pd.DataFrame(rows)


def crossed_interval(p: pd.DataFrame, seeds: tuple[int,...], weights: np.ndarray, value: str) -> tuple[float,float]:
    """Resample coordinates and seeds independently, keeping maps together.

    For balanced Group B, average maps within coordinate/seed first. This is
    composition sensitivity, not inference to a random real-world population.
    """
    counts = p.groupby(COORD+['sensor_seed']).corruption_id.nunique()
    require(counts.nunique()==1,'Crossed bootstrap requires a balanced map set')
    mat = p.groupby(COORD+['sensor_seed'])[value].mean().unstack('sensor_seed').reindex(columns=seeds)
    require(not mat.isna().any().any(),'Incomplete crossed design')
    n = len(mat)
    coords = np.random.default_rng(BOOT_SEED+1).multinomial(n,np.full(n,1/n),size=len(weights))
    values = np.einsum('bi,ij,bj->b',coords,mat.to_numpy(),weights,optimize=True)/(n*len(seeds))
    return interval(values)


def pair_stats(p: pd.DataFrame, seeds: tuple[int,...], weights: np.ndarray, crossed: bool=False) -> dict:
    """Positive gains favor the right-hand policy; retain matched ties."""
    mat = seed_matrix(p,['success_gain','gain'],seeds)
    boot = weights @ mat / len(seeds)
    r = dict(n=len(p), target_map_conditions=len(p[CONDITION].drop_duplicates()), seeds=len(seeds),
             left_physical_ids=p.source_episode_id_left.nunique(),right_physical_ids=p.source_episode_id_right.nunique(),
             identical_physical_pairs=int(p.source_episode_id_left.eq(p.source_episode_id_right).sum()),
             success_gain=mat[:,0].mean(),mean_gain=mat[:,1].mean(),
             right_only=int(p.success_gain.eq(1).sum()),left_only=int(p.success_gain.eq(-1).sum()),
             right_better=int(p.gain.gt(1e-8).sum()),left_better=int(p.gain.lt(-1e-8).sum()),ties=int(p.gain.abs().le(1e-8).sum()))
    for i,name in enumerate(['success_gain','mean_gain']):
        r[name+'_lo'],r[name+'_hi']=interval(boot[:,i])
        r[name+'_degenerate']=bool(np.isclose(r[name+'_lo'],r[name+'_hi'],rtol=0,atol=1e-12))
        if crossed:
            r[name+'_crossed_lo'],r[name+'_crossed_hi']=crossed_interval(p,seeds,weights,['success_gain','gain'][i])
    return r


def validate(inputs: Path, exports: Path, audit_path: Path) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame,dict,dict]:
    """Verify immutable audited CSVs and request/canonical identity before analysis."""
    audit, config, summary = map(read_json,[audit_path,inputs/'experiment_config.json',exports/'export_summary.json'])
    require(audit['status']=='passed' and summary['purpose']=='full_controlled','Not an audited controlled run')
    require(audit['experiment_id']==summary['experiment_id']==config['experiment_id'],'Experiment ID mismatch')
    require(audit['manifest_digest']==summary['manifest_digest'],'Manifest digest mismatch')
    require(audit['file_sha256']==summary['file_sha256'],'Audit/export checksum mismatch')
    require(tuple(config['sensor_seeds'])==SEEDS,'Unexpected seed schedule')
    expected=['analysis_results.csv','episode_results.csv','execution_status.csv','histories/belief_diagnostics.csv','histories/region_history.csv']
    for name in expected:
        require(digest(exports/name)==audit['file_sha256'][name],f'Checksum mismatch: {name}')
    for name in ['manifest.csv','matched_targets.csv']:
        require(digest(inputs/name)==config['file_sha256'][name],f'Input checksum mismatch: {name}')
    a=pd.read_csv(exports/expected[0],low_memory=False)
    e=pd.read_csv(exports/expected[1],low_memory=False)
    status=pd.read_csv(exports/expected[2],usecols=['episode_id','execution_status'])
    m=pd.read_csv(inputs/'manifest.csv',low_memory=False)
    t=pd.read_csv(inputs/'matched_targets.csv')
    require(a.request_id.is_unique and m.request_id.is_unique and e.episode_id.is_unique and status.episode_id.is_unique,'Duplicate primary ID')
    pd.testing.assert_frame_equal(a[m.columns].sort_values('request_id').reset_index(drop=True),m.sort_values('request_id').reset_index(drop=True),check_dtype=False)
    require(len(a)==audit['analysis_requests']==summary['completed_analysis_requests'] and len(e)==audit['physical_episodes']==summary['completed_physical_episodes'],'Count mismatch')
    require(a.result_available.eq(True).all() and a.execution_status.eq('completed').all() and status.execution_status.eq('completed').all(),'Incomplete results')
    require(set(a.source_episode_id)==set(e.episode_id)==set(status.episode_id),'Physical inventory mismatch')
    require(a.success.isin([True,False]).all() and a.distance_to_detection.notna().eq(a.success).all(),'Invalid detection outcome')
    require(e.success.isin([True,False]).all() and e.distance_to_detection.notna().eq(e.success).all(),'Invalid canonical detection outcome')
    require(a.search_budget.eq(BUDGET).all() and a.sensor_seed.isin(SEEDS).all(),'Budget/seed mismatch')
    require(a.loc[a.success,'distance_to_detection'].between(0,BUDGET).all(),'Detection distance outside budget')
    fields=['success','distance_to_detection','failure_class','sensor_seed','row','col']
    check=a[['source_episode_id',*fields]].merge(e[['episode_id',*fields]],left_on='source_episode_id',right_on='episode_id',suffixes=('','_physical'),validate='many_to_one')
    for field in fields:
        x,y=check[field],check[field+'_physical']
        require((x.eq(y)|(x.isna()&y.isna())).all(),f'Canonical mismatch: {field}')
    require(e.termination_reason.value_counts().to_dict()==audit['termination_counts'],'Termination count mismatch')
    require(set(e.failure_class)<=set(['success',*FAILURES]) and e.failure_class.eq('success').eq(e.success).all(),'Invalid failure classification')
    require(e.target_cell_observation_count.ge(0).all() and e.loc[e.success,'target_cell_observation_count'].ge(1).all(),'Invalid target observation count')
    ordinary=e[~e.success & e.termination_reason.eq('budget_exhausted')]
    expected_class=np.select([ordinary.first_target_region_entry_distance.isna(),ordinary.target_cell_observation_count.eq(0)],
                             ['region_coverage_failure','cell_coverage_failure'],default='sensor_failure')
    require(ordinary.failure_class.eq(expected_class).all(),'Failure classification disagrees with physical evidence')
    h=pd.read_csv(exports/expected[3],low_memory=False)
    r=pd.read_csv(exports/expected[4],low_memory=False)
    require(len(h)==audit['history_counts']['belief_checkpoints'] and len(r)==audit['history_counts']['region_history'],'History count mismatch')
    require(set(h.episode_id)==set(e.episode_id) and set(r.episode_id)<=set(e.episode_id),'History inventory mismatch')
    require(not h.duplicated(['episode_id','ordinal']).any() and not r.duplicated(['episode_id','ordinal']).any(),'Duplicate history ordinal')
    for hist in [h,r]:
        expected_flags=hist.episode_id.map(e.set_index('episode_id').belief_is_operational)
        require(hist.belief_is_operational.eq(expected_flags).all(),'History operational flag mismatch')
    b=unique_conditions(a[a.group.eq('B')]); z=b[b.epsilon_id.eq('E0')]
    require(set(map(tuple,z[CONDITION].drop_duplicates().values))==set(map(tuple,t[CONDITION].drop_duplicates().values)),'Target inventory mismatch')
    require(len(z)==315*7*30 and set(z.strategy)==set(STRATEGIES),'Unexpected baseline size')
    require(z[COORD].drop_duplicates().shape[0]==45 and set(z.corruption_id)=={f'C{i}' for i in range(7)},'Unexpected matched design')
    require(z.groupby(COORD+['strategy']).corruption_id.nunique().eq(7).all(),'Incomplete matched map set')
    seed_matrix(z.assign(one=1),['one'],SEEDS,CONDITION+['strategy'])
    return a,e,h,r,audit,config


def flooring_population(c: pd.DataFrame, seeds: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return available and common four-level cohorts with equal eligibility.

    Group C has both fixed and adaptive floor policies for every eligible
    target/map/seed/epsilon. The matched cohort must not vary across seeds.
    """
    f=c[c.strategy.isin(['S5','S7'])].copy()
    require(not f.empty,'No flooring conditions')
    require(set(f.epsilon_id)<=set(EPS),'Unexpected epsilon label')
    require(f.groupby(PAIR+['epsilon_id']).strategy.nunique().eq(2).all(),
            'Floor policies have unequal eligibility')
    seed_matrix(f.assign(one=1),['one'],seeds,CONDITION+['strategy','epsilon_id'])
    eps_sets=f.groupby(PAIR+['strategy']).epsilon_id.agg(frozenset)
    require(eps_sets.isin([frozenset(EPS[:2]),frozenset(EPS)]).all(),
            'Unexpected flooring grid')
    f['support']=np.where(f.corrupted_region_mass.eq(0),'zero_region',
                          np.where(f.corrupted_probability.eq(0),'zero_cell','positive'))
    common=f.groupby(PAIR+['strategy']).epsilon_id.transform('nunique').eq(4)
    return f,f[common].copy()


def recovery_features(h: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """Reduce canonical histories before joining, avoiding request fanout."""
    operational=h[h.belief_is_operational.eq(True)].sort_values(['episode_id','ordinal'])
    best=operational.groupby('episode_id').agg(best_rank=('target_region_rank','min'),
                                               best_region_mass=('target_region_probability','max'),
                                               best_cell_probability=('target_cell_probability','max'))
    top=operational[operational.target_region_rank.le(5)].groupby('episode_id').total_distance.min().rename('first_recorded_top5_distance')
    visits=r.groupby('episode_id').agg(history_selections=('ordinal','size'),history_distinct_regions=('region_id','nunique'),history_completed_visits=('completed','sum'))
    return best.join(top).join(visits,how='outer').reset_index()


def add_recovery(frame: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    f=frame.merge(features,left_on='source_episode_id',right_on='episode_id',how='left',validate='many_to_one')
    f['rank_improvement']=f.initial_target_region_rank-f.best_rank
    f['terminal_rank_change']=f.initial_target_region_rank-f.final_target_region_rank
    f['region_mass_change']=f.final_target_region_probability-f.initial_target_region_probability
    f['cell_probability_change']=f.final_target_probability-f.initial_target_probability
    for name,field in [('selected','first_target_region_selection_distance'),('entered','first_target_region_entry_distance'),('observed','first_target_cell_observation_distance'),('top5','first_recorded_top5_distance')]:
        f[name]=f[field].notna().astype(float)
    # Top-5 and all belief values are undefined for the S6 placeholder.
    f.loc[~f.belief_is_operational.astype(bool),['top5','rank_improvement','terminal_rank_change','region_mass_change','cell_probability_change','initial_target_region_rank','final_target_region_rank','initial_target_region_probability','final_target_region_probability','initial_target_probability','final_target_probability']]=np.nan
    f['first_miss_observed']=((f.target_cell_observation_count>1)|(~f.success & f.target_cell_observation_count.ge(1)))
    f['first_hit_observed']=f.success & f.target_cell_observation_count.eq(1)
    return f


def recovery_summary(f: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    cols=['selected','entered','observed','top5','best_rank','rank_improvement','terminal_rank_change','region_mass_change','cell_probability_change','initial_target_region_rank','final_target_region_rank','initial_target_region_probability','final_target_region_probability','best_region_mass','best_cell_probability','initial_target_probability','final_target_probability','first_recorded_top5_distance','first_target_region_selection_distance','first_target_region_entry_distance','first_target_cell_observation_distance','target_cell_observation_count','target_region_selection_count','region_revisits','immediate_revisits','completed_sweeps','coverage_fraction','unique_regions_completed','unique_valid_cells_observed','transit_distance','sweep_distance','history_selections','history_distinct_regions','history_completed_visits','first_miss_observed','first_hit_observed']
    g=f.groupby(keys,dropna=False)
    means=g[cols].mean().add_suffix('_mean')
    counts=g[cols].count().add_suffix('_available')
    return g.size().rename('n').to_frame().join(means).join(counts).reset_index()


def failure_table(f: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Use all completed outcomes as denominator; explicit zero classes."""
    counts=f.groupby(keys+['failure_class'],dropna=False).size().unstack(fill_value=0).reindex(columns=['success',*FAILURES],fill_value=0)
    n=counts.sum(axis=1)
    rates=counts.div(n,axis=0).add_suffix('_rate')
    return counts.join(n.rename('n')).join(rates).reset_index()


def curve_table(f: pd.DataFrame,seeds: tuple[int,...],weights: np.ndarray,grid: np.ndarray) -> pd.DataFrame:
    rows=[]
    for strategy,g in f.groupby('strategy'):
        seed_matrix(g.assign(one=1),['one'],seeds)
        # Each seed has the same eligible target/map inventory.
        arrays=[]
        for seed in seeds:
            sub=g[g.sensor_seed.eq(seed)]
            d=np.sort(sub.loc[sub.success,'distance_to_detection'].to_numpy())
            arrays.append(np.searchsorted(d,grid,side='right')/len(sub))
        matrix=np.asarray(arrays); sim=weights@matrix/len(seeds)
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        rows.append(pd.DataFrame(dict(strategy=strategy,distance=grid,rate=matrix.mean(axis=0),lo=lo,hi=hi)))
    return pd.concat(rows,ignore_index=True)


def physical_seed_diagnostics(e: pd.DataFrame) -> pd.DataFrame:
    f=e.copy()
    f['first_miss_observed']=((f.target_cell_observation_count>1)|(~f.success & f.target_cell_observation_count.ge(1)))
    f['first_hit_observed']=f.success & f.target_cell_observation_count.eq(1)
    f['observed']=f.target_cell_observation_count.gt(0)
    g=f.groupby('sensor_seed')
    out=failure_table(f,['sensor_seed']).merge(g[['observed','first_miss_observed','first_hit_observed']].sum().reset_index(),on='sensor_seed')
    miss_failure=f[~f.success & f.first_miss_observed].groupby('sensor_seed').size()
    out['failed_after_first_miss']=out.sensor_seed.map(miss_failure).fillna(0).astype(int)
    out['failure_given_observed_first_miss']=out.failed_after_first_miss/out.first_miss_observed.replace(0,np.nan)
    # The simulator resets the RNG to the sensor seed in each episode and
    # consumes random values only at the target. All successful episodes with
    # the same seed therefore reveal the same first-hit attempt index.
    hit=f[f.success].groupby('sensor_seed').target_cell_observation_count.agg(['min','max','nunique'])
    misses=f[~f.success].groupby('sensor_seed').target_cell_observation_count.max()
    out['first_hit_attempt_observed']=out.sensor_seed.map(hit['min']).where(out.sensor_seed.map(hit['nunique']).eq(1))
    out['successful_attempt_count_distinct']=out.sensor_seed.map(hit['nunique']).fillna(0).astype(int)
    out['max_failed_attempts']=out.sensor_seed.map(misses).fillna(0).astype(int)
    consistent=out.successful_attempt_count_distinct.eq(1)&out.max_failed_attempts.lt(out.first_hit_attempt_observed)
    out['seed_stream_consistency']=np.select([consistent,out.successful_attempt_count_distinct.eq(0)],['consistent','unverified_no_hits'],default='inconsistent')
    return out


def history_curve(h: pd.DataFrame, f: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Last recorded checkpoint while active; no extrapolation past termination.

    Cumulative milestone attainment retains the original cohort denominator.
    Histories are processed per physical ID then mapped to named conditions.
    """
    relevant=f[f.belief_is_operational.eq(True)][['source_episode_id','strategy','success','distance_traveled']]
    ids=set(relevant.source_episode_id)
    hist=h[h.episode_id.isin(ids)&h.belief_is_operational.eq(True)].sort_values(['episode_id','ordinal'])
    if hist.empty:
        return pd.DataFrame(columns=['strategy','distance','n','active_n','active_mean_rank','cumulative_top5','outcome'])
    # A physical episode can be requested under several map labels.  Count its
    # multiplicity only within the requested strategy/outcome, then reduce its
    # trajectory once.  Never materialize a large request-by-checkpoint join.
    episode_ids=pd.Index(hist.episode_id.drop_duplicates())
    positions={eid:i for i,eid in enumerate(episode_ids)}
    active_rank=np.full((len(episode_ids),len(grid)),np.nan)
    attained=np.zeros((len(episode_ids),len(grid)),dtype=bool)
    for eid,g in hist.groupby('episode_id',sort=False):
        d=g.total_distance.to_numpy(); ranks=g.target_region_rank.to_numpy(float)
        ix=np.searchsorted(d,grid,side='right')-1
        active=(ix>=0)&(grid<=d[-1]); i=positions[eid]
        active_rank[i]=np.where(active,ranks[np.maximum(ix,0)],np.nan)
        top=d[ranks<=5]
        if len(top): attained[i]=grid>=top[0]
    result=[]
    for label,sub in [('all',relevant),('success',relevant[relevant.success]),('failure',relevant[~relevant.success])]:
        for strategy,g in sub.groupby('strategy'):
            counts=g.source_episode_id.value_counts().reindex(episode_ids,fill_value=0).to_numpy()
            active_n=counts@np.isfinite(active_rank)
            rank_sum=counts@np.nan_to_num(active_rank,nan=0.)
            mean=np.divide(rank_sum,active_n,out=np.full(len(grid),np.nan),where=active_n>0)
            result.append(pd.DataFrame(dict(strategy=strategy,distance=grid,n=counts.sum(),active_n=active_n,
                                            active_mean_rank=mean,cumulative_top5=(counts@attained)/counts.sum(),outcome=label)))
    return pd.concat(result,ignore_index=True)


def figures(out: Path,z: pd.DataFrame,tables: dict[str,pd.DataFrame]) -> None:
    """Render compact, labelled figures; all numerical values also saved as CSV."""
    plots=out/'plots';plots.mkdir()
    def finish(name: str) -> None:
        plt.tight_layout();plt.savefig(plots/(name+'.png'),dpi=180);plt.savefig(plots/(name+'.pdf'));plt.close()
    def heat(frame: pd.DataFrame,index: str,col: str,value: str,name: str,rate: bool=True) -> None:
        mat=frame.pivot(index=index,columns=col,values=value)
        plt.figure(figsize=(9,4.5));plt.imshow(mat,vmin=0,vmax=1 if rate else None,aspect='auto');plt.colorbar(label=value)
        plt.xticks(range(len(mat.columns)),mat.columns);plt.yticks(range(len(mat.index)),mat.index)
        for i in range(len(mat.index)):
            for j in range(len(mat.columns)):
                v=mat.iloc[i,j]
                if pd.notna(v): plt.text(j,i,f'{v:.1%}' if rate else f'{v:.0f}',ha='center',va='center',fontsize=8,color='white' if rate and v<.55 else 'black')
        plt.title(name.replace('_',' '));finish(name)
    s=tables['strategy_totals'];s=s[(s.population=='all30')&(s.map_scope=='all')]
    for val,label in [('success_rate','Detection fraction'),('penalized_mean','Penalized distance (cell units)')]:
        y=s[val].to_numpy();err=np.maximum(0,np.array([y-s[val+'_lo'],s[val+'_hi']-y]))
        plt.figure(figsize=(7,4));plt.errorbar(s.strategy,y,yerr=err,fmt='o',capsize=3);plt.ylabel(label);plt.title('Group B E0, 30 seeds; pointwise 95% intervals');finish('strategy_'+val)
    c=tables['detection_curves']
    for strategy,g in z[z.strategy.isin(BASE)].groupby('strategy'):
        d=np.sort(g.loc[g.success,'distance_to_detection']);plt.step(np.r_[0,d,BUDGET],np.r_[0,np.arange(1,len(d)+1)/len(g),len(d)/len(g)],where='post',label=strategy)
        if strategy in ['S2','S3']:
            q=c[c.strategy.eq(strategy)];plt.fill_between(q.distance.to_numpy(),q.lo.to_numpy(),q.hi.to_numpy(),alpha=.15,step='post')
    plt.xlabel('Distance (cell units)');plt.ylabel('Cumulative detection fraction');plt.ylim(0,1.02);plt.legend();finish('detection_curves')
    heat(tables['strategy_summary'],'strategy','corruption_id','success_rate','corruption_success')
    heat(tables['strategy_summary'],'strategy','corruption_id','penalized_mean','corruption_penalty',False)
    heat(tables['scenario_summary'],'strategy','requested_label','success_rate','scenario_success')
    heat(tables['scenario_summary'],'strategy','requested_label','penalized_mean','scenario_penalty',False)
    q=tables['paired_comparisons'];q=q[(q.left=='S2')&(q.right=='S3')&(q.population=='all30')]
    for val,label in [('success_gain','S3 minus S2 detection fraction'),('mean_gain','S2 minus S3 penalized distance')]:
        y=q[val].to_numpy();plt.figure(figsize=(8,4));plt.errorbar(q.corruption_id,y,yerr=np.maximum(0,np.array([y-q[val+'_lo'],q[val+'_hi']-y])),fmt='o',capsize=3);plt.axhline(0,color='black',lw=.7);plt.ylabel(label);finish('paired_'+val)
    floor=tables['floor_summary']
    if len(floor):
        for (support,strategy),g in floor.groupby(['support','strategy']):
            g=g.sort_values('epsilon_id');y=g.success_rate.to_numpy();plt.errorbar(g.epsilon_id,y,yerr=np.maximum(0,np.array([y-g.success_rate_lo,g.success_rate_hi-y])),marker='o',capsize=2,label=f'{support} {strategy}')
        plt.ylim(0,1.02);plt.ylabel('Detection fraction');plt.legend(fontsize=7);finish('floor_sensitivity')
        for (support,strategy),g in floor.groupby(['support','strategy']):
            g=g.sort_values('epsilon_id');y=g.penalized_mean.to_numpy()
            plt.errorbar(g.epsilon_id,y,yerr=np.maximum(0,np.array([y-g.penalized_mean_lo,g.penalized_mean_hi-y])),marker='o',capsize=2,label=f'{support} {strategy}')
        plt.ylabel('Penalized distance (cell units)');plt.legend(fontsize=7);finish('floor_penalty')
    fail=failure_table(z[z.strategy.isin(BASE)],['strategy']).set_index('strategy')
    fail[[v+'_rate' for v in FAILURES]].plot.bar(stacked=True);plt.ylabel('Fraction of all named outcomes');plt.legend(fontsize=7);finish('failure_classes')
    q=tables['failure_by_seed'];plt.figure(figsize=(10,4));plt.bar(q.sensor_seed.astype(str),1-q.success_rate);plt.xticks(rotation=90);plt.ylabel('Physical failure fraction');finish('failure_by_seed')
    q=tables['recovery_summary'];q=q[q.strategy.isin(BASE)];q.set_index('strategy')[[x+'_mean' for x in ['selected','entered','observed']]].plot.bar();plt.ylabel('Fraction attaining milestone');finish('physical_recovery')
    milestones=tables['physical_recovery_curves']
    for strategy in ['S2','S3']:
        for milestone,g in milestones[milestones.strategy.eq(strategy)].groupby('milestone'):
            plt.step(g.distance,g.fraction,where='post',label=milestone)
        plt.xlabel('Distance (cell units)');plt.ylabel('Fraction attaining milestone');plt.ylim(0,1.02);plt.legend();plt.title(f'{strategy}: Group B E0');finish('recovery_curves_'+strategy)
    q=tables['belief_curves'];q=q[q.outcome.eq('all')]
    for strategy,g in q.groupby('strategy'):plt.plot(g.distance,g.cumulative_top5,label=strategy)
    plt.xlabel('Distance (cell units)');plt.ylabel('Fraction ever recorded in top 5');plt.legend();finish('belief_top5')
    for strategy,g in q.groupby('strategy'):plt.plot(g.distance,g.active_mean_rank,label=strategy)
    plt.gca().invert_yaxis();plt.xlabel('Distance (cell units)');plt.ylabel('Mean recorded rank among active episodes');plt.legend();finish('belief_active_rank')
    if 'belief_example_histories' in tables:
        examples=tables['belief_examples'].set_index('source_episode_id')
        for eid,g in tables['belief_example_histories'].groupby('episode_id'):
            row=examples.loc[eid]
            g=g.sort_values('ordinal')
            plt.step(g.total_distance,g.target_region_rank,where='post',label=f"{row.corruption_id} ({row.row},{row.col}) seed {row.sensor_seed}, success={row.success}")
        plt.gca().invert_yaxis();plt.xlabel('Distance (cell units)');plt.ylabel('Target-region rank');plt.legend(fontsize=7);finish('belief_examples')
    q=tables['recovery_summary'];q=q[q.strategy.isin(BASE)];q.set_index('strategy')[['transit_distance_mean','sweep_distance_mean']].plot.bar(stacked=True);plt.ylabel('Mean actual distance');finish('effort_allocation')
    q.set_index('strategy')[['region_revisits_mean','immediate_revisits_mean','unique_regions_completed_mean']].plot.bar();plt.ylabel('Mean count');finish('revisits')
    q=tables['strategy_summary'].merge(tables['map_summary'],on='corruption_id');q=q[(q.strategy=='S3')&(q.corruption_id!='C0')]
    for field in ['map_total_variation','map_jensen_shannon_divergence_bits','map_lost_reference_mass','map_entropy_change_bits','map_regional_spearman']:
        plt.scatter(q[field],q.success_rate)
        for _,row in q.iterrows():plt.annotate(row.corruption_id,(row[field],row.success_rate),xytext=(3,3),textcoords='offset points')
        plt.xlabel(field);plt.ylabel('S3 detection fraction');plt.title('Six fixed corrupted maps; descriptive');finish('map_'+field.removeprefix('map_'))


def run(inputs: Path,exports: Path,audit_path: Path,out: Path,repetitions: int=BOOTSTRAPS) -> None:
    """Read-only analysis, with a fresh destination and completion marker last."""
    require(not out.exists(),'Output directory already exists; use a fresh path')
    require(not out.resolve().is_relative_to(inputs.parent.resolve()),'Output must be outside execution directory')
    a,e,h,r,audit,config=validate(inputs,exports,audit_path)
    out.mkdir(parents=True);(out/'aggregated').mkdir();(out/'diagnostics').mkdir()
    tables: dict[str,pd.DataFrame]={}
    def save(name: str, frame: pd.DataFrame, diagnostic: bool=False) -> None:
        tables[name]=frame;frame.to_csv(out/('diagnostics' if diagnostic else 'aggregated')/(name+'.csv'),index=False)
    b=unique_conditions(a[a.group.eq('B')]);z=b[b.epsilon_id.eq('E0')].copy();base=z[z.strategy.isin(BASE)]
    aa=a[a.group.eq('A')].drop_duplicates(KEY+['requested_label'])
    c=unique_conditions(a[a.group.eq('C')])
    f,ff=flooring_population(c,SEEDS)
    w=blocks(SEEDS,repetitions)
    save('population_summary',pd.DataFrame([dict(group=k,requests=len(g),named_conditions=len(unique_conditions(g)),physical_ids=g.source_episode_id.nunique()) for k,g in a.groupby('group')]))
    save('strategy_summary',grouped(z,['strategy','corruption_id'],SEEDS,w))
    family=base.copy();family.loc[family.corruption_id.eq('C0'),'corruption_family']='uncorrupted_control'
    save('family_summary',grouped(family,['strategy','corruption_family'],SEEDS,w))
    # Pooled C0 omits S3, which is physically identical to S1 at C0.
    pool=family[~(family.corruption_id.eq('C0')&family.strategy.eq('S3'))]
    save('pooled_family_summary',grouped(pool,['corruption_family'],SEEDS,w,CONDITION+['strategy']))
    save('corruption_summary',grouped(pool,['corruption_id'],SEEDS,w,CONDITION+['strategy']))
    save('scenario_summary',grouped(aa[aa.epsilon_id.eq('E0')],['requested_label','strategy'],SEEDS,w))
    save('scenario_by_corruption',grouped(aa,['requested_label','corruption_id','strategy','epsilon_id'],SEEDS,w))
    map_fields=['map_total_variation','map_jensen_shannon_divergence_bits','map_lost_reference_mass','map_entropy_change_bits','map_regional_spearman']
    save('map_summary',b[['corruption_id',*map_fields]].drop_duplicates())
    totals=[];comparisons=[];loo=[]
    for pop,seeds in [('all30',SEEDS),('new27',SEEDS[3:]),('pilot3',SEEDS[:3])]:
        zp=z[z.sensor_seed.isin(seeds)];wp=blocks(seeds,repetitions)
        for scope,g in [('all',zp),('corrupted',zp[zp.corruption_id!='C0'])]:
            tab=grouped(g,['strategy'],seeds,wp);tab['population']=pop;tab['map_scope']=scope;totals.append(tab)
        for left,right in [('S2','S3'),('S1','S3'),('S4','S3'),('S6','S3')]:
            p=paired(zp[zp.strategy.eq(left)],zp[zp.strategy.eq(right)])
            for corruption,g in [*p.groupby('corruption_id'),('ALL',p),('CORRUPTED',p[p.corruption_id!='C0'])]:
                rec=pair_stats(g,seeds,wp,crossed=(pop!='pilot3' and corruption in ['ALL','CORRUPTED']))
                comparisons.append(dict(population=pop,left=left,right=right,corruption_id=corruption,**rec))
            if pop=='all30' and left=='S2':
                for seed in seeds:
                    g=p[p.sensor_seed!=seed];loo.append(dict(excluded_seed=seed,success_gain=g.success_gain.mean(),mean_gain=g.gain.mean()))
    total=pd.concat(totals,ignore_index=True);pc=pd.DataFrame(comparisons)
    # Three inspected pilot seeds are descriptive only.
    for tab in [total,pc]:
        cols=[v for v in tab if v.endswith(('_lo','_hi','_degenerate','_bootstraps'))]
        for col in cols:
            if pd.api.types.is_bool_dtype(tab[col]):
                tab[col]=tab[col].astype('boolean')
            tab.loc[tab.population.eq('pilot3'),col]=pd.NA
    save('strategy_totals',total);save('paired_comparisons',pc);save('leave_one_seed_out',pd.DataFrame(loo),True)
    family_pairs=[]
    for pop,seeds in [('all30',SEEDS),('new27',SEEDS[3:])]:
        wp=blocks(seeds,repetitions)
        for family_name,g in family[family.sensor_seed.isin(seeds)].groupby('corruption_family'):
            for left,right in [('S2','S3'),('S1','S3'),('S4','S3'),('S6','S3')]:
                p=paired(g[g.strategy.eq(left)],g[g.strategy.eq(right)])
                family_pairs.append(dict(population=pop,corruption_family=family_name,left=left,right=right,**pair_stats(p,seeds,wp)))
    save('paired_family_comparisons',pd.DataFrame(family_pairs))
    condition=z.groupby(CONDITION+['strategy','epsilon_id']).success.agg(['sum','count']).reset_index()
    # Include all eligible nonzero floor conditions, without duplicating E0.
    extra=f[f.epsilon_id.ne('E0')].groupby(CONDITION+['strategy','epsilon_id']).success.agg(['sum','count']).reset_index()
    condition=pd.concat([condition,extra],ignore_index=True);condition['success_rate']=condition['sum']/condition['count']
    condition[['wilson_lo','wilson_hi']]=pd.DataFrame([wilson(int(k),int(n)) for k,n in zip(condition['sum'],condition['count'])],index=condition.index)
    save('condition_intervals',condition)
    save('floor_summary',grouped(ff,['support','strategy','epsilon_id'],SEEDS,w))
    save('floor_available',grouped(f,['support','strategy','epsilon_id'],SEEDS,w))
    floor_pairs=[]
    for cohort,frame in [('matched_each',f),('common_four',ff)]:
        for (support,eps),g in frame.groupby(['support','epsilon_id']):
            for left,right in [('S5','S5'),('S7','S7'),('S7','S5')]:
                if eps=='E0' and left==right:continue
                rg=g[g.strategy.eq(right)];lg=frame[(frame.support==support)&(frame.strategy==left)&(frame.epsilon_id==('E0' if left==right else eps))]
                if rg.empty:continue
                if left==right:
                    lg=lg.merge(rg[PAIR],on=PAIR,validate='one_to_one')
                p=paired(lg,rg)
                floor_pairs.append(dict(cohort=cohort,support=support,epsilon_id=eps,left=left,right=right,left_epsilon='E0' if left==right else eps,**pair_stats(p,SEEDS,w)))
    save('floor_comparisons',pd.DataFrame(floor_pairs))
    floor_seed=[]
    for pop,seeds in [('all30',SEEDS),('new27',SEEDS[3:])]:
        tab=grouped(ff[ff.sensor_seed.isin(seeds)],['support','strategy','epsilon_id'],seeds,blocks(seeds,repetitions))
        tab['population']=pop
        floor_seed.append(tab)
    save('floor_seed_sensitivity',pd.concat(floor_seed,ignore_index=True))
    save('failure_by_seed',physical_seed_diagnostics(e),True)
    e=e.assign(seed_population=np.where(e.sensor_seed.isin(SEEDS[:3]),'pilot3','new27'))
    save('physical_failure_summary',failure_table(e,['seed_population']),True)
    named=z.assign(seed_population=np.where(z.sensor_seed.isin(SEEDS[:3]),'pilot3','new27'))
    save('named_failure_by_population',failure_table(named,['seed_population','strategy','corruption_id']),True)
    # Compare the same canonical physical input combinations across seed populations.
    physical_keys=['strategy','corruption_id','row','col','epsilon_id']
    ep=e.assign(pilot_failure=(~e.success)&e.sensor_seed.isin(SEEDS[:3]),
                new_failure=(~e.success)&e.sensor_seed.isin(SEEDS[3:]),
                observed=e.target_cell_observation_count.gt(0),
                region_failure=e.failure_class.eq('region_coverage_failure'),
                cell_failure=e.failure_class.eq('cell_coverage_failure'),
                sensor_failure=e.failure_class.eq('sensor_failure'))
    physical_conditions=ep.groupby(physical_keys,dropna=False).agg(
        n=('success','size'),seeds=('sensor_seed','nunique'),pilot_failures=('pilot_failure','sum'),
        new_failures=('new_failure','sum'),observed=('observed','sum'),
        region_failures=('region_failure','sum'),cell_failures=('cell_failure','sum'),
        sensor_failures=('sensor_failure','sum'),
        first_observation_distances=('first_target_cell_observation_distance','nunique')).reset_index()
    require(physical_conditions.n.eq(len(SEEDS)).all() and physical_conditions.seeds.eq(len(SEEDS)).all(),
            'Unbalanced canonical physical conditions')
    # The deterministic path up to the first target observation should not vary
    # with sensor seed. Any mixed observed/unobserved condition is a diagnostic
    # warning, not an explanation to silently accept or a reason to rerun yet.
    physical_conditions['pre_observation_consistent']=(
        (physical_conditions.observed.eq(0)|physical_conditions.observed.eq(physical_conditions.n))&
        physical_conditions.first_observation_distances.le(1)&
        (physical_conditions.region_failures.eq(0)|physical_conditions.region_failures.eq(physical_conditions.n))&
        (physical_conditions.cell_failures.eq(0)|physical_conditions.cell_failures.eq(physical_conditions.n)))
    physical_conditions['failure_pattern']=np.select([
        physical_conditions.pilot_failures.eq(0)&physical_conditions.new_failures.eq(0),
        physical_conditions.pilot_failures.eq(3)&physical_conditions.new_failures.eq(27),
        physical_conditions.pilot_failures.eq(0)&physical_conditions.new_failures.gt(0),
        physical_conditions.new_failures.eq(0)],
        ['never_failed','failed_all_seeds','new_failures_only','pilot_failures_only'],default='mixed_failures')
    save('physical_condition_failures',physical_conditions,True)
    save('physical_failure_patterns',physical_conditions.groupby(['strategy','corruption_id','failure_pattern']).agg(
        conditions=('n','size'),pilot_failures=('pilot_failures','sum'),new_failures=('new_failures','sum'),
        region_failures=('region_failures','sum'),cell_failures=('cell_failures','sum'),sensor_failures=('sensor_failures','sum')).reset_index(),True)
    save('physical_failure_by_attempts',failure_table(e,['seed_population','target_cell_observation_count']),True)
    save('failure_breakdown',failure_table(b,['strategy','corruption_id','epsilon_id']),True)
    save('scenario_failure_breakdown',failure_table(aa,['requested_label','strategy','corruption_id','epsilon_id']),True)
    save('floor_failure_breakdown',failure_table(f,['support','strategy','epsilon_id']),True)
    save('named_failure_by_seed',failure_table(z,['strategy','sensor_seed']),True)
    save('physical_failure_by_policy',failure_table(e,['seed_population','strategy','corruption_id','epsilon_id']),True)
    feat=recovery_features(h,r);rz=add_recovery(z,feat)
    save('recovery_summary',recovery_summary(rz,['strategy']),True)
    save('recovery_by_outcome',recovery_summary(rz,['strategy','corruption_id','failure_class']),True)
    operational=rz[rz.belief_is_operational.eq(True)]
    rank_rows=[]
    for stage,field in [('initial','initial_target_region_rank'),('best','best_rank'),('terminal','final_target_region_rank')]:
        rank=operational.groupby(['strategy','failure_class',field],dropna=False).size().rename('count').reset_index().rename(columns={field:'rank'})
        rank['stage']=stage
        rank['fraction']=rank['count']/rank.groupby(['strategy','failure_class'])['count'].transform('sum')
        rank_rows.append(rank)
    save('rank_distribution',pd.concat(rank_rows,ignore_index=True),True)
    milestone_rows=[]
    for strategy,g in rz.groupby('strategy'):
        for milestone,field in [('selected','first_target_region_selection_distance'),('entered','first_target_region_entry_distance'),('observed','first_target_cell_observation_distance'),('detected','distance_to_detection')]:
            distance=np.arange(0,BUDGET+1,250)
            events=np.sort(g[field].dropna().to_numpy())
            milestone_rows.append(pd.DataFrame(dict(strategy=strategy,milestone=milestone,distance=distance,n=len(g),fraction=np.searchsorted(events,distance,side='right')/len(g))))
    save('physical_recovery_curves',pd.concat(milestone_rows,ignore_index=True),True)
    save('floor_recovery',recovery_summary(add_recovery(ff,feat),['strategy','support','epsilon_id']),True)
    # Compact deterministic matched S3 examples, if both outcomes exist.
    s3=rz[rz.strategy.eq('S3')];fail=s3[~s3.success].sort_values(PAIR)
    if len(fail):
        example=fail.iloc[0];ok=s3[s3.success & s3.corruption_id.eq(example.corruption_id)&s3.row.eq(example.row)&s3.col.eq(example.col)].sort_values(PAIR)
        chosen=pd.concat([fail.iloc[:1],ok.iloc[:1]])
        save('belief_examples',chosen[PAIR+['source_episode_id','success','failure_class']],True)
        save('belief_example_histories',h[h.episode_id.isin(chosen.source_episode_id)],True)
    grid=np.arange(0,BUDGET+1,250)
    save('detection_curves',curve_table(z,SEEDS,w,grid))
    save('belief_curves',history_curve(h,rz,np.arange(0,BUDGET+1,1000)),True)
    figures(out,z,tables)
    methodology = """# Controlled analysis methodology

Group B E0 is the primary matched population, Group A preserves scenario labels,
and Group C uses common or individually matched epsilon cohorts. All 30 seeds
are primary; 27 previously unexamined seeds are sensitivity analysis; pilot3
is descriptive. Targets and maps are fixed. Seed blocks are globally shared
across strategies and conditions. Crossed coordinate/seed intervals measure
composition sensitivity only. Intervals are 95% pointwise percentile intervals;
fixed-condition success uses Wilson intervals. Positive paired differences favor
the right policy. Failed searches receive the 20,000-unit penalty and stay in
detection denominators. Aliases remain individually visible, but pooled baseline
rates omit S5/S7 E0 and also S3 at C0. No formal hypothesis tests. Operational
belief histories stop at termination; checkpoint-based attainment is observed,
not exact internal time. No posterior entropy evolution is available. No
simulations are executed. See analysis/CONTROLLED_ANALYSIS.md for details.
"""
    (out/'analysis_methodology.md').write_text(methodology)
    seed_diagnostics=tables['failure_by_seed']
    warnings=[]
    if seed_diagnostics.seed_stream_consistency.eq('inconsistent').any():
        warnings.append('Inconsistent observed hit-attempt index within a sensor seed; investigate before interpreting results.')
    if not physical_conditions.pre_observation_consistent.all():
        warnings.append('Canonical condition varies across seeds before first target observation; investigate before interpreting results.')
    result=dict(status='complete' if not warnings else 'complete_with_warnings',
                warnings=warnings,experiment_id=audit['experiment_id'],
                scientific_sha256=audit['scientific_sha256'],requests=len(a),physical=len(e),
                baseline_named=len(z),physical_failures=int((~e.success).sum()),
                sensor_seeds=list(SEEDS),bootstrap_repetitions=repetitions,bootstrap_rng_seed=BOOT_SEED,
                confidence_level=.95,simulations_executed=0,
                scope='Fixed selected maps and targets; seed-block inference; crossed composition sensitivity',
                audit_file_sha256=digest(audit_path),numpy_version=np.__version__,pandas_version=pd.__version__,
                output_sha256={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file()})
    (out/'analysis_summary.json').write_text(json.dumps(result,indent=2))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','exports','audit','output']:parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run(args.inputs,args.exports,args.audit,args.output)

if __name__=='__main__':main()
