"""Focused statistical and analysis-only integration checks for Step 6.13."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from analysis import analyze_controlled as ac


def fixture(seeds=(1000,1001), coords=(1,2), maps=('C0','C1'), strategies=('S2','S3')):
    """Create balanced named outcomes including ties and unsuccessful searches."""
    rows=[]
    for seed in seeds:
        for row in coords:
            for c in maps:
                for s in strategies:
                    success=not (s=='S3' and seed==seeds[-1])
                    d=1000. if s=='S2' else 500.
                    rows.append(dict(corruption_id=c,row=row,col=3,sensor_seed=seed,strategy=s,epsilon_id='E0',
                        source_episode_id=f'{seed}-{row}-{c}-{s}',success=success,
                        distance_to_detection=d if success else np.nan,search_budget=20000.,
                        failure_class='success' if success else 'sensor_failure',
                        coverage_fraction=.2,transit_distance=100.,sweep_distance=400.,region_revisits=1,
                        immediate_revisits=0,unique_regions_completed=1,unique_valid_cells_observed=200,completed_sweeps=1))
    return pd.DataFrame(rows)


class ControlledAnalysisTests(unittest.TestCase):
    def test_seed_blocks_preserve_shared_seed_dependence(self):
        """A shared bad seed must not become independent observations by map/target."""
        f=fixture(); seeds=(1000,1001)
        p=ac.paired(f[f.strategy=='S2'],f[f.strategy=='S3'])
        w=np.array([[2,0],[1,1],[0,2]])
        out=ac.pair_stats(p,seeds,w)
        self.assertEqual(out['success_gain'],-.5)
        self.assertAlmostEqual(out['mean_gain'],-9250.)
        self.assertAlmostEqual(out['success_gain_lo'],-.975)
        self.assertAlmostEqual(out['success_gain_hi'],-.025)

    def test_crossed_coordinates_keep_maps_and_seeds_paired(self):
        """Constant coordinate-specific effects yield the expected crossed resample."""
        f=fixture(); seeds=(1000,1001)
        p=ac.paired(f[f.strategy=='S2'],f[f.strategy=='S3'])
        p['gain']=np.where(p.row.eq(1),100.,300.)
        w=ac.blocks(seeds,5000)
        lo,hi=ac.crossed_interval(p,seeds,w,'gain')
        self.assertEqual((lo,hi),(100.,300.))

    def test_weights_reproducible_and_complete(self):
        """Each replicate draws exactly n seeds, including repeated blocks."""
        a=ac.blocks((1000,1001,1002),50)
        np.testing.assert_array_equal(a,ac.blocks((1000,1001,1002),50))
        np.testing.assert_array_equal(a.sum(axis=1),np.full(50,3))

    def test_duplicate_or_unbalanced_conditions_rejected(self):
        """Named duplicates and missing seed repetitions cannot alter weights."""
        f=fixture();f=f[f.strategy=='S2'].assign(one=1)
        for bad in [pd.concat([f,f.iloc[:1]]),f.iloc[1:]]:
            with self.assertRaises(ValueError): ac.seed_matrix(bad,['one'],(1000,1001))

    def test_alias_pair_not_independent(self):
        """Reused physical episodes give exact zero paired effects."""
        f=fixture();l=f[f.strategy=='S2'];r=l.assign(strategy='S7')
        p=ac.paired(l,r);o=ac.pair_stats(p,(1000,1001),ac.blocks((1000,1001),100))
        self.assertEqual(o['identical_physical_pairs'],len(l))
        self.assertEqual(o['ties'],len(l))
        self.assertEqual((o['mean_gain_lo'],o['mean_gain_hi']),(0.,0.))

    def test_metrics_keep_failures_in_denominator(self):
        """Penalty, AUC and detection curve include failures but successful mean does not."""
        f=fixture();f=f[f.strategy=='S3'];w=ac.blocks((1000,1001),100)
        o=ac.stats(f,(1000,1001),w)
        self.assertEqual(o['success_rate'],.5)
        self.assertEqual(o['penalized_mean'],10250.)
        self.assertEqual(o['successful_mean'],500.)
        self.assertAlmostEqual(o['auc'],1-10250/20000)
        self.assertEqual(o['sensor_failure'],.5)
        curve=ac.curve_table(f,(1000,1001),w,np.array([0,500,20000]))
        np.testing.assert_allclose(curve.rate,[0,.5,.5])

    def test_wilson_interval_not_degenerate_at_all_success(self):
        """Thirty successes do not imply a guaranteed perfect detection probability."""
        lo,hi=ac.wilson(30,30)
        self.assertAlmostEqual(lo,.8864866,places=6)
        self.assertAlmostEqual(hi,1.)
        self.assertAlmostEqual(ac.wilson(0,30)[1],1-lo)

    def test_recovery_excludes_placeholder_and_preserves_termination(self):
        """A terminated episode contributes to attainment but not later active ranks."""
        h=pd.DataFrame(dict(episode_id=['a','a','b','b'],ordinal=[0,1,0,1],belief_is_operational=[True,True,False,False],
            total_distance=[0.,1000.,0.,2000.],target_region_rank=[10,3,1,1],target_region_probability=[.1,.4,.5,.5],target_cell_probability=[.01,.02,.1,.1]))
        r=pd.DataFrame(dict(episode_id=['a','b'],ordinal=[0,0],region_id=['R1','R2'],completed=[True,False]))
        feat=ac.recovery_features(h,r).set_index('episode_id')
        self.assertEqual(feat.loc['a','best_rank'],3)
        self.assertTrue(pd.isna(feat.loc['b','best_rank']))
        f=pd.DataFrame(dict(source_episode_id=['a','a','b'],strategy=['S3','S3','S6'],success=[True,True,False],distance_traveled=[1000.,1000.,2000.],belief_is_operational=[True,True,False]))
        curve=ac.history_curve(h,f,np.array([0,1000,2000]))
        all_rows=curve[curve.outcome.eq('all')]
        self.assertEqual(set(all_rows.strategy),{'S3'})
        self.assertEqual(all_rows.active_n.tolist(),[2,2,0])
        self.assertEqual(all_rows.cumulative_top5.tolist(),[0,1,1])
        self.assertTrue(pd.isna(all_rows.active_mean_rank.iloc[-1]))

    def test_failure_classes_use_completed_population(self):
        """Absent failure classes get explicit zeros and all outcomes remain denominators."""
        f=fixture();tab=ac.failure_table(f,['strategy']).set_index('strategy')
        self.assertEqual(tab.loc['S3','sensor_failure_rate'],.5)
        self.assertEqual(tab.loc['S2','region_coverage_failure_rate'],0)
        self.assertEqual(tab.loc['S3','n'],8)

    def test_physical_seed_diagnostics_distinguish_misses(self):
        """A later hit proves an earlier miss; never-observed failures do not."""
        f=pd.DataFrame(dict(sensor_seed=[1000]*4,success=[True,True,False,False],target_cell_observation_count=[1,2,1,0],failure_class=['success','success','sensor_failure','cell_coverage_failure']))
        row=ac.physical_seed_diagnostics(f).iloc[0]
        self.assertEqual(row.first_hit_observed,1)
        self.assertEqual(row.first_miss_observed,2)
        self.assertEqual(row.failed_after_first_miss,1)
        self.assertEqual(row.failure_given_observed_first_miss,.5)
        self.assertEqual(row.seed_stream_consistency,'inconsistent')
        consistent=f.iloc[[1,2,3]].copy()
        row=ac.physical_seed_diagnostics(consistent).iloc[0]
        self.assertEqual(row.first_hit_attempt_observed,2)
        self.assertEqual(row.seed_stream_consistency,'consistent')

    def test_checksum_rejection_precedes_csv_loading(self):
        """A changed audited artifact cannot be analyzed silently."""
        import json
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);inputs=root/'inputs';exports=root/'exports';inputs.mkdir();exports.mkdir()
            hashes={'analysis_results.csv':'not-the-digest'}
            audit=dict(status='passed',experiment_id='x',manifest_digest='m',file_sha256=hashes)
            (root/'audit.json').write_text(json.dumps(audit))
            (inputs/'experiment_config.json').write_text(json.dumps(dict(experiment_id='x',sensor_seeds=ac.SEEDS)))
            (exports/'export_summary.json').write_text(json.dumps(dict(experiment_id='x',manifest_digest='m',file_sha256=hashes,purpose='full_controlled')))
            (exports/'analysis_results.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'Checksum mismatch'):ac.validate(inputs,exports,root/'audit.json')

    def test_flooring_cohorts_use_identical_eligible_conditions(self):
        """Partial epsilon grids cannot contaminate common four-level curves."""
        seeds=(1000,1001)
        f=fixture(seeds=seeds,coords=(1,2),maps=('C1',),strategies=('S5','S7'))
        f['corrupted_region_mass']=.1
        f['corrupted_probability']=.01
        available=pd.concat([f,f.assign(epsilon_id='E1'),f[f.row.eq(1)].assign(epsilon_id='E2'),f[f.row.eq(1)].assign(epsilon_id='E3')],ignore_index=True)
        all_rows,common=ac.flooring_population(available,seeds)
        self.assertEqual(len(all_rows),24)
        self.assertEqual(len(common),16)
        self.assertEqual(set(common.row),{1})
        with self.assertRaises(ValueError): ac.flooring_population(available.iloc[1:],seeds)

    def test_validate_complete_synthetic_csv_exports(self):
        """Read real CSVs, check all hashes and the full 45x7x30x7 baseline design.

        This fixture is artificial and much narrower than the real controlled
        schema. Its canonical IDs deliberately reuse cross-map and E0 outcomes.
        """
        import json
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);inputs=root/'inputs';exports=root/'exports';inputs.mkdir();exports.mkdir();(exports/'histories').mkdir()
            m=pd.MultiIndex.from_product([range(45),[1],ac.SEEDS,[f'C{i}' for i in range(7)],ac.STRATEGIES],names=['row','col','sensor_seed','corruption_id','strategy']).to_frame(index=False)
            m['epsilon_id']='E0';m['group']='B';m['request_id']=['request-'+str(i) for i in range(len(m))]
            canon=m.strategy.replace({'S5':'S3','S7':'S2'})
            canon=canon.mask(canon.eq('S3')&m.corruption_id.eq('C0'),'S1')
            canon_map=m.corruption_id.mask(canon.isin(['S1','S4','S6']),'C0')
            m['source_episode_id']=m.row.astype(str)+'-'+m.sensor_seed.astype(str)+'-'+canon_map+'-'+canon
            a=m.assign(result_available=True,execution_status='completed',success=True,distance_to_detection=1000.,search_budget=20000.,failure_class='success',termination_reason='detected',belief_is_operational=m.strategy.ne('S6'),target_cell_observation_count=1,first_target_region_entry_distance=10.)
            e=a.drop_duplicates('source_episode_id').rename(columns={'source_episode_id':'episode_id'})
            h=e[['episode_id','belief_is_operational']].assign(ordinal=0)
            r=h.copy()
            t=m[ac.CONDITION].drop_duplicates()
            m.to_csv(inputs/'manifest.csv',index=False);t.to_csv(inputs/'matched_targets.csv',index=False)
            files={'analysis_results.csv':a,'episode_results.csv':e,'execution_status.csv':e[['episode_id','execution_status']],
                   'histories/belief_diagnostics.csv':h,'histories/region_history.csv':r}
            for name,frame in files.items(): frame.to_csv(exports/name,index=False)
            hashes={name:ac.digest(exports/name) for name in files}
            config=dict(experiment_id='x',sensor_seeds=ac.SEEDS,file_sha256={name:ac.digest(inputs/name) for name in ['manifest.csv','matched_targets.csv']})
            audit=dict(status='passed',experiment_id='x',manifest_digest='m',file_sha256=hashes,analysis_requests=len(a),physical_episodes=len(e),termination_counts={'detected':len(e)},history_counts={'belief_checkpoints':len(h),'region_history':len(r)})
            summary=dict(purpose='full_controlled',experiment_id='x',manifest_digest='m',file_sha256=hashes,completed_analysis_requests=len(a),completed_physical_episodes=len(e))
            (inputs/'experiment_config.json').write_text(json.dumps(config));(exports/'export_summary.json').write_text(json.dumps(summary));(root/'audit.json').write_text(json.dumps(audit))
            actual=ac.validate(inputs,exports,root/'audit.json')
            self.assertEqual(len(actual[0]),66150)
            self.assertLess(len(actual[1]),len(actual[0]))

    def test_analysis_pipeline_synthetic(self):
        """Exercise tables, plots and output checksums with a small balanced mock export.

        Validation of actual CSVs is a separate concern; the loader is mocked.
        """
        seeds=ac.SEEDS
        z=fixture(seeds=seeds,coords=(1,2),maps=tuple(f'C{i}' for i in range(7)),strategies=tuple(ac.STRATEGIES))
        z['group']='B';z['requested_label']='T1';z['belief_is_operational']=z.strategy.ne('S6')
        z['corruption_family']=z.corruption_id.map(dict(C0='spatial_displacement',C1='spatial_displacement',C2='spatial_displacement',C3='incorrect_confidence',C4='incorrect_confidence',C5='incorrect_relative_weighting',C6='incorrect_relative_weighting'))
        z['corrupted_region_mass']=.1;z['corrupted_probability']=.01
        for col in ['map_total_variation','map_jensen_shannon_divergence_bits','map_lost_reference_mass','map_entropy_change_bits','map_regional_spearman']:z[col]=z.corruption_id.str[1:].astype(float)/10
        for col in ['initial_target_region_rank','final_target_region_rank']:z[col]=6
        for col in ['initial_target_region_probability','final_target_region_probability','initial_target_probability','final_target_probability']:z[col]=.1
        z['first_target_region_selection_distance']=0.;z['first_target_region_entry_distance']=10.;z['first_target_cell_observation_distance']=500.
        z['target_cell_observation_count']=np.where(z.success & z.sensor_seed.eq(seeds[-1]),2,1);z['target_region_selection_count']=1;z['distance_traveled']=z.distance_to_detection.fillna(20000.)
        # E0 aliases refer to the same physical source.
        for s,alias in [('S5','S3'),('S7','S2')]:
            ref=z[z.strategy.eq(alias)].copy();ref['strategy']=s
            z=pd.concat([z[~z.strategy.eq(s)],ref],ignore_index=True)
        f=z[z.strategy.isin(['S5','S7'])].copy()
        extras=[]
        for eps in ac.EPS[1:]:
            g=f.copy();g['epsilon_id']=eps;g['source_episode_id']=g.source_episode_id+'-'+eps;extras.append(g)
        b=pd.concat([z,*extras],ignore_index=True)
        a=pd.concat([b,b.assign(group='A'),b[b.strategy.isin(['S5','S7','S2','S3'])].assign(group='C')],ignore_index=True)
        e=b.drop_duplicates('source_episode_id').rename(columns={'source_episode_id':'episode_id'}).copy()
        h=pd.concat([e[['episode_id','belief_is_operational']].assign(ordinal=i,total_distance=d,target_region_rank=rank,target_region_probability=.1,target_cell_probability=.01) for i,d,rank in [(0,0.,6),(1,500.,4)]],ignore_index=True)
        r=e[['episode_id']].assign(ordinal=0,region_id='R1',completed=True)
        audit=dict(experiment_id='synthetic',scientific_sha256='synthetic')
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'execution').mkdir();audit_path=root/'audit.json';audit_path.write_text('{}')
            out=root/'analysis'
            with patch.object(ac,'validate',return_value=(a,e,h,r,audit,{})):
                ac.run(root/'execution'/'inputs',root/'execution'/'exports',audit_path,out,repetitions=100)
            self.assertTrue((out/'analysis_summary.json').exists())
            self.assertTrue((out/'plots'/'detection_curves.pdf').exists())
            summary=pd.read_csv(out/'aggregated'/'strategy_totals.csv')
            self.assertEqual(len(summary),42)
            self.assertTrue(summary[summary.population.eq('pilot3')].success_rate_lo.isna().all())
            with self.assertRaises(ValueError):ac.run(root/'execution'/'inputs',root/'execution'/'exports',audit_path,out,100)

if __name__=='__main__':unittest.main()
