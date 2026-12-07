"""冒烟/全量数据一致性核查，不进行新规划。"""
from runtime import HERE,ROOT
import argparse
import csv
import hashlib
import json
import numpy as np
from common import (M6,N_INITIALIZATIONS,NODES,TOTAL_PHI,environment,prior,guess,state_feasible,inventory,splits,write_json)
from milestone_4.analyze_pilot import weighted_detection_stats


def verify(phase):
    output=HERE/phase
    assert (output/'COMPLETE.json').exists()
    config=json.loads((HERE/'config.json').read_text())
    for path,expected in config['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
    assert inventory()==json.loads((HERE/'protected_before.json').read_text())
    with (output/'index.csv').open() as f:rows=list(csv.DictReader(f))
    with np.load(output/'dataset.npz',allow_pickle=False) as archive:
        data={k:archive[k].copy() for k in archive.files}
    count=5 if phase=='smoke' else TOTAL_PHI
    assert len(rows)==len(data['tf'])==count*N_INITIALIZATIONS
    assert set(data['phi_seed'])==set(range(count)) and set(data['init_id'])==set(range(5))
    with np.load(M6/'smoke/dataset.npz',allow_pickle=False) as original:
        assert set(original.files)<=set(data),'M6 schema field missing'
    env=environment()
    assert np.array_equal(data['collision_disks'],env.collision_disks)
    assert data['positions'].shape==(count*5,50,2) and data['controls'].shape==(count*5,50,2)
    source_states=[]
    for i,row in enumerate(rows):
        seed=int(row['phi_seed']);init=int(row['init_id'])
        _,points,free,center,phi=prior(seed)
        np.testing.assert_array_equal(data['phi_grid'][i].ravel(),phi)
        np.testing.assert_array_equal(data['center'][i],center)
        assert state_feasible(center,env) and abs(phi.sum()-1)<1e-12 and np.all(phi[~free]==0)
        assert data['split'][i]==splits()[seed] and data['attempt_count'][i]==1
        np.testing.assert_array_equal(data['initial_positions'][i],guess(seed,init)[2])
        assert data['npz_row'][i]==i and int(row['npz_row'])==i
        directory=HERE/row['artifact_directory']
        with np.load(directory/'arrays.npz',allow_pickle=False) as raw:
            np.testing.assert_array_equal(data['phi_k'][i],raw['phi_k'])
            for key in ('positions','velocities','controls','initial_positions','first_seen_grid'):
                np.testing.assert_array_equal(data[key][i],raw[key])
            if 'initial_velocities' in raw:
                np.testing.assert_array_equal(raw['initial_velocities'],0)
                np.testing.assert_array_equal(raw['initial_controls'],0)
                assert float(raw['initial_tf'])==10
                source_states.append((raw['initial_state'].tolist(),raw['terminal_state'].tolist()))
        if data['valid'][i]:
            assert data['solver_success'][i] and data['has_trajectory'][i] and data['detection_evaluated'][i]
            assert np.isfinite(data['positions'][i]).all()
            diag=json.loads((directory/'diagnostics.json').read_text())
            assert diag['max_equality_residual']<=1e-5 and diag['max_inequality_violation']<=1e-6
            stats=weighted_detection_stats(data['first_seen_grid'][i].ravel(),phi)
            assert stats['detection_probability']==data['detection_probability_tf'][i]
            assert stats['weighted_mean_t_find']==data['weighted_mean_t_find_tf'][i]
        else:
            assert not data['detection_evaluated'][i]
            assert np.isnan(data['detection_probability_tf'][i]) and np.isnan(data['weighted_mean_t_find_tf'][i])
    assert all(s==source_states[0] for s in source_states)
    with (output/'within_phi_pairs.csv').open() as f:pairs=list(csv.DictReader(f))
    assert len(pairs)==count*10
    valid_pairs=sum(p['both_valid']=='True' for p in pairs)
    if phase=='smoke':
        assert not (HERE/'full').exists()
        assert len(list((HERE/'inputs').glob('phi_*.npz')))==5
        assert len(list((HERE/'attempts').glob('phi_*/init_*/started.json')))==25
    result=dict(phase=phase,phi_count=count,attempts=len(rows),valid=int(data['valid'].sum()),
        pair_count=len(pairs),both_valid_pairs=valid_pairs,free_grid_cells=int(data['free_mask'].sum()),
        M6_schema_preserved=True,initial_states_unchanged=True,source_hashes_match=True,
        old_files_unchanged=True,normalization_and_support_passed=True,no_retry=True,
        full_started=(HERE/'full').exists())
    write_json(output/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','full'],default='smoke')
    verify(p.parse_args().phase)
