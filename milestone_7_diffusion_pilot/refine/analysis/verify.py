"""复核解析缩放、迭代记录与旧结果一致性；不运行优化器。"""
import csv
import hashlib
import json
import numpy as np
import run_analysis as r


def main():
    protocol=json.loads((r.HERE/'PROTOCOL.json').read_text())
    assert r.inventory()==json.loads((r.HERE/'protected_before.json').read_text())
    for path,digest in protocol['source_sha256'].items():
        assert hashlib.sha256((r.ROOT/path).read_bytes()).hexdigest()==digest
    data=r.load(r.HERE/'val_inputs.npz'); assert set(data['split'])=={'val'}
    rows=json.loads((r.HERE/'scaling_results.json').read_text())
    original=r.load(r.REFINE/'A_samples.npz')
    saved=r.load(r.HERE/'scaled_trajectories.npz')
    a=json.loads((r.REFINE/'A_results.json').read_text())
    for i,row in enumerate(rows):
        j=int(np.flatnonzero((original['phi_seed']==row['phi_seed'])&(original['method']==row['method'])&(original['sample_id']==row['sample_id'])).item())
        xy=original['values'][j,:100].reshape(50,2)
        value=saved['values'][i]; q=value[:100].reshape(50,2)
        np.testing.assert_array_equal(q[[0,1,49]],xy[[0,1,49]])
        if row['variant']=='raw':
            np.testing.assert_array_equal(q,xy)
            np.testing.assert_allclose(row['max_speed_before_scaling'],a[j]['max_speed'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(row['max_acceleration_before_scaling'],a[j]['max_abs_acceleration_component'],rtol=0,atol=1e-12)
        else:
            np.testing.assert_array_equal(q[2:-1],(.25*xy[1:-2]+.5*xy[2:-1]+.25*xy[3:]))
        v,u=r.helper.reconstruct(q,float(value[100]))
        assert np.linalg.norm(v,axis=1).max()<=1+1e-12 and abs(u[:-1]).max()<=1+1e-12
        expected=max(1.,row['max_speed_before_scaling'],np.sqrt(row['max_acceleration_before_scaling']))
        assert expected==row['scale_factor']
        assert abs(row['E_variant']-row['E_scaled'])<1e-12
    results=json.loads((r.HERE/'convergence_results.json').read_text())
    assert len(results)==60 and all(sum(x['group']==g for x in results)==20 for g in r.GROUPS)
    differences=[]; trace_count=0; callback_audit=[]
    for row in results:
        assert row['attempt_count']==1
        if row.get('error'): continue
        directory=r.HERE/'runs'/f'phi_{row["phi_seed"]:03d}'/f'group_{row["group"]}'
        with (directory/'convergence.csv').open() as f: trace=list(csv.DictReader(f))
        measured=[x for x in trace if x['event']!='final']
        callbacks=[x for x in trace if x['event']=='callback']
        assert len(callbacks)==row['callback_count']
        assert [int(x['iteration']) for x in callbacks]==list(range(1,row['callback_count']+1))
        # callback计数不保证等于SLSQP内部nit；不伪造缺失的内部编号。
        callback_audit.append(dict(phi_seed=row['phi_seed'],group=row['group'],callback_count=row['callback_count'],
            solver_nit=row['iterations'],difference=row['iterations']-row['callback_count'],first_hit_callback=row.get('first_hit_iteration')))
        assert measured[0]['event']=='initial' and int(measured[0]['iteration'])==0
        assert trace[-1]['event']=='final'
        for x in trace:
            relative=abs(float(x['tf'])-row['tf'])/abs(row['tf'])
            met=(float(x['max_equality_residual'])<=.001 and float(x['max_inequality_violation'])<=.001 and relative<=.01)
            assert met==(x['criterion_met']=='True')
            assert float(x['elapsed_optimizer_excluding_logging_seconds'])<=float(x['elapsed_optimizer_wall_seconds'])+1e-12
        hits=[x for x in measured if x['criterion_met']=='True']
        assert bool(hits)==row['criterion_reached']
        if hits:
            assert int(hits[0]['iteration'])==row['first_hit_iteration']
            assert float(hits[0]['elapsed_optimizer_excluding_logging_seconds'])==row['first_hit_excluding_logging_seconds']
        for key in ('tf_difference_from_previous','max_state_difference_from_previous','max_control_difference_from_previous'):
            differences.append(abs(row[key]))
        trace_count+=len(trace)
    report=dict(scaling_rows_checked=len(rows),convergence_runs_checked=len(results),iteration_records=trace_count,
        all_checks_passed=True,old_files_unchanged=True,source_hashes_match=True,
        max_final_difference_from_previous=max(differences),test_used=False,train_used=False,
        iteration_unit='sequential callback updates; solver nit retained separately',
        callback_count_differs_from_solver_nit=[a for a in callback_audit if a['difference']!=0])
    r.write_csv(r.HERE/'callback_count_audit.csv',callback_audit)
    r.write_json(r.HERE/'verification.json',report)
    print(json.dumps(report))


if __name__=='__main__': main()
