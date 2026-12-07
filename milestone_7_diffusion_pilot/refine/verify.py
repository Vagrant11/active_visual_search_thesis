"""核对已保存的注入和残差证据；不重新采样、不重新求解。"""
import json
import numpy as np
import experiment as e


def main():
    data=e.load(e.HERE/'train_val.npz')
    samples=e.load(e.HERE/'A_samples.npz')
    protocol=json.loads((e.HERE/'PROTOCOL.json').read_text())
    selections={r['phi_seed']:r for r in json.loads((e.HERE/'B_selection.json').read_text())}
    assert len(protocol['jobs'])==160
    assert {(r['phi_seed'],r['group']) for r in protocol['jobs']}=={(int(p),g) for p in protocol['val_phi'] for g in range(1,9)}
    checked=[]; baseline=[]; breakdown=[]
    for path in sorted((e.HERE/'B_runs').glob('phi_*/group_*/result.json')):
        row=json.loads(path.read_text())
        group=row['group'];phi=row['phi_seed']
        assert row['attempt_count']==1
        if row.get('error'):
            checked.append(dict(phi_seed=phi,group=group,status='recorded_failure',error=row['error']))
            continue
        initial=e.load(path.parent/'initial.npz')
        constraints=e.load(path.parent/'initial_constraints.npz')
        x,u,tf=initial['x'],initial['u'],float(initial['tf'])
        assert x.shape==(50,4) and u.shape==(50,2)
        if group==1:
            source=int(np.flatnonzero((data['phi_seed']==phi)&(data['init_id']==0))[0])
            np.testing.assert_array_equal(x[:,:2],data['initial_positions'][source])
        else:
            method='diffusion' if group in (2,3,4) else ('regression' if group in (5,6) else 'nearest_neighbor')
            sid=selections[phi]['sample_id'] if group==4 else 0
            i=int(np.flatnonzero((samples['phi_seed']==phi)&(samples['method']==method)&(samples['sample_id']==sid)).item())
            y=samples['values'][i]
            np.testing.assert_array_equal(x[:,:2],y[:100].reshape(50,2))
            if group in (3,4,6,8):
                assert tf==y[100]
                if group==8:
                    nearest=int(samples['nearest_local_row'][i])
                    assert data['split'][nearest]=='train' and data['valid'][nearest]
                    np.testing.assert_array_equal(x[:,2:],data['velocities'][nearest])
                    np.testing.assert_array_equal(u,data['controls'][nearest])
                else:
                    # 从实际注入状态检查离散关系，特别检查末端速度与未识别控制。
                    np.testing.assert_allclose(x[1:,:2],x[:-1,:2]+tf/50*x[:-1,2:],atol=2e-15,rtol=0)
                    np.testing.assert_allclose(x[1:,2:],x[:-1,2:]+tf/50*u[:-1],atol=2e-15,rtol=0)
                    np.testing.assert_array_equal(x[-1,2:],0)
                    np.testing.assert_array_equal(u[-1],0)
        if group in (1,2,5,7):
            np.testing.assert_array_equal(x[:,2:],0)
            np.testing.assert_array_equal(u,0)
            assert tf==10.
        eq,ineq=constraints['equality'],constraints['inequality_scipy_ge_zero']
        assert row['initial_max_equality_residual']==float(abs(eq).max())
        assert row['initial_max_inequality_violation']==float(max(0,-ineq.min()))
        # 残差向量的维度证实动力学/端点以及所有附加不等式均被包含。
        assert eq.shape==(204,) and ineq.shape==(353,)
        # 原planner的约束拼接顺序；只拆分已保存向量，不另写约束函数。
        violation=lambda a:float(max(0,-np.min(a)))
        breakdown.append(dict(phi_seed=phi,group=group,
            start_state_max_residual=float(abs(eq[:4]).max()),dynamics_max_residual=float(abs(eq[4:200]).max()),
            end_state_max_residual=float(abs(eq[200:]).max()),
            E_violation=violation(ineq[:1]),control_violation=violation(ineq[2:102]),
            workspace_violation=violation(ineq[102:302]),speed_squared_violation=violation(ineq[302:352]),
            duration_violation=violation(ineq[[1,352]])))
        final=e.load(path.parent/'trajectory.npz')
        if group==1:
            baseline.append(dict(phi_seed=phi,tf_absolute_difference=float(abs(final['tf']-data['tf'][source])),
                positions_max_absolute_difference=float(abs(final['states'][:,:2]-data['positions'][source]).max()),
                velocities_max_absolute_difference=float(abs(final['states'][:,2:]-data['velocities'][source]).max()),
                controls_max_absolute_difference=float(abs(final['controls']-data['controls'][source]).max())))
        distance=float(np.linalg.norm(x[:,:2]-final['states'][:,:2],axis=1).mean())
        assert distance==row['initial_to_final_mean_node_distance']
        checked.append(dict(phi_seed=phi,group=group,status='passed'))
    assert e.inventory()==json.loads((e.HERE/'protected_before.json').read_text())
    result=dict(finished_checked=len(checked),total_expected=160,all_completed=len(checked)==160,
                checks_passed=True,protected_unchanged=True,test_used=False,records=checked)
    e.write_csv(e.HERE/'default_vs_saved_ETO.csv',baseline)
    e.write_csv(e.HERE/'B_initial_constraint_breakdown.csv',breakdown)
    result['default_solutions_match_saved_exactly']=all(all(v==0 for k,v in r.items() if k!='phi_seed') for r in baseline)
    e.write_json(e.HERE/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':
    main()
