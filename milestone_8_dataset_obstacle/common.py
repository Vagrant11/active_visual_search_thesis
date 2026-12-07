"""M8配置适配；复用M6字段、M5初猜及原planner/harness。"""
from runtime import HERE,ROOT
import ast
import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from milestone_3.experiment import Environment
from milestone_4.scene_manifest import GRID_SIZE,SIGMA,BACKGROUND,LAYOUTS,scene_grid,gaussian_density,state_feasible
from milestone_5_init_sensitivity.common import (SCENE,FORMAL,make_guess,replace_positions,geometry_audit,
    bounds_from_grid,node_distance,distribution_summary,route_side)

M6=ROOT/'milestone_6_dataset_pilot'
tree=ast.parse((M6/'common.py').read_text())
constants={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
    and node.targets[0].id in ('TOTAL_PHI','SPLIT_SEED','PLOT_SEED','NODES','GAMMA')}
globals().update(constants)
N_INITIALIZATIONS=5
CENTER_BOUNDS=tuple(json.loads((M6/'config.json').read_text())['center_bounds'])


def reuse(path,name,scope,change_init_count=False):
    # 提取旧函数原AST，避免导入旧runtime并写入旧缓存；仅aggregate的3改为5。
    parsed=ast.parse(Path(path).read_text())
    node=copy.deepcopy(next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name==name))
    if change_init_count:
        changed=[]
        class InitialCount(ast.NodeTransformer):
            def visit_Call(self,call):
                if isinstance(call.func,ast.Name) and call.func.id=='range' and len(call.args)==1 and isinstance(call.args[0],ast.Constant) and call.args[0].value==3:
                    call.args=[ast.Name(id='N_INITIALIZATIONS',ctx=ast.Load())]; changed.append(True)
                return self.generic_visit(call)
        node=InitialCount().visit(node)
        assert len(changed)==1
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope[name]


def environment():
    result=Environment(obstacles=LAYOUTS['B'])
    frozen=json.loads((FORMAL/'config.json').read_text())
    scene=next(s for s in frozen['frozen_manifest']['candidate_manifest']['scenes'] if s['scene_id']==SCENE)
    assert [asdict(o) for o in result.obstacles]==scene['obstacles']
    return result


def draw_center(seed,env):
    # 在M6同一方框中拒绝禁行区，得到自由区域上的均匀中心；不是求解重试。
    rng=np.random.default_rng(seed)
    proposals=0
    while True:
        center=rng.uniform(*CENTER_BOUNDS,size=2); proposals+=1
        if state_feasible(center,env): return center,proposals


def prior(seed):
    env=environment()
    points,free=scene_grid(env)
    center,_=draw_center(seed,env)
    phi=gaussian_density(points,free,center,SIGMA,BACKGROUND)
    return env,points,free,center,phi


def guess(seed,init_id):
    assert 0<=init_id<N_INITIALIZATIONS
    # 前三组与M6完全相同；第二对扰动用不重复的400…799号种子。
    init_seed=None if init_id==0 else (2*seed+init_id-1 if init_id<=2 else 2*(seed+TOTAL_PHI)+init_id-3)
    waypoints,xy,group=make_guess(NODES,init_seed)
    return init_seed,waypoints,xy,group


def inventory():
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for name in ('milestone_3','milestone_4','milestone_5_init_sensitivity','milestone_6_dataset_pilot','milestone_7_diffusion_pilot','external')
        for p in sorted((ROOT/name).rglob('*')) if p.is_file()}


def configuration():
    env=environment()
    paths=[M6/'common.py',M6/'run_dataset.py',M6/'summarize.py',ROOT/'milestone_5_init_sensitivity/common.py',
        ROOT/'milestone_3/planner.py',ROOT/'milestone_4/scene_manifest.py',ROOT/'milestone_4/analyze_pilot.py']
    return dict(total_phi=TOTAL_PHI,phi_seeds=list(range(TOTAL_PHI)),center_bounds=CENTER_BOUNDS,
        center_sampling='uniform proposals with RNG(phi_seed), reject points within/on planner collision disks',
        support='M4 scene_grid: outside conservative enclosing collision disks; zero rectangle and clearance-region mass',
        layout='B',M5_reference_scene=SCENE,environment=asdict(env),collision_disks=env.collision_disks.tolist(),
        grid_size=GRID_SIZE,sigma=SIGMA,background=BACKGROUND,gamma=GAMMA,nodes=NODES,basis_counts=basis_counts(),
        split_seed=SPLIT_SEED,split_by_phi=splits().tolist(),plot_seed=PLOT_SEED,
        initializations=['default','lower_right seed 2*phi','upper_left seed 2*phi+1',
            'lower_right seed 2*(phi+200)','upper_left seed 2*(phi+200)+1'],
        n_initializations=N_INITIALIZATIONS,cutoff='own tf, exact tf endpoint included',parallel=False,attempts_per_run=1,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


# 字段和输入保存直接沿用M6；这些函数在本模块命名空间使用新prior/guess/HERE。
for name in ('write_json','splits','basis_counts','run_directory','new_row','input_path','prepare_inputs','empty_arrays','csv_write'):
    reuse(M6/'common.py',name,globals())
