"""Initialization and analysis helpers; reuse the existing solver/evaluator."""
import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from milestone_3.experiment import Environment, evaluate
from milestone_4.analyze_pilot import (
    entropy_nats, first_seen_grid, trajectory_length, weighted_detection_stats)
from visibility import EPS, RectangleObstacle, segment_intersects_rect

SCENE = 'cx0.25_cy0.25_layoutB'
GAMMA = 0.05
SEEDS = tuple(range(10))
JITTER = 0.10
FORMAL = ROOT/'milestone_4/results/formal'
REFERENCE = FORMAL/'plans'/f'{SCENE}__gamma_{GAMMA:g}__oracle'
TIMING_FIELDS = ('optimization_seconds', 'planning_seconds_including_compile')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    def safe(item):
        if isinstance(item,dict):
            return {k:safe(v) for k,v in item.items()}
        if isinstance(item,(list,tuple)):
            return [safe(v) for v in item]
        if isinstance(item,float) and not np.isfinite(item):
            return str(item)  # Preserve nonfinite solver diagnostics explicitly.
        return item
    Path(path).write_text(json.dumps(safe(value), indent=2, allow_nan=False)+'\n')


def protected_inventory():
    return {str(p.relative_to(ROOT)):sha(p)
            for name in ('milestone_3','milestone_4','external')
            for p in sorted((ROOT/name).rglob('*')) if p.is_file()}


def original_waypoints():
    """Read the literal from the unchanged planner instead of duplicating it."""
    tree = ast.parse((ROOT/'milestone_3/planner.py').read_text())
    plan = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='plan')
    assignment = next(node for node in plan.body if isinstance(node,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='waypoints' for t in node.targets))
    return np.asarray(ast.literal_eval(assignment.value.args[0]), dtype=float)


def make_guess(nodes, seed=None):
    waypoints = original_waypoints().copy()
    group = 'baseline' if seed is None else ('lower_right' if seed % 2 == 0 else 'upper_left')
    if seed is not None:
        if seed % 2:
            waypoints[1:-1] = waypoints[1:-1, ::-1]
        waypoints[1:-1] += np.random.default_rng(seed).uniform(
            -JITTER, JITTER, size=waypoints[1:-1].shape)
    xy = np.column_stack([np.interp(np.linspace(0,len(waypoints)-1,nodes),
                                   np.arange(len(waypoints)),waypoints[:,i]) for i in (0,1)])
    return waypoints, xy, group


def replace_positions(initial, xy, array_constructor):
    """Change only positions in the SAME dict subsequently flattened by plan()."""
    states = np.asarray(initial['x']).copy()
    if states[:,:2].shape != xy.shape:
        raise ValueError('Initial shape mismatch')
    states[:,:2] = xy
    initial['x'] = array_constructor(states)


def load_inputs():
    config = json.loads((FORMAL/'config.json').read_text())
    manifest = config['frozen_manifest']
    scene = next(s for s in manifest['candidate_manifest']['scenes'] if s['scene_id']==SCENE)
    environment = Environment(obstacles=tuple(RectangleObstacle(**o) for o in scene['obstacles']))
    invariant = manifest['planner_and_evaluation_invariants']
    assert environment.budget == invariant['budget_seconds']
    assert environment.observation_dt == invariant['observation_dt_seconds']
    assert environment.camera.sensing_radius == invariant['camera_range']
    assert environment.camera.fov_degrees == invariant['camera_fov_degrees']
    for name,expected in config['source_sha256'].items():
        assert sha(ROOT/name)==expected, f'Frozen source differs: {name}'
    with np.load(FORMAL/'inputs'/f'{SCENE}.npz',allow_pickle=False) as data:
        inputs = {k:data[k].copy() for k in data.files}
    assert hashlib.sha256(inputs['oracle'].tobytes()).hexdigest()==manifest['prior_sha256_by_scene'][SCENE]['oracle']
    result = json.loads((REFERENCE/'result.json').read_text())
    for name in ('trajectory.npz','diagnostics.json','first_seen_grid.npz','exact_metrics.json','episodes.csv','sampled_metrics.json'):
        assert sha(REFERENCE/name)==result['artifact_sha256'][name], name
    return config,manifest,environment,inputs


def bounds_from_grid(points):
    bounds=[]
    for d in (0,1):
        axis=np.unique(points[:,d]);step=axis[1]-axis[0]
        bounds.append((float(axis[0]-step/2),float(axis[-1]+step/2)))
    return np.asarray(bounds)


def geometry_audit(xy, environment, bounds):
    finite = bool(np.isfinite(xy).all())
    if not finite:
        return dict(finite=False,out_of_bounds=None,intersects_rectangle=None,
                    intersects_collision_disk=None,min_collision_disk_clearance=None)
    segments=list(zip(xy[:-1],xy[1:]))
    intersects=any(segment_intersects_rect(tuple(a),tuple(b),o)
                   for a,b in segments for o in environment.obstacles)
    clearances=[]
    for cx,cy,radius in environment.collision_disks:
        center=np.array([cx,cy])
        for a,b in segments:
            delta=b-a;squared=float(delta@delta)
            fraction=float(np.clip((center-a)@delta/squared,0,1)) if squared else 0.
            clearances.append(float(np.linalg.norm(a+fraction*delta-center)-radius))
    clearance=min(clearances) if clearances else None
    return dict(finite=True,out_of_bounds=bool(((xy<bounds[:,0])|(xy>bounds[:,1])).any()),
                intersects_rectangle=bool(intersects),
                intersects_collision_disk=bool(clearance is not None and clearance<=0),
                min_collision_disk_clearance=clearance)


def route_side(xy, environment):
    """Classify all crossings of x+y=cx+cy; retain mixed/ambiguous routes."""
    if not np.isfinite(xy).all():
        return {'side':'nonfinite','crossings':[]}
    assert len(environment.obstacles)==1
    obstacle=environment.obstacles[0]
    center=np.array([(obstacle.xmin+obstacle.xmax)/2,(obstacle.ymin+obstacle.ymax)/2])
    signed=(xy-center).sum(axis=1)
    crossings=[]
    for k,(a,b) in enumerate(zip(xy[:-1],xy[1:])):
        sa,sb=signed[k:k+2]
        if abs(sa)<=EPS and abs(sb)<=EPS:
            candidates=[a,b]
        elif abs(sa)<=EPS:
            candidates=[a]
        elif abs(sb)<=EPS:
            candidates=[b]
        elif sa*sb<0:
            candidates=[a+(-sa/(sb-sa))*(b-a)]
        else:
            candidates=[]
        for q in candidates:
            if crossings and np.linalg.norm(q-np.array(crossings[-1]['xy']))<=EPS:
                continue
            offset=q[0]-center[0]
            side='lower_right' if offset>EPS else ('upper_left' if offset < -EPS else 'through_center')
            crossings.append(dict(segment=k,xy=q.tolist(),side=side))
    sides={c['side'] for c in crossings}
    label=next(iter(sides)) if len(sides)==1 else ('mixed' if sides else 'no_crossing')
    return {'side':label,'crossings':crossings}


def node_distance(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2:
        raise ValueError('Expected matching N x 2 arrays')
    return float(np.mean(np.linalg.norm(a-b,axis=1)))


def distribution_summary(values):
    values=[float(x) for x in values if x is not None and np.isfinite(x)]
    return dict(n=len(values),min=min(values) if values else None,max=max(values) if values else None,
                mean=float(np.mean(values)) if values else None,
                std_population_ddof0=float(np.std(values,ddof=0)) if values else None)


def evaluate_cutoffs(policy,environment,inputs,directory):
    metrics={}
    for name,budget in [('tf',policy['tf']),('15s',environment.budget)]:
        # Reuse the original time-grid and exact-budget-endpoint semantics.
        replay_environment=replace(environment,budget=float(budget))
        first=first_seen_grid(policy,replay_environment,inputs['points'],inputs['free_mask'])
        np.savez_compressed(directory/f'first_seen_{name}.npz',first_seen=first)
        stats=weighted_detection_stats(first,inputs['oracle'])
        metrics.update({f'{k}_{name}':v for k,v in stats.items()})
        metrics[f'cutoff_{name}']=float(budget)
    return metrics


def baseline_evaluation(policy,environment,inputs,manifest,first):
    """Reproduce M4's packaging around its original evaluation functions."""
    exact={}
    for prefix,weights in [('exact',inputs['oracle']),('uniform',inputs['free_mask']/inputs['free_mask'].sum())]:
        exact.update({f'{prefix}_{k}':v for k,v in weighted_detection_stats(first,weights).items()})
    exact.update(trajectory_length=trajectory_length(policy['states']),
                 prior_entropy_nats=entropy_nats(inputs['oracle']),
                 visible_free_fraction=exact['uniform_detection_probability'],
                 oracle_probability_mass_covered=exact['exact_detection_probability'])
    episodes,sampled=[],[]
    for seed in manifest['final_evaluation_sampling']['seeds']:
        rows,summary=evaluate(policy,environment,inputs[f'targets_seed_{seed}'])
        episodes.extend(dict(seed=seed,**r) for r in rows)
        count=sum(r['success'] for r in rows)
        summary.update(success_count=count,timeout_count=len(rows)-count,timeout_rate=1-summary['success_rate'])
        sampled.append(dict(seed=seed,planned_episodes=manifest['final_evaluation_sampling']['targets_per_seed'],**summary))
    return exact,episodes,sampled
