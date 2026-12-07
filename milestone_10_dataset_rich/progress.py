"""只读已完成的原子row.json，显示进度；不导入planner。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = [json.loads(p.read_text()) for p in (HERE/'attempts').glob('phi_*/init_*/row.json')]
counts = {}
for row in rows: counts[row['phi_seed']] = counts.get(row['phi_seed'],0)+1
phi_count = sum(n==3 for n in counts.values())
valid = sum(r['valid'] for r in rows)
state = HERE/'full/progress.json'
phase = json.loads(state.read_text())['phase'] if state.exists() else 'starting'
print(f'已完成 {len(rows)}/1800 次；φ {phi_count}/600；有效 {valid}；失败 {len(rows)-valid}；阶段 {phase}')
gate = HERE/'smoke/gate.json'
if gate.exists():
    info = json.loads(gate.read_text())
    print(f'冒烟 {info["valid"]}/{info["attempts"]} 有效，{info["decision"]}')
