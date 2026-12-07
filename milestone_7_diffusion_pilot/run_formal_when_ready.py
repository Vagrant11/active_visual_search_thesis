"""仅编排：等待全量完成，校验，再调用单文件正式实验；任何失败都停止。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FULL = ROOT/'milestone_6_dataset_pilot/full'
AI = '/opt/miniconda3/envs/ai/bin/python'
started = time.time()
print('Waiting for full/COMPLETE.json; no training until full data passes verification.', flush=True)
while not (FULL/'COMPLETE.json').exists():
    time.sleep(30)
    if (FULL/'progress.json').exists():
        progress = json.loads((FULL/'progress.json').read_text())
        print(f"Waiting: {progress['completed']}/600 attempts finished.", flush=True)
subprocess.run([AI,'-B',str(HERE/'verify_artifacts.py'),'--full-data'],cwd=ROOT,check=True)
subprocess.run([AI,'-B',str(HERE/'pilot.py'),'--phase','formal'],cwd=ROOT,check=True)
subprocess.run([AI,'-B',str(HERE/'verify_artifacts.py'),'--full-data','--phase','formal'],cwd=ROOT,check=True)
(HERE/'pipeline_complete.json').write_text(json.dumps(dict(completed=True,wall_seconds=time.time()-started),indent=2)+'\n')
print('FORMAL PIPELINE COMPLETE, all data/model/protected-file checks passed.', flush=True)
