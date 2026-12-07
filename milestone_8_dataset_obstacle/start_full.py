"""启动或断点续跑：独立会话，nohup + caffeinate -i，日志追加。"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'full'
PYTHON = '/opt/miniconda3/envs/erg/bin/python'


def main():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT/'COMPLETE.json').exists():
            print('Already complete; no solves restarted.')
            return
        state = OUTPUT/'launcher.json'
        if state.exists():
            old = json.loads(state.read_text())
            try:
                os.killpg(old['process_group'], 0)
            except ProcessLookupError:
                pass
            else:
                print(f"Existing process group {old['process_group']} is still alive; not launching another runner.")
                return
        command = ['/usr/bin/nohup', '/usr/bin/caffeinate', '-i', PYTHON, '-u', '-B', str(HERE/'full_runner.py')]
        with (OUTPUT/'run.log').open('ab', buffering=0) as log:
            log.write(('\nSTART/RESUME ' + datetime.now(timezone.utc).isoformat() + '\n').encode())
            p = subprocess.Popen(command, cwd=HERE.parent, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        info = dict(pid=p.pid, process_group=p.pid, command=command, log=str(OUTPUT/'run.log'))
        tmp = OUTPUT/'launcher.json.tmp'
        tmp.write_text(json.dumps(info, indent=2) + '\n')
        tmp.replace(state)
        print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
