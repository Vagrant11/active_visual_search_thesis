"""nohup + caffeinate -i + 独立会话；同一命令用于首次启动与续跑。"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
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
        if (OUTPUT/'STOPPED.json').exists():
            print('Stopped: smoke valid rate <80%; no automatic retries. See smoke/gate.json and full/run.log.')
            return
        state = OUTPUT/'launcher.json'
        if state.exists():
            old = json.loads(state.read_text())
            try: os.killpg(old['process_group'],0)
            except ProcessLookupError: pass
            else:
                print(f'Process group {old["process_group"]} is still alive; no duplicate launch.')
                return
        command = ['/usr/bin/nohup','/usr/bin/caffeinate','-i',PYTHON,'-u','-B',str(HERE/'runner.py')]
        with (OUTPUT/'run.log').open('ab',buffering=0) as log:
            log.write(('\nSTART/RESUME '+datetime.now(timezone.utc).isoformat()+'\n').encode())
            process = subprocess.Popen(command,cwd=HERE.parent,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        info = dict(pid=process.pid,process_group=process.pid,command=command,log=str(OUTPUT/'run.log'))
        temporary = OUTPUT/'launcher.json.tmp'
        temporary.write_text(json.dumps(info,indent=2)+'\n');temporary.replace(state)
        print(json.dumps(info,ensure_ascii=False))


if __name__ == '__main__': main()
