"""独立后台编排，不重试训练，不重复求解已开始的初始化。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FULL = ROOT/'milestone_6_dataset_pilot/full'
ERG = '/opt/miniconda3/envs/erg/bin/python'
AI = '/opt/miniconda3/envs/ai/bin/python'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def processes(script):
    # 只保留指定脚本的 Python 进程；不把完整进程列表写入日志。
    result = subprocess.run(['/bin/ps','-axo','pid=,stat=,command='],check=True,capture_output=True,text=True)
    found = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(None,2)
        if len(fields)!=3 or 'Z' in fields[1]:
            continue
        try:
            args = shlex.split(fields[2])
        except ValueError:
            continue
        if args and 'python' in Path(args[0]).name.lower() and any(Path(a).name==script for a in args[1:3]):
            found.append(int(fields[0]))
    return found


def status(state, **details):
    record = dict(state=state,pid=os.getpid(),unix_time=time.time(),**details)
    temporary = HERE/'background_status.json.tmp'
    temporary.write_text(json.dumps(record,indent=2)+'\n')
    temporary.replace(HERE/'background_status.json')
    print(json.dumps(record),flush=True)


def supervise():
    # 真正独立的会话忽略挂断信号；互斥锁阻止第二个管理器重复启动流程。
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock = (HERE/'background.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Another background supervisor is already active.',flush=True)
        return
    try:
        status('waiting_for_existing_data_job')
        while not (FULL/'COMPLETE.json').exists():
            active = processes('complete_dataset.py')
            if not active:
                # 旧会话若退出，等待所有在途 worker 结束后才接管；旧尝试一律不重跑。
                status('resuming_unstarted_data_attempts')
                with (FULL/'generation.log').open('a') as log:
                    subprocess.run([ERG,'-B',str(HERE/'complete_dataset.py')],cwd=ROOT,
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
                break
            progress = json.loads((FULL/'progress.json').read_text()) if (FULL/'progress.json').exists() else {}
            status('data_running',data_pids=active,completed_attempts=progress.get('completed'))
            time.sleep(30)
        assert (FULL/'COMPLETE.json').exists()
        # 已有正式训练结果或中断痕迹时不重训，交给人工检查。
        if (HERE/'pipeline_complete.json').exists():
            status('complete')
            return
        if (HERE/'formal').exists():
            raise RuntimeError('Formal output already exists; no automatic training or test retry.')
        status('formal_training_and_evaluation')
        with (HERE/'formal_pipeline.log').open('a') as log:
            subprocess.run([AI,'-B',str(HERE/'run_formal_when_ready.py')],cwd=ROOT,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        status('complete',report=str(HERE/'formal/REPORT.md'))
    except Exception:
        status('stopped_with_error',error=traceback.format_exc())
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--replace-waiter',type=int)
    args=parser.parse_args()
    if args.launch:
        active = [pid for pid in processes('background_runner.py') if pid != os.getpid()]
        if active:
            print(f'Background supervisor already running: {active}')
            sys.exit(0)
        # 只终止尚未训练的旧等待器，保留原数据主进程和当前求解子进程。
        if args.replace_waiter:
            assert not (HERE/'formal').exists() and not (FULL/'COMPLETE.json').exists()
            assert args.replace_waiter in processes('run_formal_when_ready.py')
            os.kill(args.replace_waiter,signal.SIGTERM)
        with (HERE/'background.log').open('a') as log:
            child=subprocess.Popen([AI,'-B',str(Path(__file__).resolve())],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        (HERE/'background.pid').write_text(str(child.pid)+'\n')
        print(f'Independent supervisor PID: {child.pid}')
    else:
        supervise()
