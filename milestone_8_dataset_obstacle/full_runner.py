"""已获批准的全量入口；复用原runner，结束后追加报告分析。"""
from runtime import HERE
import os
import json
from datetime import datetime, timezone
import summarize as aggregation
from common import write_json, csv_write
from full_analysis import annotate
from run_dataset import run

original_summarize = aggregation.summarize


def summarize_with_relationships(seeds, output):
    summary = original_summarize(seeds, output)
    rows, data = aggregation.aggregate(seeds)
    extra = annotate(seeds, rows, data, output)
    csv_write(output/'index.csv', rows)
    report_path = output/'REPORT.md'
    report = report_path.read_text()
    report = report.replace('只有5个φ的冒烟结果不足以判断200个φ的总体有效率。', '')
    report = report.replace('冒烟只运行seed 0…4，展示全部5个φ的轨迹，虚线表示无效返回。全量需用户确认，确认后复用这25次结果，补齐975次，不重跑失败。',
        '本次全量复用冒烟25次结果，补齐其余975次；随机抽12个φ展示全部五条轨迹。失败不重跑，已完成结果不重跑。')
    report = report.replace('剩余975次约', '剩余0次约')
    report_path.write_text(report + extra)
    return summary


if __name__ == '__main__':
    output = HERE/'full'
    output.mkdir(exist_ok=True)
    write_json(output/'process.json', dict(runner_pid=os.getpid(), process_group=os.getpgrp(),
        session_id=os.getsid(0), started_utc=datetime.now(timezone.utc).isoformat()))
    print('FULL_RUNNER ' + json.dumps(dict(pid=os.getpid(), pgid=os.getpgrp())), flush=True)
    aggregation.summarize = summarize_with_relationships
    run('full')
