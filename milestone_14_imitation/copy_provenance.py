"""一次性记录：M13 源文件 SHA-256、被复制函数的源码 SHA，并核对 M14 副本逐字相同。

只读 milestone_13_teacher_modes/common.py（不 import、不执行），输出 m13_provenance.json；
已存在时拒绝覆盖。之后 test_modes.py 只比对本目录副本与记录的 SHA，不再读取 M13。
"""
from runtime import HERE, ROOT
import ast
import hashlib
import json
import time

SOURCE = ROOT / 'milestone_13_teacher_modes/common.py'
COPY = HERE / 'm13_functions.py'
OUT = HERE / 'm13_provenance.json'


def function_sources(path, names):
    text = path.read_text()
    tree = ast.parse(text)
    found = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    return {name: found[name] for name in names}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == '__main__':
    from m13_functions import COPIED
    original = function_sources(SOURCE, COPIED)
    copied = function_sources(COPY, COPIED)
    identical = {name: original[name] == copied[name] for name in COPIED}
    assert all(identical.values()), f'Copied source differs: {identical}'
    record = dict(source=str(SOURCE.relative_to(ROOT)), source_file_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  source_mtime_ns=SOURCE.stat().st_mtime_ns, recorded_unix_time=time.time(),
                  functions={name: sha(original[name]) for name in COPIED}, verbatim_identical=identical,
                  constants_changed=dict(RADII='M13 (0.5, 1.0, 1.5) -> M14 (1.0,)'))
    with OUT.open('x') as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
    print(json.dumps(record, indent=2, ensure_ascii=False))
