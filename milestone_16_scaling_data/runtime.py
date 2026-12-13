"""M16 运行时设置（与 M14 runtime 相同的线程与 XLA 设定，保证求解结果可逐位复现）：缓存限制在本目录、不写字节码。
必须在 numpy / jax 之前导入。"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THREADS = int(os.environ.get('M16_THREADS', 2))
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = str(THREADS)
# JAX/XLA 在 CPU 上单线程执行，结果与并发进程数无关（与 M14 相同）。
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
