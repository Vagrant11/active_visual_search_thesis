"""所有缓存限制在 M14；不向旧目录写字节码；CPU 线程数默认 2（第 1–4 步 ETO 求解在同机运行），
环境变量 M14_THREADS 可覆盖（双峰训练时机器空闲，用 4）。"""
# 必须在 numpy / jax / torch 之前导入。
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THREADS = int(os.environ.get('M14_THREADS', 2))
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = str(THREADS)
# JAX/XLA 在 CPU 上单线程执行，结果与并发进程数无关。
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
