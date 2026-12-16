"""M23 运行时设置：缓存限制在本目录、不写字节码、线程数（M23_THREADS，默认 4；并行 worker 设为 1）。
必须在 numpy / jax / torch / cvxpy 之前导入。M15 的模块（common、projection、pipeline）与 M19 的 ergodic_torch 经 sys.path 复用，
它们 `from runtime import ...` 得到的是本文件，所以缓存与完整性清单都以 M23 为本目录。"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M15 = ROOT / 'milestone_15_u_diffusion'
M16 = ROOT / 'milestone_16_scaling_data'
M17 = ROOT / 'milestone_17_data_scaling'
M19 = ROOT / 'milestone_19_ergodic_guidance'
M20 = ROOT / 'milestone_20_best_of_n'
M21 = ROOT / 'milestone_21_fixed_T'
M22 = ROOT / 'milestone_22_complex_phi'
THREADS = int(os.environ.get('M23_THREADS', 4))
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(M15))
sys.path.insert(2, str(M19))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = str(THREADS)
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
