"""所有写入及缓存仅限 M10，新进程不产生旧模块字节码。"""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'
