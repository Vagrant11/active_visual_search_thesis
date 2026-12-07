"""Keep all generated caches and bytecode out of the protected source trees."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'

