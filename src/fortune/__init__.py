"""Fortune: high-performance, highly configurable quant research / backtest / paper-trading framework."""
import os as _os

# Numba's default GNU-OpenMP threading layer aborts on fork(); the optimisers fork worker processes
# that inherit the loaded market data, so default to the fork-safe 'workqueue' layer.
# Only Linux forks (Windows / macOS spawn workers, see optimize/search.py), so only Linux needs it.
# Override with NUMBA_THREADING_LAYER if you know your setup (e.g. 'tbb' when Intel TBB is installed).
import sys as _sys

if _sys.platform.startswith("linux") and "NUMBA_THREADING_LAYER" not in _os.environ:
    _os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
    import numba as _numba  # numba may already be imported: patch its parsed config as well

    _numba.config.THREADING_LAYER = "workqueue"

__version__ = "0.1.0"
