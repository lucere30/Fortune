"""Fortune: high-performance, highly configurable quant research / backtest / paper-trading framework."""
import os as _os

# Numba's default GNU-OpenMP threading layer aborts on fork(); the optimisers fork worker processes
# that inherit the loaded market data, so default to the fork-safe 'workqueue' layer.
# Override with NUMBA_THREADING_LAYER if you know your setup (e.g. 'tbb' when Intel TBB is installed).
if "NUMBA_THREADING_LAYER" not in _os.environ:
    _os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
    import numba as _numba  # numba may already be imported: patch its parsed config as well

    _numba.config.THREADING_LAYER = "workqueue"

__version__ = "0.1.0"
