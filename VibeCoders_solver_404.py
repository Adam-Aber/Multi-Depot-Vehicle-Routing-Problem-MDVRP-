"""
VibeCoders Solver v404
Current version forwards to the stable v401 implementation while further
optimisation work is analysed. This preserves behaviour and keeps the
interface consistent for experimentation.
"""

from robin_logistics import LogisticsEnvironment  # noqa: F401
from VibeCoders_solver_401 import solver as _solver_401


def solver(env: LogisticsEnvironment):
    """
    Thin wrapper around the proven v401 solver.
    Additional optimisation logic can be hooked in here once validated.
    """
    return _solver_401(env)


my_solver = solver
