"""RL feeding controller for a simulated anaerobic biogas digester."""
from .simulator import DigesterConfig, DigesterEnv, ACTIONS
from .agent import SarsaLambdaAgent, QLambdaAgent, discretise
__all__=["DigesterConfig","DigesterEnv","ACTIONS","SarsaLambdaAgent","QLambdaAgent","discretise"]
__version__="1.0.0"
