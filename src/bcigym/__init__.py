"""bcigym: closed-loop brain-computer interface simulation for Gymnasium."""

from gymnasium.envs.registration import register

from . import adaptive, decoders, metrics, neural, training, user
from .adaptive import BaselineTracker, RetrospectiveRecalibration
from .decoders import (
    Autopilot,
    Decoder,
    KalmanDecoder,
    Oracle,
    PopulationVector,
    RidgeDecoder,
)
from .envs import EVENT_KEYS, CursorBCIEnv
from .metrics import index_of_difficulty, summarize
from .neural import SCENARIOS, Drift, NeuralPopulation
from .session import Session, run
from .training import calibrate, calibration_block, refit
from .user import SimulatedUser

__version__ = "0.1.0"

register(id="bcigym/CenterOut-v0", entry_point="bcigym.envs:CursorBCIEnv")
register(
    id="bcigym/RandomTarget-v0", entry_point="bcigym.envs:CursorBCIEnv", kwargs={"task": "random"}
)
register(
    id="bcigym/CenterOutDrift-v0",
    entry_point="bcigym.envs:CursorBCIEnv",
    kwargs={"scenario": "combined"},
)

__all__ = [
    "EVENT_KEYS",
    "SCENARIOS",
    "Autopilot",
    "BaselineTracker",
    "CursorBCIEnv",
    "Decoder",
    "Drift",
    "KalmanDecoder",
    "NeuralPopulation",
    "Oracle",
    "PopulationVector",
    "RetrospectiveRecalibration",
    "RidgeDecoder",
    "Session",
    "SimulatedUser",
    "adaptive",
    "calibrate",
    "calibration_block",
    "decoders",
    "index_of_difficulty",
    "metrics",
    "neural",
    "refit",
    "run",
    "summarize",
    "training",
    "user",
]
