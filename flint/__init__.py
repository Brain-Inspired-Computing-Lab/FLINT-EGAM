"""Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall.

Public API for the FLINT event-conditioned recurrent mixer, EGAM binary-addressed
associative memory, exact event-boundary execution (Algorithm 1), language-model
blocks, post-training 2-term APoT conversion, and synthetic evaluation tasks.
"""

from .apot import STORE_PROJECTIONS, apot, pow2_round, quantise_egam, quantise_linear_projections
from .combined import CombinedBlock, CombinedModel
from .egam import EGAM, check_schedule_equivalence, write_rate_penalty, write_rates
from .lm import LM_PRESETS, LMBlock, LMModel, PDiagMixer, build_arm, build_preset, n_params
from .mixers import (
    AttnMixer,
    Block,
    FlaMixer,
    GroupModel,
    HouseholderMixer,
    RMSNorm,
    make_mixer,
)
from .scan import configure_fast, scan_forward

__all__ = [
    "RMSNorm",
    "PDiagMixer",
    "HouseholderMixer",
    "AttnMixer",
    "FlaMixer",
    "Block",
    "GroupModel",
    "make_mixer",
    "EGAM",
    "write_rates",
    "write_rate_penalty",
    "check_schedule_equivalence",
    "scan_forward",
    "configure_fast",
    "LMBlock",
    "LMModel",
    "LM_PRESETS",
    "n_params",
    "build_arm",
    "build_preset",
    "CombinedBlock",
    "CombinedModel",
    "STORE_PROJECTIONS",
    "pow2_round",
    "apot",
    "quantise_egam",
    "quantise_linear_projections",
]

__version__ = "1.0.0"
