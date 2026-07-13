"""spvsim - simulated prosthetic vision pipeline (thesis simulation track).

Pipeline: RGB-D source -> walkable-space detection -> scene encoding
(raw vs. simplified) -> phosphene rendering -> latency metrics.
"""

from spvsim.core import Frame, Intrinsics
from spvsim.synthetic import SyntheticCorridor
from spvsim.walkable import RuleBasedWalkableDetector, WalkableResult
from spvsim.encoders import RawDepthEncoder, SimplifiedEncoder
from spvsim.phosphenes import PhospheneRenderer
from spvsim.latency import StageTimer

__version__ = "0.1.0"

__all__ = [
    "Frame",
    "Intrinsics",
    "SyntheticCorridor",
    "RuleBasedWalkableDetector",
    "WalkableResult",
    "RawDepthEncoder",
    "SimplifiedEncoder",
    "PhospheneRenderer",
    "StageTimer",
    "__version__",
]
