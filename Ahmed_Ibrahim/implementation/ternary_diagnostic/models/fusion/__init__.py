from .calibration import TemperatureScaler, fit_temperature
from .projector import ClassPrototypes, ModalityProjector, SharedAdapter
from .reliability import ReliabilityHead, prediction_features
from .set_fusion import AvailabilityAwareFusion, availability_weights, detect_conflict

__all__ = [
    "AvailabilityAwareFusion",
    "ClassPrototypes",
    "ModalityProjector",
    "ReliabilityHead",
    "SharedAdapter",
    "TemperatureScaler",
    "availability_weights",
    "detect_conflict",
    "fit_temperature",
    "prediction_features",
]
