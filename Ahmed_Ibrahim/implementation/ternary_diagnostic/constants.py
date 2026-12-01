"""Project-wide constants shared by every module."""

CLASS_NAMES = ("normal", "pneumonia", "copd", "other_respiratory")
NUM_CLASSES = len(CLASS_NAMES)

MODALITIES = ("audio", "image", "text")
MODALITY_INDEX = {name: index for index, name in enumerate(MODALITIES)}
NUM_MODALITIES = len(MODALITIES)

# Respiratory-cycle classes used by the official ICBHI benchmark.
CYCLE_CLASS_NAMES = ("normal", "crackle", "wheeze", "both")
NUM_CYCLE_CLASSES = len(CYCLE_CLASS_NAMES)

IGNORE_INDEX = -100
