"""Stretch goal: colour-based quality / ripeness grading (optional, separate from measurement)."""
from .ripeness import color_features, ColorFeatures, STAGERS, KNNColorModel, grade_result
