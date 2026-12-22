"""Photogrammetric Fruit & Produce Sizer (CSE381 Computer Vision).

Core:     calibration, reference, segmentation, measure, pipeline, config, viz
Stretch:  fruitsizer.quality  (colour-based ripeness grading, optional)
"""
from .calibration import Calibration, load_calibration, save_calibration, calibrate_from_folder, approximate_calibration
from .reference import reference_from_ruler, reference_from_corners
from .pipeline import measure_image, Options, Result
from .config import load_produce_config, size_class

__all__ = ["Calibration", "load_calibration", "save_calibration", "calibrate_from_folder",
           "approximate_calibration", "reference_from_ruler", "reference_from_corners",
           "measure_image", "Options", "Result", "load_produce_config", "size_class"]
__version__ = "1.1.0"
