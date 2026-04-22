"""Cyberbullying Detection: A defensive research demo for content moderation.

This package provides tools for detecting cyberbullying and harmful content in text,
with a focus on research, education, and defensive applications.

DISCLAIMER: This is a research/educational tool for defensive purposes only.
It is not intended for production security operations and may contain inaccuracies.
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from .models.cyberbullying_detector import CyberbullyingDetector
from .data.processor import DataProcessor
from .data.synthetic import SyntheticDataGenerator
from .eval.evaluator import Evaluator
from .utils.logging import setup_logging
from .utils.seeding import set_seed

__all__ = [
    "CyberbullyingDetector",
    "DataProcessor",
    "SyntheticDataGenerator", 
    "Evaluator",
    "setup_logging",
    "set_seed",
]
