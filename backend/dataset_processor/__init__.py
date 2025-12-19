"""
Dataset processing module for railway surveillance system.

This module provides tools for converting various dataset formats
to YOLO format and preparing data for model training.
"""

from .rcvd_converter import RCVDConverter

__all__ = ['RCVDConverter']