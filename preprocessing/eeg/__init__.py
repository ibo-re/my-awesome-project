"""
EEG preprocessing module.

This module contains utilities for loading and preprocessing EEG data in EDF and SET formats.
"""

from .loader import EEGLoader
from .filtering import EEGFilter
from .artifact_removal import ArtifactRemoval

__all__ = ['EEGLoader', 'EEGFilter', 'ArtifactRemoval']