"""
External services integration for FoodVisionAI

Contains integrations with Google Drive and other external services.
"""

from .google_drive import DriveConfig, GoogleDriveService

__all__ = ["GoogleDriveService", "DriveConfig"]
