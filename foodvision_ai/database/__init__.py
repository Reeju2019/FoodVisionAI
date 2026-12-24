"""
Database operations and models for FoodVisionAI

Contains MongoDB connection utilities, data models, and CRUD operations.
"""

from .connection import (
    DatabaseConnection,
    DatabaseSettings,
    db_connection,
    get_database,
)
from .models import (
    AnalysisStatusResponse,
    CreateAnalysisRequest,
    CuisineModelResult,
    FoodAnalysisRecord,
    ModelRemarkEntry,
    NutritionModelResult,
    ProcessingStatus,
    ProgressInfo,
    UpdateAnalysisRequest,
    VisionModelResult,
)
from .operations import DatabaseOperations

__all__ = [
    "DatabaseConnection",
    "DatabaseSettings",
    "db_connection",
    "get_database",
    "FoodAnalysisRecord",
    "CreateAnalysisRequest",
    "UpdateAnalysisRequest",
    "AnalysisStatusResponse",
    "ModelRemarkEntry",
    "VisionModelResult",
    "NutritionModelResult",
    "CuisineModelResult",
    "ProcessingStatus",
    "ProgressInfo",
    "DatabaseOperations",
]
