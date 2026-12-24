"""
FastAPI backend components for FoodVisionAI

Contains API endpoints, request/response models, and middleware.
"""

from .endpoints import analytics_router, status_router, upload_router
from .main import app, create_app
from .middleware import ErrorHandlingMiddleware, LoggingMiddleware

__all__ = [
    "app",
    "create_app",
    "upload_router",
    "status_router",
    "analytics_router",
    "LoggingMiddleware",
    "ErrorHandlingMiddleware",
]
