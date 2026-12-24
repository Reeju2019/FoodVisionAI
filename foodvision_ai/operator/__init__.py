"""
Operator Layer for FoodVisionAI

Orchestrates model execution, handles data synchronization between models
and database, and manages error handling and logging.
"""

from .core import (
    ModelResult,
    ModelStage,
    OperatorCore,
    ProcessingResult,
    ProcessingStatus,
)
from .database_integration import DatabaseIntegratedOperator, trigger_analysis_pipeline
from .logging_system import (
    ComponentType,
    LogLevel,
    ModelRemark,
    ModelRemarkLogger,
    create_logging_session,
    get_session_summary,
    log_error,
    log_function_call,
    log_function_result,
    log_info,
)
from .pipeline_integration import (
    IntegratedPipeline,
    run_complete_pipeline_test,
    test_error_scenarios,
    test_pipeline_with_sample_images,
)
from .status_manager import (
    ErrorSeverity,
    ProcessingPhase,
)
from .status_manager import ProcessingStatus as StatusManagerProcessingStatus
from .status_manager import (
    StatusManager,
    finalize_processing_status,
    initialize_processing_status,
    update_processing_phase,
)

__all__ = [
    # Core components
    "OperatorCore",
    "ProcessingResult",
    "ModelResult",
    "ModelStage",
    "ProcessingStatus",
    # Logging system
    "ModelRemarkLogger",
    "ModelRemark",
    "ComponentType",
    "LogLevel",
    "create_logging_session",
    "log_function_call",
    "log_function_result",
    "log_error",
    "log_info",
    "get_session_summary",
    # Status management
    "StatusManager",
    "ProcessingPhase",
    "ErrorSeverity",
    "StatusManagerProcessingStatus",
    "initialize_processing_status",
    "update_processing_phase",
    "finalize_processing_status",
    # Integrated pipeline
    "IntegratedPipeline",
    "test_pipeline_with_sample_images",
    "test_error_scenarios",
    "run_complete_pipeline_test",
    # Database integration
    "DatabaseIntegratedOperator",
    "trigger_analysis_pipeline",
]
