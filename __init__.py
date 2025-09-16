"""
LangGraph Travel Planning Package

This package provides LangGraph-based workflows for travel planning,
integrating with the Voyage Vision Travel Planner application.
"""

from .workflow import (
    TravelPlanningWorkflow,
    create_travel_workflow,
    TravelState,
    TravelAgent
)

__version__ = "1.0.0"
__author__ = "Voyage Vision Team"
__description__ = "LangGraph workflows for intelligent travel planning"

# Package-level exports
__all__ = [
    "TravelPlanningWorkflow",
    "create_travel_workflow", 
    "TravelState",
    "TravelAgent"
]

# Package configuration
PACKAGE_CONFIG = {
    "name": "langgraph-travel-planner",
    "version": __version__,
    "description": __description__,
    "features": [
        "Multi-agent travel planning",
        "Workflow-based itinerary generation",
        "State management for complex trips",
        "Integration with external travel APIs",
        "LangSmith monitoring support"
    ],
    "dependencies": [
        "langgraph",
        "langchain",
        "langsmith",
        "streamlit"
    ]
}

def get_package_info():
    """Get package information"""
    return PACKAGE_CONFIG

def initialize_logging():
    """Initialize package-level logging"""
    import logging
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

# Initialize package logging
package_logger = initialize_logging()
package_logger.info(f"LangGraph Travel Planning Package v{__version__} initialized")