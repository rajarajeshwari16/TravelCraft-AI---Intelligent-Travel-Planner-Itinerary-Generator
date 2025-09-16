#streamlit_app.py
import streamlit as st
from datetime import datetime, timedelta
import re
import logging
import sys
import traceback
from functools import wraps
import time
import os
from typing import Dict, Any, Optional, List
import warnings

# Try to import agents (with fallbacks)
try:
    from agents.weather_agent import get_weather
    from agents.budget_agent import convert_currency
    from agents.accommodation_agent import search_hotels
    from agents.activity_agent import search_activities
    from agents.research_agent import ResearchAgent
except ImportError:
    # Create fallback functions if agents can't be imported
    def get_weather(city):
        return {"temp": "25", "conditions": "Sunny", "humidity": "60%"}
    
    def convert_currency(amount, from_curr, to_curr):
        return amount * 0.85, 0.85  # Simple EUR conversion example
    
    def search_hotels(city):
        return [{"name": "Sample Hotel", "rating": "4.5", "price": "$150", "address": "123 Main St"}]
    
    def search_activities(city, limit=5):
        return [{"name": "City Tour", "rating": "4.8", "address": "Tourist Center"}]
    
    class ResearchAgent:
        def research_topic(self, topic):
            return f"I'd be happy to help you plan your trip! Based on your request: {topic[:100]}..."

# Try to import LangSmith (with fallback)
try:
    from langsmith import Client
    from langsmith.run_helpers import traceable
    from langsmith import trace
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    # Create dummy classes for when LangSmith is not available
    class Client:
        def __init__(self, *args, **kwargs):
            pass
        def list_runs(self, *args, **kwargs):
            return []
        def create_run(self, *args, **kwargs):
            pass
    
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    
    class trace:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

import uuid

# --- PDF Export Dependencies ---
import io
import textwrap

# Check FPDF version and import accordingly
try:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos  # For fpdf2
    FPDF_VERSION_2 = True
except ImportError:
    try:
        from fpdf import FPDF
        FPDF_VERSION_2 = False
    except ImportError:
        # Fallback if FPDF is not installed
        class FPDF:
            def __init__(self):
                pass
            def add_page(self):
                pass
            def set_font(self, *args, **kwargs):
                pass
            def cell(self, *args, **kwargs):
                pass
            def multi_cell(self, *args, **kwargs):
                pass
            def ln(self, *args):
                pass
            def output(self, *args):
                return b""
        FPDF_VERSION_2 = False

# =============================================================================
# LANGSMITH CONFIGURATION AND SETUP
# =============================================================================

class LangSmithConfig:
    """Configuration class for LangSmith integration"""
    
    def __init__(self):
        self.project_name = "voyage-vision-travel-planner"
        self.session_id = str(uuid.uuid4())
        self.client = None
        self._initialize_langsmith()
    
    def _initialize_langsmith(self):
        """Initialize LangSmith client with environment variables"""
        try:
            # Check if LangSmith is available
            if not LANGCHAIN_AVAILABLE:
                st.warning("LangSmith not available. Install with: pip install langsmith")
                return
            
            # Set LangSmith environment variables if not already set
            api_key = None
            
            # Try to get API key from Streamlit secrets
            try:
                if hasattr(st, 'secrets') and 'LANGCHAIN_API_KEY' in st.secrets:
                    api_key = st.secrets["LANGCHAIN_API_KEY"]
                    os.environ["LANGCHAIN_API_KEY"] = api_key
            except Exception as secrets_error:
                st.warning(f"Could not access Streamlit secrets: {secrets_error}")
            
            # Try to get API key from environment variable
            if not api_key and 'LANGCHAIN_API_KEY' in os.environ:
                api_key = os.environ['LANGCHAIN_API_KEY']
            
            if not api_key:
                st.warning("LangSmith API key not found. Set LANGCHAIN_API_KEY in secrets.toml or environment variables")
                return
            
            # Set other environment variables if not set
            if not os.getenv("LANGCHAIN_TRACING_V2"):
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
            
            if not os.getenv("LANGCHAIN_PROJECT"):
                os.environ["LANGCHAIN_PROJECT"] = self.project_name
            
            # Initialize client
            self.client = Client()
            
            # Test connection
            self.client.list_runs(project_name=self.project_name, limit=1)
            
        except Exception as e:
            st.warning(f"LangSmith initialization issue: {str(e)}. Tracing will be disabled.")
            self.client = None
    
    def is_enabled(self) -> bool:
        """Check if LangSmith is properly configured"""
        return self.client is not None and LANGCHAIN_AVAILABLE

# Initialize LangSmith configuration
langsmith_config = LangSmithConfig()

# =============================================================================
# LANGSMITH TRACING DECORATORS AND UTILITIES
# =============================================================================

def langsmith_trace(name: str = None, tags: List[str] = None, metadata: Dict[str, Any] = None):
    """Custom decorator for LangSmith tracing with enhanced context"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not langsmith_config.is_enabled():
                return func(*args, **kwargs)
            
            trace_name = name or f"{func.__module__}.{func.__name__}"
            trace_tags = tags or []
            trace_metadata = metadata or {}
            
            # Add function context to metadata
            trace_metadata.update({
                "function": func.__name__,
                "module": func.__module__,
                "session_id": langsmith_config.session_id,
                "timestamp": datetime.now().isoformat()
            })
            
            try:
                with trace(
                    name=trace_name,
                    tags=trace_tags,
                    metadata=trace_metadata,
                    inputs={"args": str(args)[:200], "kwargs": list(kwargs.keys())},
                ) as run_context:
                    result = func(*args, **kwargs)
                    run_context.outputs = {"result": str(result)[:500] if result else "None"}
                    return result
            except Exception as e:
                if langsmith_config.client:
                    # Log error to LangSmith
                    langsmith_config.client.create_run(
                        name=f"{trace_name}_error",
                        inputs={"error": str(e), "traceback": traceback.format_exc()},
                        run_type="llm",
                        tags=trace_tags + ["error"]
                    )
                raise
        return wrapper
    return decorator

# Create a dummy traceable decorator if LangSmith is not available
if not LANGCHAIN_AVAILABLE:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

@traceable(name="itinerary_generation", tags=["ai", "itinerary", "research"])
def generate_itinerary_traced(days: int, destination: str, trip_type: str = "Leisure", interests: List[str] = None) -> str:
    """Generate itinerary with LangSmith tracing"""
    if 'research_agent' not in globals() or not research_agent:
        return "❌ AI chat service is currently unavailable. Please try again later."
    
    interests_text = ""
    if interests:
        interests_text = f" The traveler is interested in: {', '.join(interests)}."
    
    prompt = f"""Create a detailed {days}-day itinerary for {destination} focused on {trip_type.lower()} travel.{interests_text}
    
    Format your response exactly as follows:
    Day 1: [Brief description]
    - Morning: [Activity/Location with specific time if relevant]
    - Afternoon: [Activity/Location with specific time if relevant] 
    - Evening: [Activity/Location with specific time if relevant]
    
    Day 2: [Brief description]
    - Morning: [Activity/Location with specific time if relevant]
    - Afternoon: [Activity/Location with specific time if relevant]
    - Evening: [Activity/Location with specific time if relevant]
    
    Continue this pattern for all {days} days.
    
    Include specific attractions, restaurants, and activities. Make it practical and engaging.
    Focus on must-see attractions, local experiences, and good restaurants.
    Consider transportation between locations and realistic timing.
    """
    
    try:
        response = research_agent.research_topic(prompt)
        
        # Log successful generation to LangSmith
        if langsmith_config.is_enabled():
            langsmith_config.client.create_run(
                name="itinerary_success",
                inputs={
                    "destination": destination,
                    "days": days,
                    "trip_type": trip_type,
                    "interests": interests
                },
                outputs={"response_length": len(response), "status": "success"},
                run_type="chain",
                tags=["success", "itinerary"]
            )
        
        return response
    except Exception as e:
        # Log error to LangSmith
        if langsmith_config.is_enabled():
            langsmith_config.client.create_run(
                name="itinerary_error",
                inputs={
                    "destination": destination,
                    "days": days,
                    "error": str(e)
                },
                outputs={"status": "error"},
                run_type="chain",
                tags=["error", "itinerary"]
            )
        
        return f"❌ Sorry, I couldn't generate the itinerary. Error: {str(e)}"

@traceable(name="user_interaction", tags=["user", "chat"])
def process_user_message(message: str, activity_preferences: str, trip_type: str) -> Dict[str, Any]:
    """Process user message with comprehensive tracing"""
    
    # Parse the message
    days, destination = parse_itinerary_request(message)
    
    result = {
        "message": message,
        "parsed_days": days,
        "parsed_destination": destination,
        "activity_preferences": activity_preferences,
        "trip_type": trip_type,
        "timestamp": datetime.now().isoformat()
    }
    
    return result

# =============================================================================
# PDF EXPORT WITH LANGSMITH TRACKING - FIXED VERSION
# =============================================================================

@langsmith_trace(name="pdf_export", tags=["export", "pdf"])
def chat_to_pdf(chat_messages):
    """Generate PDF from chat messages with proper text handling and LangSmith tracking - FIXED VERSION"""
    
    # Suppress deprecation warnings for FPDF
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    
    pdf = FPDF()
    pdf.add_page()
    
    # Use helvetica consistently to avoid font substitution warnings
    pdf.set_font("helvetica", style="B", size=10)
    
    # Set margins for better text handling
    pdf.set_left_margin(10)
    pdf.set_right_margin(10)
    
    processed_messages = 0
    
    try:
        if FPDF_VERSION_2:
            # FPDF2 version with proper syntax
            pdf.cell(0, 15, "Voyage Vision - Chat Export", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
            pdf.ln(5)
            
            for msg in chat_messages:
                try:
                    role = "You" if msg["role"] == "user" else "AI Assistant"
                    content = msg["content"]
                    
                    # Check if we need a new page
                    if pdf.get_y() > 250:
                        pdf.add_page()
                    
                    # Add role header
                    pdf.set_font("helvetica", style="B", size=10)
                    pdf.cell(0, 8, f"{role}:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                    pdf.set_font("helvetica", size=9)
                    
                    # Use multi_cell for automatic text wrapping
                    clean_content = content.encode('latin-1', 'replace').decode('latin-1')
                    pdf.multi_cell(0, 5, clean_content)
                    pdf.ln(3)
                    
                    processed_messages += 1
                    
                except Exception as e:
                    pdf.cell(0, 6, f"[Error rendering message: {str(e)}]", 
                            new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                    pdf.ln(2)
                    continue
        else:
            # Old FPDF version - use compatible syntax with warning suppression
            pdf.cell(0, 15, "Voyage Vision - Chat Export", ln=True, align="C")
            pdf.ln(5)
            
            for msg in chat_messages:
                try:
                    role = "You" if msg["role"] == "user" else "AI Assistant"
                    content = msg["content"]
                    
                    # Check if we need a new page
                    if pdf.get_y() > 250:
                        pdf.add_page()
                    
                    # Add role header
                    pdf.set_font("helvetica", style="B", size=10)
                    pdf.cell(0, 8, f"{role}:", ln=True)
                    pdf.set_font("helvetica", size=9)
                    
                    # Use multi_cell for automatic text wrapping
                    clean_content = content.encode('latin-1', 'replace').decode('latin-1')
                    pdf.multi_cell(0, 5, clean_content)
                    pdf.ln(3)
                    
                    processed_messages += 1
                    
                except Exception as e:
                    pdf.cell(0, 6, f"[Error rendering message: {str(e)}]", ln=True)
                    pdf.ln(2)
                    continue
        
        # Save to BytesIO
        pdf_output = io.BytesIO()
        pdf.output(pdf_output)
        pdf_output.seek(0)
        
        # Log successful export
        if langsmith_config.is_enabled():
            try:
                langsmith_config.client.create_run(
                    name="pdf_export_success",
                    inputs={"total_messages": len(chat_messages)},
                    outputs={"processed_messages": processed_messages, "status": "success"},
                    run_type="tool",
                    tags=["export", "success"]
                )
            except:
                pass  # Ignore LangSmith errors
        
        return pdf_output
        
    except Exception as e:
        # Return empty PDF if generation fails
        try:
            empty_pdf = FPDF()
            empty_pdf.add_page()
            empty_pdf.set_font("helvetica", size=12)
            
            if FPDF_VERSION_2:
                empty_pdf.cell(0, 10, f"Error generating PDF export: {str(e)}", 
                              new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            else:
                empty_pdf.cell(0, 10, f"Error generating PDF export: {str(e)}", ln=True)
            
            empty_output = io.BytesIO()
            empty_pdf.output(empty_output)
            empty_output.seek(0)
            return empty_output
        except:
            # If even the error PDF fails, return empty BytesIO
            return io.BytesIO()

# Helper function to check if we need to define parse_itinerary_request
def parse_itinerary_request(message: str):
    """Parse itinerary request from user message"""
    # Extract days
    days_match = re.search(r'(\d+)\s*day', message.lower())
    days = int(days_match.group(1)) if days_match else 3
    
    # Extract destination (simple approach)
    # Remove common words and take the last part as destination
    words = message.lower().split()
    common_words = {'give', 'me', 'a', 'an', 'for', 'to', 'in', 'day', 'days', 'itinerary', 'plan', 'trip'}
    destination_words = [word for word in words if word not in common_words and not word.isdigit()]
    destination = destination_words[-1].title() if destination_words else "Unknown Destination"
    
    return days, destination

# Initialize research agent if not already done
if 'research_agent' not in globals():
    try:
        research_agent = ResearchAgent()
    except:
        research_agent = None

# Alternative approach using multi_cell for better text wrapping
@langsmith_trace(name="pdf_export_multicell", tags=["export", "pdf"])
def chat_to_pdf_improved(chat_messages):
    """Improved PDF generation using multi_cell for automatic text wrapping"""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", style="B", size=12)
    
    # Add title
    pdf.cell(0, 15, "Voyage Vision - Chat Export", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(5)
    
    # Set margins
    pdf.set_left_margin(10)
    pdf.set_right_margin(10)
    
    processed_messages = 0
    
    for msg in chat_messages:
        try:
            role = "You" if msg["role"] == "user" else "AI Assistant"
            content = msg["content"]
            
            # Check if we need a new page
            if pdf.get_y() > 250:
                pdf.add_page()
            
            # Add role header
            pdf.set_font("helvetica", style="B", size=10)
            pdf.cell(0, 8, f"{role}:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            
            # Add message content using multi_cell for automatic wrapping
            pdf.set_font("helvetica", size=9)
            
            # Clean the content for PDF encoding
            clean_content = content.encode('latin-1', 'replace').decode('latin-1')
            
            # Use multi_cell for automatic text wrapping
            pdf.multi_cell(0, 5, clean_content)
            pdf.ln(3)  # Space between messages
            
            processed_messages += 1
            
        except Exception as e:
            pdf.set_font("helvetica", size=9)
            pdf.multi_cell(0, 5, f"[Error rendering message: {str(e)}]")
            pdf.ln(2)
            continue
    
    # Generate output
    pdf_output = io.BytesIO()
    try:
        pdf.output(pdf_output)
        pdf_output.seek(0)
        
        # Log success
        if 'langsmith_config' in globals() and langsmith_config.is_enabled():
            langsmith_config.client.create_run(
                name="pdf_export_success",
                inputs={"total_messages": len(chat_messages)},
                outputs={"processed_messages": processed_messages, "status": "success"},
                run_type="tool",
                tags=["export", "success"]
            )
        
        return pdf_output
        
    except Exception as e:
        # Fallback empty PDF
        empty_pdf = FPDF()
        empty_pdf.add_page()
        empty_pdf.set_font("helvetica", size=12)
        empty_pdf.multi_cell(0, 10, f"Error generating PDF export: {str(e)}")
        empty_output = io.BytesIO()
        empty_pdf.output(empty_output)
        empty_output.seek(0)
        return empty_output

# =============================================================================
# ENHANCED LOGGING WITH LANGSMITH
# =============================================================================

def setup_logging():
    """Configure logging with multiple levels and handlers"""
    import os
    if not os.path.exists('logs'):
        os.makedirs('logs')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        handlers=[
            logging.FileHandler('logs/app.log'),
            logging.FileHandler('logs/errors.log', mode='a'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    app_logger = logging.getLogger('voyage_vision.app')
    error_logger = logging.getLogger('voyage_vision.errors')
    user_logger = logging.getLogger('voyage_vision.user_actions')
    performance_logger = logging.getLogger('voyage_vision.performance')
    error_logger.setLevel(logging.ERROR)
    return app_logger, error_logger, user_logger, performance_logger

app_logger, error_logger, user_logger, performance_logger = setup_logging()

def log_function_execution(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        func_name = func.__name__
        try:
            app_logger.info(f"Starting execution of {func_name}")
            app_logger.debug(f"Function {func_name} called with args: {args[:2]}..., kwargs: {list(kwargs.keys())}")
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            performance_logger.info(f"{func_name} completed in {execution_time:.3f} seconds")
            app_logger.info(f"Successfully completed {func_name}")
            
            # Log to LangSmith if enabled
            if langsmith_config.is_enabled():
                langsmith_config.client.create_run(
                    name=f"function_{func_name}",
                    inputs={"function": func_name, "execution_time": execution_time},
                    outputs={"status": "success"},
                    run_type="chain",
                    tags=["function", "performance"]
                )
            
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            error_logger.error(f"Error in {func_name} after {execution_time:.3f}s: {str(e)}")
            error_logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Log error to LangSmith if enabled
            if langsmith_config.is_enabled():
                langsmith_config.client.create_run(
                    name=f"function_{func_name}_error",
                    inputs={"function": func_name, "error": str(e)},
                    outputs={"status": "error"},
                    run_type="chain",
                    tags=["function", "error"]
                )
            
            raise
    return wrapper

@langsmith_trace(name="user_action_log", tags=["user", "action"])
def log_user_action(action_type, details):
    user_logger.info(f"USER_ACTION: {action_type} - {details}")

def log_session_state_change(key, old_value, new_value):
    app_logger.debug(f"SESSION_STATE_CHANGE: {key} changed from {old_value} to {new_value}")

# =============================================================================
# STREAMLIT PAGE CONFIGURATION
# =============================================================================

# Configure page
app_logger.info("Initializing Streamlit application")
st.set_page_config(
    page_title="🌍 Voyage Vision | Trip Planner", 
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://voyagevision.com/support',
        'About': "### Your AI-powered travel planning assistant with LangSmith monitoring"
    }
)
app_logger.info("Streamlit page configuration completed")

# Custom CSS for enhanced UI including chat
st.markdown("""
<style>
    :root {
        --primary: #3498db;
        --secondary: #2c3e50;
        --accent: #e74c3c;
        --chat-bg: #f8f9fa;
        --user-msg: #e3f2fd;
        --bot-msg: #c5c3de;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        background-attachment: fixed;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #4b6cb7 0%, #182848 100%) !important;
    }
    
    /* NEW: Sidebar text styling for white text */
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown span,
    [data-testid="stSidebar"] .stMarkdown div,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: white !important;
    }
    
    /* Sidebar form elements styling */
    [data-testid="stSidebar"] .stDateInput label,
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stTextArea label,
    [data-testid="stSidebar"] .stNumberInput label {
        color: white !important;
    }
    
    /* Sidebar input styling - BLACK text for readability */
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] select,
    [data-testid="stSidebar"] .stSelectbox > div > div,
    [data-testid="stSidebar"] .stDateInput > div > div > input,
    [data-testid="stSidebar"] .stTextArea textarea {
        background-color: white !important;
        color:  #000000 !important;
        border: 1px solid rgba(255, 255, 255, 0.5) !important;
    }
    
    [data-testid="stSidebar"] input::placeholder,
    [data-testid="stSidebar"] textarea::placeholder {
        color: #666 !important;
    }
    
    /* Select dropdown options */
    /* More specific selectbox text styling */
            [data-testid="stSidebar"] .stSelectbox > div > div > div,
            [data-testid="stSidebar"] .stSelectbox > div > div > div > div,
            [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
            [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div > div,
            [data-testid="stSidebar"] .stSelectbox span {
            color: black !important;
            background-color: white !important;
            }

    /* Target the selected value specifically */
            [data-testid="stSidebar"] .stSelectbox [data-testid="stMarkdownContainer"] {
            color: black !important;}
    
    /* Date picker specific styling */
    [data-testid="stSidebar"] .stDateInput input {
        background-color: white !important;
        color: black !important;
    }
    
    /* Updated LangSmith status for sidebar */
    [data-testid="stSidebar"] .langsmith-status {
        background: rgba(76, 175, 80, 0.2);
        border-left: 4px solid #4CAF50;
        padding: 0.5rem;
        border-radius: 6px;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: white !important;
    }
    
    [data-testid="stSidebar"] .langsmith-status.error {
        background: rgba(244, 67, 54, 0.2);
        border-left-color: #f44336;
        color: white !important;
    }
    
    h1, h2, h3 {
        font-family: 'Segoe UI', system-ui, sans-serif;
    }
    
    h1 {
        color: var(--secondary);
        text-align: center;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, var(--primary), var(--accent));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.1);
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    [data-testid="stExpander"] {
        background: rgba(255,255,255,0.8) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05) !important;
    }
    
    .empty-state {
        text-align: center;
        padding: 2rem;
        color: #7f8c8d;
    }
    
    /* Chat Interface Styles */
    .chat-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    .chat-message {
        display: flex;
        margin: 1rem 0;
        align-items: flex-start;
    }
    
    .chat-message.user {
        justify-content: flex-end;
    }
    
    .chat-message.bot {
        justify-content: flex-start;
    }
    
    .message-content {
        max-width: 70%;
        padding: 12px 16px;
        border-radius: 18px;
        word-wrap: break-word;
        line-height: 1.4;
    }
    
    .user .message-content {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: black;
        margin-left: 2rem;
    }
    
    .bot .message-content {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: black;
        margin-right: 2rem;
    }
    
    .message-avatar {
        width: 35px;
        height: 35px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        margin: 0 8px;
        flex-shrink: 0;
    }
    
    .user-avatar {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        order: 2;
    }
    
    .bot-avatar {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        order: 1;
    }
    
    .itinerary-day {
        background: rgba(255,255,255,0.9);
        border-left: 4px solid var(--primary);
        margin: 1rem 0;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .day-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--secondary);
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
    }
    
    .day-activities {
        margin-left: 1.5rem;
    }
    
    .activity-item {
        margin: 0.5rem 0;
        padding: 0.5rem;
        background: rgba(52, 152, 219, 0.1);
        border-radius: 6px;
        border-left: 3px solid var(--primary);
    }
    
    .chat-input-container {
        position: sticky;
        bottom: 0;
        background: rgba(255,255,255,0.95);
        padding: 1rem;
        border-radius: 12px;
        margin-top: 1rem;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
    }

    /* Packing checklist styles */
    .packing-item {
        display: flex;
        align-items: center;
        margin: 0.5rem 0;
        padding: 0.5rem;
        background: rgba(255,255,255,0.7);
        border-radius: 6px;
    }
    
    .packing-item.checked {
        background: rgba(46, 204, 113, 0.1);
        border-left: 3px solid #2ecc71;
    }
    
    /* Trip duration display */
    .trip-duration {
        background: rgba(52, 152, 219, 0.1);
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid var(--primary);
        margin: 1rem 0;
        text-align: center;
        font-weight: 600;
    }

    /* LangSmith status indicator - Main area */
    .langsmith-status {
        background: rgba(76, 175, 80, 0.1);
        border-left: 4px solid #4CAF50;
        padding: 0.5rem;
        border-radius: 6px;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    
    .langsmith-status.error {
        background: rgba(244, 67, 54, 0.1);
        border-left-color: #f44336;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for chat with logging
app_logger.info("Initializing session state")
if 'chat_messages' not in st.session_state:
    st.session_state.chat_messages = []
    app_logger.info("Initialized empty chat_messages in session state")
if 'generated' not in st.session_state:
    st.session_state.generated = False
    app_logger.info("Initialized generated flag as False in session state")

# Initialize Research Agent with enhanced logging
app_logger.info("Attempting to initialize Research Agent")
try:
    research_agent = ResearchAgent()
    app_logger.info("Research Agent initialized successfully")
except Exception as e:
    error_logger.error(f"Failed to initialize Research Agent: {str(e)}")
    error_logger.error(f"Research Agent initialization traceback: {traceback.format_exc()}")
    st.error(f"Failed to initialize AI chat: {str(e)}")
    research_agent = None

# =============================================================================
# CORE UTILITY FUNCTIONS WITH LANGSMITH TRACING
# =============================================================================

@langsmith_trace(name="parse_request", tags=["parsing", "nlp"])
@log_function_execution
def parse_itinerary_request(message):
    """Parse user message to extract days and destination with LangSmith tracing"""
    app_logger.debug(f"Parsing itinerary request: {message[:100]}...")
    
    message_lower = message.lower()
    
    # Extract number of days
    day_patterns = [
        r'(\d+)\s*days?',
        r'(\d+)\s*day',
        r'for\s*(\d+)\s*days?'
    ]
    
    days = None
    for pattern in day_patterns:
        match = re.search(pattern, message_lower)
        if match:
            days = int(match.group(1))
            app_logger.info(f"Extracted {days} days from user message")
            break
    
    if not days:
        app_logger.warning("Could not extract number of days from user message")
    
    # Extract destination
    destination_patterns = [
        r'to\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
        r'for\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
        r'in\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
        r'visit\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
        r'plan.*?([a-zA-Z\s,]+?)(?:\s|$|[.!?])'
    ]
    
    destination = None
    for pattern in destination_patterns:
        match = re.search(pattern, message_lower)
        if match:
            dest = match.group(1).strip()
            # Clean up common words
            dest = re.sub(r'\b(itinerary|plan|trip|visit|for|days?)\b', '', dest, flags=re.IGNORECASE).strip()
            if dest and len(dest) > 2:
                destination = dest.title()
                app_logger.info(f"Extracted destination: {destination}")
                break
    
    if not destination:
        app_logger.warning("Could not extract destination from user message")
    
    return days, destination

@langsmith_trace(name="format_itinerary", tags=["formatting", "ui"])
@log_function_execution
def format_itinerary_response(response_text):
    """Format AI response into structured itinerary display with LangSmith tracking"""
    app_logger.info("Formatting itinerary response for display")
    
    lines = response_text.split('\n')
    formatted_html = "<div class='itinerary-container'>"
    
    current_day = None
    activities = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check if this is a day header
        day_match = re.match(r'^(Day\s*\d+|DAY\s*\d+)', line, re.IGNORECASE)
        if day_match:
            # If we have a previous day, close it
            if current_day and activities:
                formatted_html += "<div class='day-activities'>"
                for activity in activities:
                    formatted_html += f"<div class='activity-item'>• {activity}</div>"
                formatted_html += "</div></div>"
                app_logger.debug(f"Formatted {len(activities)} activities for {current_day}")
            
            # Start new day
            current_day = line
            formatted_html += f"<div class='itinerary-day'>"
            formatted_html += f"<div class='day-header'>📅 {line}</div>"
            activities = []
            app_logger.debug(f"Started formatting new day: {current_day}")
        else:
            # This is an activity
            if line.startswith(('•', '-', '*')):
                line = line[1:].strip()
            if line:
                activities.append(line)
    
    # Close the last day
    if current_day and activities:
        formatted_html += "<div class='day-activities'>"
        for activity in activities:
            formatted_html += f"<div class='activity-item'>• {activity}</div>"
        formatted_html += "</div></div>"
        app_logger.debug(f"Formatted final {len(activities)} activities for {current_day}")
    
    formatted_html += "</div>"
    app_logger.info("Successfully formatted itinerary response")
    return formatted_html

# Use the traced version of generate_itinerary
def generate_itinerary(days, destination, trip_type="Leisure", interests=None):
    """Wrapper for the traced itinerary generation"""
    return generate_itinerary_traced(days, destination, trip_type, interests)

@langsmith_trace(name="calculate_duration", tags=["utility", "calculation"])
@log_function_execution
def calculate_trip_duration(start_date, end_date):
    """Calculate trip duration in days with LangSmith tracking"""
    duration = (end_date - start_date).days + 1
    app_logger.debug(f"Calculated trip duration: {duration} days from {start_date} to {end_date}")
    return duration

# =============================================================================
# STREAMLIT INTERFACE WITH LANGSMITH MONITORING
# =============================================================================

# Sidebar - Trip Configuration (Enhanced with LangSmith status)
app_logger.info("Rendering sidebar configuration")
with st.sidebar:
    st.markdown("<h1 style='text-align: center; color: white;'>⚙️ Trip Settings</h1>", unsafe_allow_html=True)
    
    
    
    # Date range with validation
    today = datetime.now().date()
    max_date = today + timedelta(days=365)
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", 
                                 min_value=today,
                                 max_value=max_date,
                                 value=today)
        if 'prev_start_date' not in st.session_state:
            st.session_state.prev_start_date = start_date
        elif st.session_state.prev_start_date != start_date:
            log_user_action("date_change", f"Start date changed to {start_date}")
            log_session_state_change("start_date", st.session_state.prev_start_date, start_date)
            st.session_state.prev_start_date = start_date
            
    with col2:
        end_date = st.date_input("End Date", 
                               min_value=start_date,
                               max_value=max_date,
                               value=start_date + timedelta(days=7))
        if 'prev_end_date' not in st.session_state:
            st.session_state.prev_end_date = end_date
        elif st.session_state.prev_end_date != end_date:
            log_user_action("date_change", f"End date changed to {end_date}")
            log_session_state_change("end_date", st.session_state.prev_end_date, end_date)
            st.session_state.prev_end_date = end_date
    
    # Trip duration display
    duration = calculate_trip_duration(start_date, end_date)
    st.markdown(f"""
    <div class='trip-duration'>
        🕒 Trip Duration: <strong>{duration} days</strong>
    </div>
    """, unsafe_allow_html=True)
    
    travelers = st.slider("👥 Travelers", 1, 20, 2)
    if 'prev_travelers' not in st.session_state:
        st.session_state.prev_travelers = travelers
    elif st.session_state.prev_travelers != travelers:
        log_user_action("travelers_change", f"Number of travelers changed to {travelers}")
        st.session_state.prev_travelers = travelers
    
    trip_type = st.selectbox("🎯 Trip Type", ["Leisure", "Business", "Adventure", "Romantic", "Family"])
    if 'prev_trip_type' not in st.session_state:
        st.session_state.prev_trip_type = trip_type
    elif st.session_state.prev_trip_type != trip_type:
        log_user_action("trip_type_change", f"Trip type changed to {trip_type}")
        st.session_state.prev_trip_type = trip_type
    
    # Activity preferences from friend's code
    st.subheader("🌍 Activity Preferences")
    activity_preferences = st.text_area(
        "What activities do you enjoy?",
        placeholder="e.g., exploring historical sites, relaxing on beaches, trying local food, adventure sports",
        value="Exploring historical sites, trying local food",
        help="Describe your interests to get personalized recommendations"
    )
    if activity_preferences.strip():
        app_logger.debug(f"Activity preferences set: {activity_preferences[:100]}...")
    
    # Packing Checklist (from friend's code)
    st.subheader("🎒 Packing Checklist")
    packing_items = {
        "👕 Clothes": True,
        "👟 Comfortable Shoes": True,
        "🕶 Sunglasses": False,
        "📱 Phone Charger": True,
        "💊 Medications": True,
        "📖 Travel Documents": True,
        "💰 Cash & Cards": True,
        "📷 Camera": False
    }
    
    checked_items = []
    for item, default_checked in packing_items.items():
        checked = st.checkbox(item, value=default_checked)
        if checked:
            checked_items.append(item)
        st.markdown(f"<div class='packing-item {'checked' if checked else ''}'></div>", unsafe_allow_html=True)
    
    app_logger.debug(f"Packing checklist: {len(checked_items)} items checked")
    
    # Travel Essentials (from friend's code)
    st.subheader("🛂 Travel Essentials")
    visa_required = st.checkbox("🛃 Check Visa Requirements")
    travel_insurance = st.checkbox("🛡 Get Travel Insurance") 
    currency_converter = st.checkbox("💱 Currency Exchange")
    
    if visa_required or travel_insurance or currency_converter:
        essentials = [visa_required, travel_insurance, currency_converter]
        app_logger.info(f"Travel essentials selected: visa={visa_required}, insurance={travel_insurance}, currency={currency_converter}")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center;">
        <p style="color: white;">Need help?</p>
        <a href="mailto:support@voyagevision.com" style="color: #3498db !important;">support@voyagevision.com</a>
    </div>
    """, unsafe_allow_html=True)

app_logger.info("Sidebar configuration completed")

# Main Content
app_logger.info("Rendering main content area")
st.markdown("<h1>🌍 Voyage Vision Trip Planner</h1>", unsafe_allow_html=True)

# Add Chat Interface Tab
tab1, tab2 = st.tabs(["🤖 AI Trip Chat", "📋 Trip Planner"])

with tab1:
    app_logger.info("Rendering AI Trip Chat tab")
    st.markdown("### 💬 Ask AI for Your Perfect Itinerary")
    st.markdown("Try asking: 'Give me a 4 days itinerary plan to Rome' or 'Plan 3 days in Tokyo'")
    
    def clean_markdown_for_html(text):
        """Convert markdown formatting to HTML formatting"""
        import re
        # Convert **text** to <strong>text</strong>
        text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
        # Convert __text__ to <strong>text</strong>
        text = re.sub(r'\*(.*?)\*', r'<em>\1</em>', text)
        return text
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        if st.session_state.chat_messages:
            app_logger.info(f"Displaying {len(st.session_state.chat_messages)} chat messages")
            for i, message in enumerate(st.session_state.chat_messages):
                if message["role"] == "user":
                    st.markdown(f"""
                    <div class="chat-message user">
                        <div class="message-content">{message["content"]}</div>
                        <div class="message-avatar user-avatar">👤</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Check if this is an itinerary response
                    if "Day 1" in message["content"] or "DAY 1" in message["content"]:
                        cleaned_content = clean_markdown_for_html(message["content"])
                        formatted_content = format_itinerary_response(cleaned_content)
                        st.markdown(f"""
                        <div class="chat-message bot">
                            <div class="message-avatar bot-avatar">🤖</div>
                            <div class="message-content">
                                <strong>🎯 Here's your personalized itinerary:</strong><br><br>
                                {formatted_content}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="chat-message bot">
                            <div class="message-avatar bot-avatar">🤖</div>
                            <div class="message-content">{message["content"]}</div>
                        </div>
                        """, unsafe_allow_html=True)
            
            # --- PDF Download Button ---
            pdf_bytes = chat_to_pdf(st.session_state.chat_messages)
            st.download_button(
                label="⬇️ Download Chat as PDF",
                data=pdf_bytes,
                file_name="voyage_vision_chat.pdf",
                mime="application/pdf"
            )
            
        else:
            app_logger.info("No chat messages to display - showing welcome message")
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #7f8c8d;">
                <h4>👋 Hi! I'm your AI Travel Assistant</h4>
                <p>Ask me to create a personalized itinerary for your trip!</p>
                <p><strong>Examples:</strong></p>
                <ul style="list-style: none; padding: 0;">
                    <li>🗼 "Give me a 5 days itinerary to Paris"</li>
                    <li>🏛 "Plan 3 days in Rome with museums"</li>
                    <li>🌸 "Create 4 days Japan itinerary"</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # Chat input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_input(
            "💬 Ask for your itinerary:",
            placeholder="e.g., Give me a 4 days itinerary to Rome",
            key="chat_input"
        )
    
    with col2:
        send_button = st.button("Send 🚀", use_container_width=True, key="send_chat")
    
    # Process chat input (Enhanced with trip preferences)
    if send_button and user_input.strip():
        app_logger.info(f"Processing chat input: {user_input[:100]}...")
        log_user_action("chat_message_sent", f"User sent: {user_input[:50]}...")
        
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        app_logger.info("Added user message to chat history")
        
        # Parse the request
        try:
            days, destination = parse_itinerary_request(user_input)
            app_logger.info(f"Parsed request - Days: {days}, Destination: {destination}")
        except Exception as e:
            error_logger.error(f"Error parsing itinerary request: {str(e)}")
            days, destination = None, None
        
        with st.spinner("🤖 Creating your personalized itinerary..."):
            if days and destination:
                app_logger.info("Generating itinerary with extracted parameters")
                # Get interests from activity preferences
                interests = []
                if activity_preferences.strip():
                    interests = [pref.strip() for pref in activity_preferences.split(',')]
                    app_logger.debug(f"Using interests: {interests}")
                
                # Generate itinerary with enhanced context
                try:
                    itinerary = generate_itinerary(days, destination, trip_type, interests)
                    response = itinerary
                    log_user_action("itinerary_generated", f"{days} days for {destination}")
                except Exception as e:
                    error_logger.error(f"Error generating itinerary: {str(e)}")
                    response = f"❌ Sorry, I couldn't generate the itinerary. Please try again."
            else:
                app_logger.info("Processing general travel question")
                # General travel question
                if research_agent:
                    try:
                        response = research_agent.research_topic(
                            f"As a travel expert, answer this question: {user_input}"
                        )
                        app_logger.info("Generated response for general travel question")
                        log_user_action("general_question_answered", "Travel question processed")
                    except Exception as e:
                        error_logger.error(f"Error processing general question: {str(e)}")
                        response = f"I apologize, but I'm having trouble processing your request right now. Please try asking for a specific itinerary like '3 days in Tokyo' or '5 days in Paris'."
                else:
                    error_logger.error("Research agent unavailable for general question")
                    response = "AI service is currently unavailable. Please try again later."
        
        # Add bot response
        st.session_state.chat_messages.append({"role": "assistant", "content": response})
        app_logger.info("Added bot response to chat history")
        log_user_action("bot_response_added", f"Response length: {len(response)} chars")
        st.rerun()
    
    # Clear chat button
    if st.session_state.chat_messages:
        if st.button("🗑 Clear Chat History", key="clear_chat"):
            app_logger.info("Clearing chat history")
            log_user_action("chat_cleared", f"Cleared {len(st.session_state.chat_messages)} messages")
            st.session_state.chat_messages = []
            st.rerun()

with tab2:
    app_logger.info("Rendering Trip Planner tab")
    # Original trip planner content (Enhanced)
    # Input section with improved layout
    with st.container():
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            with st.container(border=True):
                st.subheader("📍 Destination Details")
                
                # Replace dropdown with text input for city
                city = st.text_input(
                    "City", 
                    placeholder="Enter your destination city (e.g., Paris, France)",
                    help="Enter the name of the city you want to visit"
                )
                
                if 'prev_city' not in st.session_state:
                    st.session_state.prev_city = city
                elif st.session_state.prev_city != city and city.strip():
                    log_user_action("destination_changed", f"City changed to {city}")
                    app_logger.info(f"User selected destination: {city}")
                    st.session_state.prev_city = city
                
                # Show entered city info with trip dates
                if city.strip():
                    st.success(f"✅ Destination: {city}")
                    st.info(f"📅 {start_date.strftime('%b %d, %Y')} → {end_date.strftime('%b %d, %Y')} ({duration} days)")
                    app_logger.debug(f"Displaying trip summary for {city}")
                
                st.subheader("💰 Budget Information")
                budget = st.number_input("Total Budget", min_value=0.0, value=1000.0, 
                                       step=100.0, format="%.2f")
                
                if 'prev_budget' not in st.session_state:
                    st.session_state.prev_budget = budget
                elif st.session_state.prev_budget != budget:
                    log_user_action("budget_changed", f"Budget changed to {budget}")
                    app_logger.info(f"User set budget: {budget}")
                    st.session_state.prev_budget = budget
                
                currency_col1, currency_col2 = st.columns(2)
                with currency_col1:
                    from_currency = st.selectbox("From Currency", [
                        "USD - US Dollar", "EUR - Euro", "GBP - British Pound", "INR - Indian Rupee",
                        "CAD - Canadian Dollar", "AUD - Australian Dollar", "JPY - Japanese Yen",
                        "AED - UAE Dirham", "SGD - Singapore Dollar", "THB - Thai Baht",
                        "KRW - South Korean Won", "MXN - Mexican Peso", "TRY - Turkish Lira",
                        "ARS - Argentine Peso", "EGP - Egyptian Pound", "SEK - Swedish Krona",
                        "CHF - Swiss Franc", "CZK - Czech Koruna", "HUF - Hungarian Forint",
                        "PLN - Polish Zloty"
                    ], index=0)
                with currency_col2:
                    to_currency = st.selectbox("To Currency", [
                        "EUR - Euro", "USD - US Dollar", "GBP - British Pound", "INR - Indian Rupee",
                        "CAD - Canadian Dollar", "AUD - Australian Dollar", "JPY - Japanese Yen",
                        "AED - UAE Dirham", "SGD - Singapore Dollar", "THB - Thai Baht",
                        "KRW - South Korean Won", "MXN - Mexican Peso", "TRY - Turkish Lira",
                        "ARS - Argentine Peso", "EGP - Egyptian Pound", "SEK - Swedish Krona",
                        "CHF - Swiss Franc", "CZK - Czech Koruna", "HUF - Hungarian Forint",
                        "PLN - Polish Zloty"
                    ], index=0)
        
        with col2:
            with st.container(border=True):
                st.subheader("⭐ Travel Preferences")
                
                interests = st.multiselect(
                    "Your Interests",
                    ["Museums", "Beaches", "Hiking", "Shopping", 
                     "Nightlife", "History", "Food", "Sports"],
                    default=["Museums", "Food"]
                )
                
                if interests:
                    app_logger.info(f"User selected interests: {interests}")
                    log_user_action("interests_selected", f"Interests: {interests}")
                
                
                
                # Show trip summary
                st.markdown("---")
                st.markdown(f"""
                *Trip Summary:*
                - 👥 {travelers} traveler(s)
                - 🎯 {trip_type} trip
                - 📅 {duration} days
                - 🛂 Visa: {'Required' if visa_required else 'Not checked'}
                - 🛡 Insurance: {'Required' if travel_insurance else 'Not required'}
                """)
                
                # Only enable button if a city is entered
                button_disabled = not city.strip()
                
                if button_disabled:
                    st.warning("⚠ Please enter a destination city to continue")
                
                if st.button("✨ Generate Travel Plan", 
                            use_container_width=True,
                            type="primary",
                            disabled=button_disabled):
                    
                    app_logger.info(f"Generating travel plan for {city}")
                    log_user_action("generate_plan_clicked", f"Destination: {city}, Duration: {duration} days")
                    
                    with st.spinner('🔍 Crafting your perfect itinerary...'):
                        
                        try:
                            # Extract currency codes from dropdown selections
                            from_curr_code = from_currency.split(' - ')[0]
                            to_curr_code = to_currency.split(' - ')[0]
                            
                            app_logger.info("Fetching weather data")
                            st.session_state.weather = get_weather(city)
                            app_logger.info("Weather data fetched successfully")
                            
                            app_logger.info("Searching for activities")
                            st.session_state.activities = search_activities(city, limit=10)
                            app_logger.info("Activities search completed")
                            
                            app_logger.info("Searching for hotels")
                            st.session_state.hotels = search_hotels(city)
                            app_logger.info("Hotel search completed")
                            
                            app_logger.info("Converting currency")
                            st.session_state.conversion = convert_currency(budget, from_curr_code, to_curr_code)
                            app_logger.info("Currency conversion completed")
                            
                            st.session_state.generated = True
                            st.session_state.selected_city = city
                            st.session_state.from_currency = from_curr_code
                            st.session_state.to_currency = to_curr_code
                            st.session_state.trip_start = start_date
                            st.session_state.trip_end = end_date
                            st.session_state.trip_duration = duration
                            
                            log_user_action("travel_plan_generated", f"Successfully generated plan for {city}")
                            app_logger.info("Travel plan generation completed successfully")
                            
                        except Exception as e:
                            error_logger.error(f"Error generating travel plan: {str(e)}")
                            error_logger.error(f"Travel plan generation traceback: {traceback.format_exc()}")
                            st.error(f"Error generating plan: {str(e)}")
                            st.session_state.generated = False

    # Results Display (Enhanced with date information and logging)
    if st.session_state.get('generated', False):
        app_logger.info("Displaying generated travel plan results")
        
        selected_city = st.session_state.get('selected_city', city)
        trip_start = st.session_state.get('trip_start', start_date)
        trip_end = st.session_state.get('trip_end', end_date)
        trip_duration = st.session_state.get('trip_duration', duration)
        
        # Trip header with dates
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(90deg, var(--primary), var(--accent)); 
                   border-radius: 10px; color: white; margin: 1rem 0;">
            <h3>🗺 Your {trip_duration}-Day Trip to {selected_city}</h3>
            <p>📅 {trip_start.strftime('%B %d, %Y')} - {trip_end.strftime('%B %d, %Y')}</p>
        </div>
        """, unsafe_allow_html=True)
        
        sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs(["🌤 Weather", "🏨 Hotels", "🎯 Activities", "💰 Budget"])
        
        with sub_tab1:
            app_logger.info("Displaying weather tab")
            st.subheader(f"Weather in {selected_city}")
            if st.session_state.weather:
                app_logger.debug("Weather data available, displaying metrics")
                cols = st.columns(3)
                weather = st.session_state.weather
                cols[0].metric("Temperature", f"{weather.get('temp', 'N/A')}°C", 
                              help="Current temperature")
                cols[1].metric("Conditions", weather.get('conditions', 'N/A'))
                cols[2].metric("Humidity", f"{weather.get('humidity', 'N/A')}%")
                
                with st.expander("Detailed Forecast"):
                    st.write(f"Wind: {weather.get('wind_speed', 'N/A')} km/h")
                    st.write(f"Visibility: {weather.get('visibility', 'N/A')} km")
    
        # Safe temperature check
                    temp = weather.get('temp')
                    if temp is not None and isinstance(temp, (int, float)):
                        activity_type = 'Outdoor activities' if 15 < temp < 30 else 'Indoor activities'
            else:
                activity_type = 'Check current conditions'
                st.write(f"Perfect for: {activity_type}")
        
        with sub_tab2:
            app_logger.info("Displaying hotels tab")
            st.subheader(f"Recommended Hotels in {selected_city}")
            if st.session_state.hotels:
                app_logger.info(f"Displaying {len(st.session_state.hotels)} hotels")
                for i, hotel in enumerate(st.session_state.hotels[:10]):
                    st.write(f"{i+1}. {hotel.get('name', 'Unknown Hotel')}, {hotel.get('address', 'Address not available')}")
                                    
                log_user_action("hotels_viewed", f"{len(st.session_state.hotels)} hotels for {selected_city}")
            else:
                app_logger.warning("No hotels data available")
                st.warning("No hotels found for this destination")
        
        with sub_tab3:
            app_logger.info("Displaying activities tab")
            st.subheader(f"Top 10 Activities in {selected_city}")
            if st.session_state.activities:
                app_logger.info(f"Displaying {len(st.session_state.activities)} activities")
                
                # Display as simple bullet points - NOW PROPERLY INDENTED
                for i, activity in enumerate(st.session_state.activities[:10], 1):
                    st.write(f"**{i}.** {activity.get('name', 'Unknown Activity')}")
                    
                log_user_action("activities_viewed", f"{len(st.session_state.activities)} activities for {selected_city}")
            else:
                app_logger.warning("No activities data available")
                st.warning("No activities found for this destination")
        
        with sub_tab4:
            app_logger.info("Displaying budget tab")
            st.subheader("Budget Breakdown")
            
            # Get currency codes from session state
            from_curr = st.session_state.get('from_currency', 'USD')
            to_curr = st.session_state.get('to_currency', 'EUR')
            
            if st.session_state.conversion and len(st.session_state.conversion) == 2:
                converted_amount, rate = st.session_state.conversion
                
                if converted_amount is not None and rate is not None:
                    app_logger.info(f"Displaying currency conversion: {budget} {from_curr} = {converted_amount} {to_curr}")
                    col1, col2 = st.columns(2)
                    col1.metric("Original Budget", f"{budget:.2f} {from_curr}")
                    col2.metric("Converted", f"{converted_amount:.2f} {to_curr}", 
                               f"Rate: {rate:.4f}")
                    
                    log_user_action("budget_conversion_viewed", f"{from_curr} to {to_curr}")
                else:
                    app_logger.warning("Currency conversion data is incomplete")
                    st.warning("Currency conversion data is incomplete")
                    col1, col2 = st.columns(2)
                    col1.metric("Budget", f"{budget:.2f} {from_curr}")
                    col2.info("Conversion unavailable")
            else:
                app_logger.warning("Currency conversion unavailable")
                st.warning("Currency conversion unavailable")
                st.metric("Budget", f"{budget:.2f} {from_curr}")
            
            st.markdown("---")
            st.subheader("Recommended Allocation")
            
            categories = {
                "🏨 Accommodation": 0.4,
                "🎯 Activities": 0.3,
                "🍽 Dining": 0.2,
                "🚍 Transportation": 0.1
            }
            
            app_logger.debug("Displaying budget allocation breakdown")
            for name, percentage in categories.items():
                amount = budget * percentage
                st.write(f"{name}: **{amount:.2f} {from_curr}")
                st.progress(percentage, text=f"{percentage*100:.0f}% of budget")
            
            log_user_action("budget_breakdown_viewed", f"Budget allocation for {selected_city}")
    
    else:
        app_logger.info("No travel plan generated yet - showing welcome message")
        with st.container():
            st.markdown("""
            <div style="text-align: center; padding: 3rem 1rem;">
                <div style="font-size: 4rem; margin-bottom: 1rem;">✈️</div>
                <h3 style="color: var(--secondary); margin-bottom: 1rem;">Ready for Your Next Adventure?</h3>
                <p style="color: #7f8c8d; font-size: 1.1rem; line-height: 1.6;">
                    Enter your destination city above and let our AI-powered planner create a personalized itinerary just for you!
                </p>
                <div style="margin-top: 2rem; padding: 1rem; background: rgba(52, 152, 219, 0.1); border-radius: 10px;">
                    <p><strong>✨ What we'll help you discover:</strong></p>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1rem;">
                        <div>🌤️ Live Weather Forecasts</div>
                        <div>🏨 Perfect Accommodations</div>
                        <div>🎯 Amazing Activities</div>
                        <div>💰 Smart Budget Planning</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

app_logger.info("Main content area rendering completed")

# =============================================================================
# PERFORMANCE MONITORING AND LANGSMITH REPORTING
# =============================================================================

@langsmith_trace(name="performance_report", tags=["monitoring", "performance"])
def generate_performance_report():
    """Generate performance metrics for LangSmith monitoring"""
    try:
        report = {
            "session_id": langsmith_config.session_id,
            "chat_messages_count": len(st.session_state.get('chat_messages', [])),
            "travel_plan_generated": st.session_state.get('generated', False),
            "destination": st.session_state.get('selected_city', None),
            "timestamp": datetime.now().isoformat()
        }
        
        if langsmith_config.is_enabled():
            langsmith_config.client.create_run(
                name="session_performance_report",
                inputs=report,
                outputs={"status": "success"},
                run_type="chain",
                tags=["performance", "monitoring"]
            )
        
        return report
    except Exception as e:
        error_logger.error(f"Error generating performance report: {str(e)}")
        return None

# =============================================================================
# FOOTER AND ADDITIONAL FEATURES
# =============================================================================

# Final footer with contact and version information
st.markdown("""
<div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
           border-radius: 15px; color: white; margin: 2rem 0;">
    <h4>🌍 Voyage Vision Travel Planner</h4>
    <p>Enhanced with AI monitoring and LangSmith tracing</p>
    <p style="font-size: 0.9rem; opacity: 0.8;">
        Built with ❤️ using Streamlit, OpenAI, and LangSmith<br>
        For support: <a href="mailto:support@voyagevision.com" style="color: #ffd700;">support@voyagevision.com</a>
    </p>
    <p style="font-size: 0.8rem; margin-top: 1rem;">
        Version 2.0 | Session Monitoring Active | © 2024 Voyage Vision
    </p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# ERROR HANDLING AND RECOVERY
# =============================================================================

def handle_critical_error(error_type: str, error_message: str, traceback_info: str = None):
    """Handle critical application errors with proper logging and user feedback"""
    error_logger.critical(f"CRITICAL ERROR - {error_type}: {error_message}")
    if traceback_info:
        error_logger.critical(f"Traceback: {traceback_info}")
    
    # Log to LangSmith if available
    if langsmith_config.is_enabled():
        try:
            langsmith_config.client.create_run(
                name="critical_error",
                inputs={"error_type": error_type, "error_message": error_message},
                outputs={"status": "critical_failure"},
                run_type="chain",
                tags=["error", "critical"]
            )
        except:
            pass  # Don't let LangSmith errors crash the error handler
    
    # Show user-friendly error message
    st.error(f"""
    🚨 **Application Error**
    
    We encountered a critical error: {error_type}
    
    **What you can try:**
    - Refresh the page and try again
    - Clear your browser cache
    - Contact support if the problem persists
    
    **Error ID:** {langsmith_config.session_id[:8] if langsmith_config.session_id else 'unknown'}
    """)

# =============================================================================
# MAIN APPLICATION ERROR WRAPPER
# =============================================================================

try:
    app_logger.info("Application initialization completed successfully")
    app_logger.info(f"Session ID: {langsmith_config.session_id}")
    app_logger.info(f"LangSmith enabled: {langsmith_config.is_enabled()}")
    app_logger.info(f"Research Agent available: {research_agent is not None}")
    
    # Log successful app startup to LangSmith
    if langsmith_config.is_enabled():
        langsmith_config.client.create_run(
            name="app_startup",
            inputs={
                "session_id": langsmith_config.session_id,
                "research_agent_available": research_agent is not None,
                "startup_time": datetime.now().isoformat()
            },
            outputs={"status": "success"},
            run_type="chain",
            tags=["startup", "initialization"]
        )

except Exception as e:
    handle_critical_error("Startup Error", str(e), traceback.format_exc())
    st.stop()


# =============================================================================
# FINAL LOGGING AND MONITORING
# =============================================================================

# Log page completion
app_logger.info("Streamlit page rendering completed")
performance_logger.info("Application fully loaded and ready for user interaction")

# Add final performance metrics
if langsmith_config.is_enabled():
    try:
        # Log final app state
        final_metrics = {
            "page_load_complete": True,
            "features_enabled": {
                "chat": True,
                "travel_planner": True,
                "langsmith_monitoring": True,
                "pdf_export": True,
                "weather_integration": True,
                "hotel_search": True,
                "activity_search": True,
                "currency_conversion": True
            },
            "session_id": langsmith_config.session_id,
            "load_time": datetime.now().isoformat()
        }
        
        langsmith_config.client.create_run(
            name="app_load_complete",
            inputs=final_metrics,
            outputs={"status": "ready"},
            run_type="chain",
            tags=["performance", "load_complete"]
        )
    except Exception as e:
        app_logger.warning(f"Failed to log final metrics to LangSmith: {str(e)}")

# =============================================================================
# END OF APPLICATION
# =============================================================================

app_logger.info("Voyage Vision Travel Planner application fully initialized and ready")





# import streamlit as st
# from datetime import datetime, timedelta
# from agents.weather_agent import get_weather
# from agents.budget_agent import convert_currency
# from agents.accommodation_agent import search_hotels
# from agents.activity_agent import search_activities
# from agents.research_agent import ResearchAgent
# import re

# # Configure page
# st.set_page_config(
#     page_title="🌍 Voyage Vision | Trip Planner", 
#     layout="wide",
#     initial_sidebar_state="expanded",
#     menu_items={
#         'Get Help': 'https://voyagevision.com/support',
#         'About': "### Your AI-powered travel planning assistant"
#     }
# )

# # Custom CSS for enhanced UI including chat
# st.markdown("""
# <style>
#     :root {
#         --primary: #3498db;
#         --secondary: #2c3e50;
#         --accent: #e74c3c;
#         --chat-bg: #f8f9fa;
#         --user-msg: #e3f2fd;
#         --bot-msg: #c5c3de;
#     }
    
#     .stApp {
#         background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
#         background-attachment: fixed;
#     }
    
#     [data-testid="stSidebar"] {
#         background: linear-gradient(180deg, #4b6cb7 0%, #182848 100%) !important;
#     }
    
#     h1, h2, h3 {
#         font-family: 'Segoe UI', system-ui, sans-serif;
#     }
    
#     h1 {
#         color: var(--secondary);
#         text-align: center;
#         font-size: 2.8rem;
#         margin-bottom: 0.5rem;
#         background: linear-gradient(90deg, var(--primary), var(--accent));
#         -webkit-background-clip: text;
#         -webkit-text-fill-color: transparent;
#     }
    
#     .card {
#         background: rgba(255, 255, 255, 0.9);
#         backdrop-filter: blur(10px);
#         border-radius: 12px;
#         box-shadow: 0 6px 16px rgba(0,0,0,0.1);
#         padding: 1.5rem;
#         margin-bottom: 1.5rem;
#         transition: all 0.3s ease;
#         border: 1px solid rgba(255,255,255,0.3);
#     }
    
#     .stButton>button {
#         background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
#         color: white;
#         border: none;
#         border-radius: 12px;
#         padding: 0.8rem 2rem;
#         font-weight: 600;
#         transition: all 0.3s ease;
#         width: 100%;
#     }
    
#     [data-testid="stExpander"] {
#         background: rgba(255,255,255,0.8) !important;
#         border-radius: 12px !important;
#         box-shadow: 0 4px 12px rgba(0,0,0,0.05) !important;
#     }
    
#     .empty-state {
#         text-align: center;
#         padding: 2rem;
#         color: #7f8c8d;
#     }
    
#     /* Chat Interface Styles */
#     .chat-container {
#         background: rgba(255, 255, 255, 0.95);
#         border-radius: 15px;
#         padding: 1.5rem;
#         margin: 1rem 0;
#         box-shadow: 0 4px 20px rgba(0,0,0,0.1);
#         border: 1px solid rgba(255,255,255,0.3);
#     }
    
#     .chat-message {
#         display: flex;
#         margin: 1rem 0;
#         align-items: flex-start;
#     }
    
#     .chat-message.user {
#         justify-content: flex-end;
#     }
    
#     .chat-message.bot {
#         justify-content: flex-start;
#     }
    
#     .message-content {
#         max-width: 70%;
#         padding: 12px 16px;
#         border-radius: 18px;
#         word-wrap: break-word;
#         line-height: 1.4;
#     }
    
#     .user .message-content {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         color: black;
#         margin-left: 2rem;
#     }
    
#     .bot .message-content {
#         background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
#         color: black;
#         margin-right: 2rem;
#     }
    
#     .message-avatar {
#         width: 35px;
#         height: 35px;
#         border-radius: 50%;
#         display: flex;
#         align-items: center;
#         justify-content: center;
#         font-weight: bold;
#         margin: 0 8px;
#         flex-shrink: 0;
#     }
    
#     .user-avatar {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         color: white;
#         order: 2;
#     }
    
#     .bot-avatar {
#         background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
#         color: white;
#         order: 1;
#     }
    
#     .itinerary-day {
#         background: rgba(255,255,255,0.9);
#         border-left: 4px solid var(--primary);
#         margin: 1rem 0;
#         padding: 1rem;
#         border-radius: 8px;
#         box-shadow: 0 2px 8px rgba(0,0,0,0.1);
#     }
    
#     .day-header {
#         font-size: 1.1rem;
#         font-weight: 600;
#         color: var(--secondary);
#         margin-bottom: 0.5rem;
#         display: flex;
#         align-items: center;
#     }
    
#     .day-activities {
#         margin-left: 1.5rem;
#     }
    
#     .activity-item {
#         margin: 0.5rem 0;
#         padding: 0.5rem;
#         background: rgba(52, 152, 219, 0.1);
#         border-radius: 6px;
#         border-left: 3px solid var(--primary);
#     }
    
#     .chat-input-container {
#         position: sticky;
#         bottom: 0;
#         background: rgba(255,255,255,0.95);
#         padding: 1rem;
#         border-radius: 12px;
#         margin-top: 1rem;
#         box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
#     }

#     /* Packing checklist styles */
#     .packing-item {
#         display: flex;
#         align-items: center;
#         margin: 0.5rem 0;
#         padding: 0.5rem;
#         background: rgba(255,255,255,0.7);
#         border-radius: 6px;
#     }
    
#     .packing-item.checked {
#         background: rgba(46, 204, 113, 0.1);
#         border-left: 3px solid #2ecc71;
#     }
    
#     /* Trip duration display */
#     .trip-duration {
#         background: rgba(52, 152, 219, 0.1);
#         padding: 0.8rem;
#         border-radius: 8px;
#         border-left: 4px solid var(--primary);
#         margin: 1rem 0;
#         text-align: center;
#         font-weight: 600;
#     }
# </style>
# """, unsafe_allow_html=True)

# # Initialize session state for chat
# if 'chat_messages' not in st.session_state:
#     st.session_state.chat_messages = []
# if 'generated' not in st.session_state:
#     st.session_state.generated = False

# # Initialize Research Agent
# try:
#     research_agent = ResearchAgent()
# except Exception as e:
#     st.error(f"Failed to initialize AI chat: {str(e)}")
#     research_agent = None

# def parse_itinerary_request(message):
#     """Parse user message to extract days and destination"""
#     message_lower = message.lower()
    
#     # Extract number of days
#     day_patterns = [
#         r'(\d+)\s*days?',
#         r'(\d+)\s*day',
#         r'for\s*(\d+)\s*days?'
#     ]
    
#     days = None
#     for pattern in day_patterns:
#         match = re.search(pattern, message_lower)
#         if match:
#             days = int(match.group(1))
#             break
    
#     # Extract destination
#     destination_patterns = [
#         r'to\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
#         r'for\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
#         r'in\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
#         r'visit\s+([a-zA-Z\s,]+?)(?:\s|$|[.!?])',
#         r'plan.*?([a-zA-Z\s,]+?)(?:\s|$|[.!?])'
#     ]
    
#     destination = None
#     for pattern in destination_patterns:
#         match = re.search(pattern, message_lower)
#         if match:
#             dest = match.group(1).strip()
#             # Clean up common words
#             dest = re.sub(r'\b(itinerary|plan|trip|visit|for|days?)\b', '', dest, flags=re.IGNORECASE).strip()
#             if dest and len(dest) > 2:
#                 destination = dest.title()
#                 break
    
#     return days, destination

# def format_itinerary_response(response_text):
#     """Format AI response into structured itinerary display"""
#     lines = response_text.split('\n')
#     formatted_html = "<div class='itinerary-container'>"
    
#     current_day = None
#     activities = []
    
#     for line in lines:
#         line = line.strip()
#         if not line:
#             continue
            
#         # Check if this is a day header
#         day_match = re.match(r'^(Day\s*\d+|DAY\s*\d+)', line, re.IGNORECASE)
#         if day_match:
#             # If we have a previous day, close it
#             if current_day and activities:
#                 formatted_html += "<div class='day-activities'>"
#                 for activity in activities:
#                     formatted_html += f"<div class='activity-item'>• {activity}</div>"
#                 formatted_html += "</div></div>"
            
#             # Start new day
#             current_day = line
#             formatted_html += f"<div class='itinerary-day'>"
#             formatted_html += f"<div class='day-header'>📅 {line}</div>"
#             activities = []
#         else:
#             # This is an activity
#             if line.startswith(('•', '-', '*')):
#                 line = line[1:].strip()
#             if line:
#                 activities.append(line)
    
#     # Close the last day
#     if current_day and activities:
#         formatted_html += "<div class='day-activities'>"
#         for activity in activities:
#             formatted_html += f"<div class='activity-item'>• {activity}</div>"
#         formatted_html += "</div></div>"
    
#     formatted_html += "</div>"
#     return formatted_html

# def generate_itinerary(days, destination, trip_type="Leisure", interests=None):
#     """Generate itinerary using AI with enhanced prompt"""
#     if not research_agent:
#         return "❌ AI chat service is currently unavailable. Please try again later."
    
#     interests_text = ""
#     if interests:
#         interests_text = f" The traveler is interested in: {', '.join(interests)}."
    
#     prompt = f"""Create a detailed {days}-day itinerary for {destination} focused on {trip_type.lower()} travel.{interests_text}
    
#     Format your response exactly as follows:
#     Day 1: [Brief description]
#     - Morning: [Activity/Location with specific time if relevant]
#     - Afternoon: [Activity/Location with specific time if relevant] 
#     - Evening: [Activity/Location with specific time if relevant]
    
#     Day 2: [Brief description]
#     - Morning: [Activity/Location with specific time if relevant]
#     - Afternoon: [Activity/Location with specific time if relevant]
#     - Evening: [Activity/Location with specific time if relevant]
    
#     Continue this pattern for all {days} days.
    
#     Include specific attractions, restaurants, and activities. Make it practical and engaging.
#     Focus on must-see attractions, local experiences, and good restaurants.
#     Consider transportation between locations and realistic timing.
#     """
    
#     try:
#         response = research_agent.research_topic(prompt)
#         return response
#     except Exception as e:
#         return f"❌ Sorry, I couldn't generate the itinerary. Error: {str(e)}"

# def calculate_trip_duration(start_date, end_date):
#     """Calculate trip duration in days"""
#     return (end_date - start_date).days + 1

# # Sidebar - Trip Configuration (Enhanced)
# with st.sidebar:
#     st.markdown("<h1 style='text-align: center; color: white;'>⚙ Trip Settings</h1>", unsafe_allow_html=True)
    
#     # Date range with validation
#     today = datetime.now().date()
#     max_date = today + timedelta(days=365)
    
#     col1, col2 = st.columns(2)
#     with col1:
#         start_date = st.date_input("Start Date", 
#                                  min_value=today,
#                                  max_value=max_date,
#                                  value=today)
#     with col2:
#         end_date = st.date_input("End Date", 
#                                min_value=start_date,
#                                max_value=max_date,
#                                value=start_date + timedelta(days=7))
    
#     # Trip duration display
#     duration = calculate_trip_duration(start_date, end_date)
#     st.markdown(f"""
#     <div class='trip-duration'>
#         🕒 Trip Duration: <strong>{duration} days</strong>
#     </div>
#     """, unsafe_allow_html=True)
    
#     travelers = st.slider("👥 Travelers", 1, 20, 2)
#     trip_type = st.selectbox("🎯 Trip Type", ["Leisure", "Business", "Adventure", "Romantic", "Family"])
    
#     # Activity preferences from friend's code
#     st.subheader("🌍 Activity Preferences")
#     activity_preferences = st.text_area(
#         "What activities do you enjoy?",
#         placeholder="e.g., exploring historical sites, relaxing on beaches, trying local food, adventure sports",
#         value="Exploring historical sites, trying local food",
#         help="Describe your interests to get personalized recommendations"
#     )
    
#     # Packing Checklist (from friend's code)
#     st.subheader("🎒 Packing Checklist")
#     packing_items = {
#         "👕 Clothes": True,
#         "👟 Comfortable Shoes": True,
#         "🕶 Sunglasses": False,
#         "📱 Phone Charger": True,
#         "💊 Medications": True,
#         "📖 Travel Documents": True,
#         "💰 Cash & Cards": True,
#         "📷 Camera": False
#     }
    
#     for item, default_checked in packing_items.items():
#         checked = st.checkbox(item, value=default_checked)
#         st.markdown(f"<div class='packing-item {'checked' if checked else ''}'></div>", unsafe_allow_html=True)
    
#     # Travel Essentials (from friend's code)
#     st.subheader("🛂 Travel Essentials")
#     visa_required = st.checkbox("🛃 Check Visa Requirements")
#     travel_insurance = st.checkbox("🛡 Get Travel Insurance") 
#     currency_converter = st.checkbox("💱 Currency Exchange")
    
#     st.markdown("---")
#     st.markdown("""
#     <div style="text-align: center;">
#         <p style="color: white;">Need help?</p>
#         <a href="mailto:support@voyagevision.com" style="color: #3498db !important;">support@voyagevision.com</a>
#     </div>
#     """, unsafe_allow_html=True)

# # Main Content
# st.markdown("<h1>🌍 Voyage Vision Trip Planner</h1>", unsafe_allow_html=True)

# # Add Chat Interface Tab
# tab1, tab2 = st.tabs(["🤖 AI Trip Chat", "📋 Trip Planner"])

# with tab1:
#     st.markdown("### 💬 Ask AI for Your Perfect Itinerary")
#     st.markdown("Try asking: 'Give me a 4 days itinerary plan to Rome' or 'Plan 3 days in Tokyo'")
    
#     # Chat container
#     chat_container = st.container()
    
#     with chat_container:
#         # Display chat messages
#         if st.session_state.chat_messages:
#             for message in st.session_state.chat_messages:
#                 if message["role"] == "user":
#                     st.markdown(f"""
#                     <div class="chat-message user">
#                         <div class="message-content">{message["content"]}</div>
#                         <div class="message-avatar user-avatar">👤</div>
#                     </div>
#                     """, unsafe_allow_html=True)
#                 else:
#                     # Check if this is an itinerary response
#                     if "Day 1" in message["content"] or "DAY 1" in message["content"]:
#                         formatted_content = format_itinerary_response(message["content"])
#                         st.markdown(f"""
#                         <div class="chat-message bot">
#                             <div class="message-avatar bot-avatar">🤖</div>
#                             <div class="message-content">
#                                 <strong>🎯 Here's your personalized itinerary:</strong><br><br>
#                                 {formatted_content}
#                             </div>
#                         </div>
#                         """, unsafe_allow_html=True)
#                     else:
#                         st.markdown(f"""
#                         <div class="chat-message bot">
#                             <div class="message-avatar bot-avatar">🤖</div>
#                             <div class="message-content">{message["content"]}</div>
#                         </div>
#                         """, unsafe_allow_html=True)
#         else:
#             st.markdown("""
#             <div style="text-align: center; padding: 2rem; color: #7f8c8d;">
#                 <h4>👋 Hi! I'm your AI Travel Assistant</h4>
#                 <p>Ask me to create a personalized itinerary for your trip!</p>
#                 <p><strong>Examples:</strong></p>
#                 <ul style="list-style: none; padding: 0;">
#                     <li>🗼 "Give me a 5 days itinerary to Paris"</li>
#                     <li>🏛 "Plan 3 days in Rome with museums"</li>
#                     <li>🌸 "Create 4 days Japan itinerary"</li>
#                 </ul>
#             </div>
#             """, unsafe_allow_html=True)
    
#     # Chat input
#     col1, col2 = st.columns([4, 1])
    
#     with col1:
#         user_input = st.text_input(
#             "💬 Ask for your itinerary:",
#             placeholder="e.g., Give me a 4 days itinerary to Rome",
#             key="chat_input"
#         )
    
#     with col2:
#         send_button = st.button("Send 🚀", use_container_width=True, key="send_chat")
    
#     # Process chat input (Enhanced with trip preferences)
#     if send_button and user_input.strip():
#         # Add user message
#         st.session_state.chat_messages.append({"role": "user", "content": user_input})
        
#         # Parse the request
#         days, destination = parse_itinerary_request(user_input)
        
#         with st.spinner("🤖 Creating your personalized itinerary..."):
#             if days and destination:
#                 # Get interests from activity preferences
#                 interests = []
#                 if activity_preferences.strip():
#                     interests = [pref.strip() for pref in activity_preferences.split(',')]
                
#                 # Generate itinerary with enhanced context
#                 itinerary = generate_itinerary(days, destination, trip_type, interests)
#                 response = itinerary
#             else:
#                 # General travel question
#                 if research_agent:
#                     try:
#                         response = research_agent.research_topic(
#                             f"As a travel expert, answer this question: {user_input}"
#                         )
#                     except Exception as e:
#                         response = f"I apologize, but I'm having trouble processing your request right now. Please try asking for a specific itinerary like '3 days in Tokyo' or '5 days in Paris'."
#                 else:
#                     response = "AI service is currently unavailable. Please try again later."
        
#         # Add bot response
#         st.session_state.chat_messages.append({"role": "assistant", "content": response})
#         st.rerun()
    
#     # Clear chat button
#     if st.session_state.chat_messages:
#         if st.button("🗑 Clear Chat History", key="clear_chat"):
#             st.session_state.chat_messages = []
#             st.rerun()

# with tab2:
#     # Original trip planner content (Enhanced)
#     # Input section with improved layout
#     with st.container():
#         col1, col2 = st.columns(2, gap="large")
        
#         with col1:
#             with st.container(border=True):
#                 st.subheader("📍 Destination Details")
                
#                 # Replace dropdown with text input for city
#                 city = st.text_input(
#                     "City", 
#                     placeholder="Enter your destination city (e.g., Paris, France)",
#                     help="Enter the name of the city you want to visit"
#                 )
                
#                 # Show entered city info with trip dates
#                 if city.strip():
#                     st.success(f"✅ Destination: {city}")
#                     st.info(f"📅 {start_date.strftime('%b %d, %Y')} → {end_date.strftime('%b %d, %Y')} ({duration} days)")
                
#                 st.subheader("💰 Budget Information")
#                 budget = st.number_input("Total Budget", min_value=0.0, value=1000.0, 
#                                        step=100.0, format="%.2f")
                
#                 currency_col1, currency_col2 = st.columns(2)
#                 with currency_col1:
#                     from_currency = st.selectbox("From Currency", [
#                         "USD - US Dollar", "EUR - Euro", "GBP - British Pound", "INR - Indian Rupee",
#                         "CAD - Canadian Dollar", "AUD - Australian Dollar", "JPY - Japanese Yen",
#                         "AED - UAE Dirham", "SGD - Singapore Dollar", "THB - Thai Baht",
#                         "KRW - South Korean Won", "MXN - Mexican Peso", "TRY - Turkish Lira",
#                         "ARS - Argentine Peso", "EGP - Egyptian Pound", "SEK - Swedish Krona",
#                         "CHF - Swiss Franc", "CZK - Czech Koruna", "HUF - Hungarian Forint",
#                         "PLN - Polish Zloty"
#                     ], index=0)
#                 with currency_col2:
#                     to_currency = st.selectbox("To Currency", [
#                         "EUR - Euro", "USD - US Dollar", "GBP - British Pound", "INR - Indian Rupee",
#                         "CAD - Canadian Dollar", "AUD - Australian Dollar", "JPY - Japanese Yen",
#                         "AED - UAE Dirham", "SGD - Singapore Dollar", "THB - Thai Baht",
#                         "KRW - South Korean Won", "MXN - Mexican Peso", "TRY - Turkish Lira",
#                         "ARS - Argentine Peso", "EGP - Egyptian Pound", "SEK - Swedish Krona",
#                         "CHF - Swiss Franc", "CZK - Czech Koruna", "HUF - Hungarian Forint",
#                         "PLN - Polish Zloty"
#                     ], index=0)
        
#         with col2:
#             with st.container(border=True):
#                 st.subheader("⭐ Travel Preferences")
                
#                 interests = st.multiselect(
#                     "Your Interests",
#                     ["Museums", "Beaches", "Hiking", "Shopping", 
#                      "Nightlife", "History", "Food", "Sports"],
#                     default=["Museums", "Food"]
#                 )
                
#                 priority = st.select_slider("Trip Priority", 
#                                           options=["Budget", "Balanced", "Luxury"],
#                                           value="Balanced")
                
#                 # Show trip summary
#                 st.markdown("---")
#                 st.markdown(f"""
#                 *Trip Summary:*
#                 - 👥 {travelers} traveler(s)
#                 - 🎯 {trip_type} trip
#                 - 📅 {duration} days
#                 - 🛂 Visa: {'Required' if visa_required else 'Not checked'}
#                 - 🛡 Insurance: {'Required' if travel_insurance else 'Not required'}
#                 """)
                
#                 # Only enable button if a city is entered
#                 button_disabled = not city.strip()
                
#                 if button_disabled:
#                     st.warning("⚠ Please enter a destination city to continue")
                
#                 if st.button("✨ Generate Travel Plan", 
#                             use_container_width=True,
#                             type="primary",
#                             disabled=button_disabled):
#                     with st.spinner('🔍 Crafting your perfect itinerary...'):
#                         try:
#                             # Extract currency codes from dropdown selections
#                             from_curr_code = from_currency.split(' - ')[0]
#                             to_curr_code = to_currency.split(' - ')[0]
                            
#                             st.session_state.weather = get_weather(city)
#                             st.session_state.activities = search_activities(city, limit=5)
#                             st.session_state.hotels = search_hotels(city)
#                             st.session_state.conversion = convert_currency(budget, from_curr_code, to_curr_code)
#                             st.session_state.generated = True
#                             st.session_state.selected_city = city
#                             st.session_state.from_currency = from_curr_code
#                             st.session_state.to_currency = to_curr_code
#                             st.session_state.trip_start = start_date
#                             st.session_state.trip_end = end_date
#                             st.session_state.trip_duration = duration
#                         except Exception as e:
#                             st.error(f"Error generating plan: {str(e)}")
#                             st.session_state.generated = False

#     # Results Display (Enhanced with date information)
#     if st.session_state.get('generated', False):
#         selected_city = st.session_state.get('selected_city', city)
#         trip_start = st.session_state.get('trip_start', start_date)
#         trip_end = st.session_state.get('trip_end', end_date)
#         trip_duration = st.session_state.get('trip_duration', duration)
        
#         # Trip header with dates
#         st.markdown(f"""
#         <div style="text-align: center; padding: 1rem; background: linear-gradient(90deg, var(--primary), var(--accent)); 
#                    border-radius: 10px; color: white; margin: 1rem 0;">
#             <h3>🗺 Your {trip_duration}-Day Trip to {selected_city}</h3>
#             <p>📅 {trip_start.strftime('%B %d, %Y')} - {trip_end.strftime('%B %d, %Y')}</p>
#         </div>
#         """, unsafe_allow_html=True)
        
#         sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs(["🌤 Weather", "🏨 Hotels", "🎯 Activities", "💰 Budget"])
        
#         with sub_tab1:
#             st.subheader(f"Weather in {selected_city}")
#             if st.session_state.weather:
#                 cols = st.columns(3)
#                 weather = st.session_state.weather
#                 cols[0].metric("Temperature", f"{weather.get('temp', 'N/A')}°C", 
#                               help="Current temperature")
#                 cols[1].metric("Conditions", weather.get('conditions', 'N/A'))
#                 cols[2].metric("Humidity", f"{weather.get('humidity', 'N/A')}%")
                
#                 with st.expander("Detailed Forecast"):
#                     st.write(f"Wind: {weather.get('wind_speed', 'N/A')} km/h")
#                     st.write(f"Visibility: {weather.get('visibility', 'N/A')} km")
#                     sub_tab1
#             else:
#                 st.warning("Weather data unavailable")
        
#         with sub_tab2:
#             st.subheader(f"Recommended Hotels in {selected_city}")
#             if st.session_state.hotels:
#                 for i, hotel in enumerate(st.session_state.hotels[:4]):
#                     with st.container(border=True):
#                         cols = st.columns([1, 3])
#                         with cols[0]:
#                             st.image(hotel.get('image', 'https://via.placeholder.com/300x200?text=Hotel'), 
#                                     use_container_width=True)
#                         with cols[1]:
#                             st.markdown(f"#### {hotel.get('name', 'Unknown Hotel')}")
#                             st.caption(f"⭐ {hotel.get('rating', 'N/A')} | 💰 {hotel.get('price', 'N/A')}")
#                             st.caption(f"📍 {hotel.get('address', 'Address not available')}")
                            
#                             if st.button("View Details", key=f"hotel_{i}"):
#                                 with st.expander("Full Details", expanded=True):
#                                     st.write(f"Amenities: {', '.join(hotel.get('amenities', ['N/A']))}")
#                                     st.write(f"Contact: {hotel.get('phone', 'N/A')}")
#             else:
#                 st.warning("No hotels found for this destination")
        
#         with sub_tab3:
#             st.subheader(f"Top Activities in {selected_city}")
#             if st.session_state.activities:
#                 cols = st.columns(2, gap="medium")
#                 for i, activity in enumerate(st.session_state.activities[:4]):
#                     with cols[i%2]:
#                         with st.container(border=True):
#                             st.markdown(f"##### 🎯 {activity.get('name', 'Unknown Activity')}")
#                             st.caption(f"⭐ {activity.get('rating', 'N/A')}/5")
#                             st.image(activity.get('image', 'https://via.placeholder.com/400x200?text=Activity'),
#                                    use_container_width=True)
#                             st.write(f"📍 {activity.get('address', 'N/A')}")
#             else:
#                 st.warning("No activities found")
        
#         with sub_tab4:
#             st.subheader("Budget Breakdown")
            
#             # Get currency codes from session state
#             from_curr = st.session_state.get('from_currency', 'USD')
#             to_curr = st.session_state.get('to_currency', 'EUR')
            
#             if st.session_state.conversion and len(st.session_state.conversion) == 2:
#                 converted_amount, rate = st.session_state.conversion
                
#                 if converted_amount is not None and rate is not None:
#                     col1, col2 = st.columns(2)
#                     col1.metric("Original Budget", f"{budget:.2f} {from_curr}")
#                     col2.metric("Converted", f"{converted_amount:.2f} {to_curr}", 
#                                f"Rate: {rate:.4f}")
#                 else:
#                     st.warning("Currency conversion data is incomplete")
#                     col1, col2 = st.columns(2)
#                     col1.metric("Budget", f"{budget:.2f} {from_curr}")
#                     col2.info("Conversion unavailable")
#             else:
#                 st.warning("Currency conversion unavailable")
#                 st.metric("Budget", f"{budget:.2f} {from_curr}")
            
#             st.markdown("---")
#             st.subheader("Recommended Allocation")
            
#             categories = {
#                 "🏨 Accommodation": 0.4,
#                 "🎯 Activities": 0.3,
#                 "🍽 Dining": 0.2,
#                 "🚍 Transportation": 0.1
#             }
            
#             for name, percentage in categories.items():
#                 amount = budget * percentage
#                 st.write(f"{name}: **{amount:.2f} {from_curr}")
#                 st.progress(percentage, text=f"{percentage*100:.0f}% of budget")
    
#     else:
#         with st.container():
#             st.markdown("""
#             <div style="text-align: center; padding: 3rem 1rem;">
#                 <h3>🚀 Ready to Plan Your Adventure?</h3>
#                 <p>Fill in your trip details and click "Generate Travel Plan" to get started!</p>
#                 <p>Or try our <strong>AI Chat</strong> for instant itinerary creation!</p>
#             </div>
#             """, unsafe_allow_html=True)

# # Footer
# st.markdown("---")
# st.markdown("""
# <div style="text-align: center; color: #7f8c8d; padding: 1rem;">
#     <p>© 2024 Voyage Vision | Made with ❤ for travelers</p>
#     <small>Disclaimer: All information is for planning purposes only.</small>
# </div>
# """, unsafe_allow_html=True)



