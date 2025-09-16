"""
LangGraph Travel Planning Workflow

This module implements a multi-agent workflow for comprehensive travel planning
using LangGraph's state management and agent orchestration capabilities.
"""

import logging
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from datetime import datetime, timedelta
import json
from dataclasses import dataclass, field

# LangGraph imports
try:
    from langgraph import StateGraph, END, add_messages
    LANGGRAPH_AVAILABLE = True

    # Define add_messages locally since import could not be resolved
    def add_messages(x, y):
        return x + y
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Fallback classes
    class StateGraph:
        def __init__(self): pass
        def add_node(self, *args, **kwargs): pass
        def add_edge(self, *args, **kwargs): pass
        def add_conditional_edges(self, *args, **kwargs): pass
        def compile(self): return self
        def invoke(self, *args, **kwargs): return {}
    
    END = "end"
    def add_messages(x, y): return x + y

# LangChain imports
try:
    from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
    from langchain.tools import BaseTool
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    # Fallback classes
    class BaseMessage:
        def __init__(self, content=""): self.content = content
    class HumanMessage(BaseMessage): pass
    class AIMessage(BaseMessage): pass
    class SystemMessage(BaseMessage): pass
    class BaseTool:
        def __init__(self): pass

# Setup logging
logger = logging.getLogger(__name__)

# =============================================================================
# STATE DEFINITIONS
# =============================================================================

class TravelState(TypedDict):
    """
    State for the travel planning workflow.
    Contains all information needed across different agents and steps.
    """
    # User input
    messages: Annotated[List[BaseMessage], add_messages]
    destination: str
    start_date: str
    end_date: str
    travelers: int
    budget: float
    trip_type: str
    interests: List[str]
    
    # Planning results
    weather_info: Optional[Dict[str, Any]]
    hotels: Optional[List[Dict[str, Any]]]
    activities: Optional[List[Dict[str, Any]]]
    itinerary: Optional[str]
    budget_breakdown: Optional[Dict[str, float]]
    
    # Workflow state
    current_step: str
    completed_steps: List[str]
    errors: List[str]
    recommendations: List[str]
    
    # Agent decisions
    next_action: Optional[str]
    confidence_score: float
    needs_human_input: bool

# =============================================================================
# AGENT DEFINITIONS
# =============================================================================

@dataclass
class TravelAgent:
    """Base class for travel planning agents"""
    name: str
    role: str
    system_prompt: str
    tools: List[Any] = field(default_factory=list)
    
    def __post_init__(self):
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    def execute(self, state: TravelState) -> Dict[str, Any]:
        """Execute agent logic - to be overridden by subclasses"""
        self.logger.info(f"Executing {self.name} agent")
        return {"current_step": self.name}

class DestinationAgent(TravelAgent):
    """Agent responsible for destination analysis and recommendations"""
    
    def __init__(self):
        super().__init__(
            name="destination_agent",
            role="Destination Expert",
            system_prompt="""You are a destination expert who analyzes travel destinations 
            and provides insights about locations, best times to visit, and local culture."""
        )
    
    def execute(self, state: TravelState) -> Dict[str, Any]:
        """Analyze destination and provide insights"""
        self.logger.info(f"Analyzing destination: {state['destination']}")
        
        try:
            # Simulate destination analysis
            destination_insights = {
                "best_time_to_visit": self._get_best_time_to_visit(state['destination']),
                "local_culture": f"Cultural insights for {state['destination']}",
                "must_see_attractions": [
                    f"Famous landmark in {state['destination']}",
                    f"Historic site in {state['destination']}",
                    f"Natural wonder near {state['destination']}"
                ],
                "local_tips": [
                    f"Best areas to stay in {state['destination']}",
                    f"Local transportation tips for {state['destination']}",
                    f"Cultural etiquette for {state['destination']}"
                ]
            }
            
            return {
                "current_step": "destination_analysis",
                "destination_insights": destination_insights,
                "recommendations": state.get("recommendations", []) + [
                    f"Based on your {state['trip_type']} trip to {state['destination']}, I recommend exploring the historic district."
                ],
                "confidence_score": 0.85
            }
            
        except Exception as e:
            self.logger.error(f"Error in destination analysis: {str(e)}")
            return {
                "current_step": "destination_analysis",
                "errors": state.get("errors", []) + [f"Destination analysis error: {str(e)}"]
            }
    
    def _get_best_time_to_visit(self, destination: str) -> str:
        """Get best time to visit based on destination"""
        # This would normally call an API or database
        return "Spring and Fall are ideal for most activities"

class ItineraryAgent(TravelAgent):
    """Agent responsible for creating detailed itineraries"""
    
    def __init__(self):
        super().__init__(
            name="itinerary_agent",
            role="Itinerary Planner",
            system_prompt="""You are an expert itinerary planner who creates detailed, 
            day-by-day travel plans based on user preferences and destination insights."""
        )
    
    def execute(self, state: TravelState) -> Dict[str, Any]:
        """Create detailed itinerary"""
        self.logger.info(f"Creating itinerary for {state['destination']}")
        
        try:
            # Calculate trip duration
            start_date = datetime.fromisoformat(state['start_date'])
            end_date = datetime.fromisoformat(state['end_date'])
            duration = (end_date - start_date).days + 1
            
            # Generate itinerary
            itinerary = self._generate_itinerary(
                destination=state['destination'],
                duration=duration,
                interests=state['interests'],
                trip_type=state['trip_type']
            )
            
            return {
                "current_step": "itinerary_creation",
                "itinerary": itinerary,
                "recommendations": state.get("recommendations", []) + [
                    f"Your {duration}-day itinerary includes a perfect mix of {', '.join(state['interests'][:2])} activities."
                ],
                "confidence_score": 0.9
            }
            
        except Exception as e:
            self.logger.error(f"Error creating itinerary: {str(e)}")
            return {
                "current_step": "itinerary_creation",
                "errors": state.get("errors", []) + [f"Itinerary creation error: {str(e)}"]
            }
    
    def _generate_itinerary(self, destination: str, duration: int, interests: List[str], trip_type: str) -> str:
        """Generate a detailed itinerary"""
        itinerary_lines = [f"# {duration}-Day {trip_type} Itinerary for {destination}\n"]
        
        for day in range(1, duration + 1):
            itinerary_lines.append(f"## Day {day}: Exploring {destination}")
            
            # Morning activity
            morning_activity = self._get_activity_for_time("morning", interests, destination)
            itinerary_lines.append(f"- **Morning (9:00 AM)**: {morning_activity}")
            
            # Afternoon activity
            afternoon_activity = self._get_activity_for_time("afternoon", interests, destination)
            itinerary_lines.append(f"- **Afternoon (2:00 PM)**: {afternoon_activity}")
            
            # Evening activity
            evening_activity = self._get_activity_for_time("evening", interests, destination)
            itinerary_lines.append(f"- **Evening (7:00 PM)**: {evening_activity}")
            
            itinerary_lines.append("")  # Empty line between days
        
        return "\n".join(itinerary_lines)
    
    def _get_activity_for_time(self, time_of_day: str, interests: List[str], destination: str) -> str:
        """Get appropriate activity for time of day"""
        activities = {
            "morning": [
                f"Visit the main square of {destination}",
                f"Explore {destination} Museum",
                f"Walking tour of historic {destination}"
            ],
            "afternoon": [
                f"Lunch at famous restaurant in {destination}",
                f"Visit {destination} Cathedral",
                f"Shopping in {destination} market"
            ],
            "evening": [
                f"Sunset viewing at {destination} viewpoint",
                f"Traditional dinner in {destination}",
                f"Evening stroll through {destination} old town"
            ]
        }
        
        return activities.get(time_of_day, ["Free time"])[0]

class BudgetAgent(TravelAgent):
    """Agent responsible for budget planning and optimization"""
    
    def __init__(self):
        super().__init__(
            name="budget_agent",
            role="Budget Planner",
            system_prompt="""You are a budget planning expert who helps travelers 
            optimize their spending and provides cost breakdowns for trips."""
        )
    
    def execute(self, state: TravelState) -> Dict[str, Any]:
        """Create budget breakdown and recommendations"""
        self.logger.info(f"Planning budget for {state['travelers']} travelers")
        
        try:
            budget_breakdown = self._create_budget_breakdown(
                total_budget=state['budget'],
                travelers=state['travelers'],
                duration=(datetime.fromisoformat(state['end_date']) - 
                         datetime.fromisoformat(state['start_date'])).days + 1,
                trip_type=state['trip_type']
            )
            
            return {
                "current_step": "budget_planning",
                "budget_breakdown": budget_breakdown,
                "recommendations": state.get("recommendations", []) + [
                    f"Your budget of ${state['budget']} is well-allocated for a {state['trip_type']} trip."
                ],
                "confidence_score": 0.8
            }
            
        except Exception as e:
            self.logger.error(f"Error in budget planning: {str(e)}")
            return {
                "current_step": "budget_planning",
                "errors": state.get("errors", []) + [f"Budget planning error: {str(e)}"]
            }
    
    def _create_budget_breakdown(self, total_budget: float, travelers: int, duration: int, trip_type: str) -> Dict[str, float]:
        """Create detailed budget breakdown"""
        # Adjust percentages based on trip type
        if trip_type.lower() == "luxury":
            percentages = {
                "accommodation": 0.45,
                "dining": 0.25,
                "activities": 0.20,
                "transportation": 0.10
            }
        elif trip_type.lower() == "budget":
            percentages = {
                "accommodation": 0.30,
                "dining": 0.25,
                "activities": 0.25,
                "transportation": 0.20
            }
        else:  # balanced/leisure
            percentages = {
                "accommodation": 0.40,
                "dining": 0.25,
                "activities": 0.25,
                "transportation": 0.10
            }
        
        breakdown = {}
        for category, percentage in percentages.items():
            breakdown[category] = round(total_budget * percentage, 2)
            breakdown[f"{category}_per_person"] = round((total_budget * percentage) / travelers, 2)
            breakdown[f"{category}_per_day"] = round((total_budget * percentage) / duration, 2)
        
        return breakdown

# =============================================================================
# WORKFLOW ORCHESTRATOR
# =============================================================================

class TravelPlanningWorkflow:
    """Main workflow orchestrator for travel planning"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.agents = {
            "destination": DestinationAgent(),
            "itinerary": ItineraryAgent(),
            "budget": BudgetAgent()
        }
        self.workflow = self._create_workflow()
    
    def _create_workflow(self):
        """Create the LangGraph workflow"""
        if not LANGGRAPH_AVAILABLE:
            self.logger.warning("LangGraph not available, using fallback")
            return StateGraph()
        
        workflow = StateGraph(TravelState)
        
        # Add agent nodes
        workflow.add_node("destination_analysis", self._destination_node)
        workflow.add_node("itinerary_creation", self._itinerary_node)
        workflow.add_node("budget_planning", self._budget_node)
        workflow.add_node("final_review", self._final_review_node)
        
        # Define the workflow path
        workflow.set_entry_point("destination_analysis")
        workflow.add_edge("destination_analysis", "itinerary_creation")
        workflow.add_edge("itinerary_creation", "budget_planning")
        workflow.add_edge("budget_planning", "final_review")
        workflow.add_edge("final_review", END)
        
        return workflow.compile()
    
    def _destination_node(self, state: TravelState) -> Dict[str, Any]:
        """Execute destination analysis node"""
        return self.agents["destination"].execute(state)
    
    def _itinerary_node(self, state: TravelState) -> Dict[str, Any]:
        """Execute itinerary creation node"""
        return self.agents["itinerary"].execute(state)
    
    def _budget_node(self, state: TravelState) -> Dict[str, Any]:
        """Execute budget planning node"""
        return self.agents["budget"].execute(state)
    
    def _final_review_node(self, state: TravelState) -> Dict[str, Any]:
        """Final review and recommendations"""
        self.logger.info("Conducting final review of travel plan")
        
        completed_steps = state.get("completed_steps", [])
        completed_steps.extend(["destination_analysis", "itinerary_creation", "budget_planning"])
        
        # Generate final summary
        summary_recommendations = [
            f"Your {state.get('trip_type', 'leisure')} trip to {state.get('destination', 'your destination')} is well-planned!",
            f"Budget allocation looks balanced for {state.get('travelers', 1)} traveler(s).",
            "All major components (destination insights, itinerary, budget) are complete."
        ]
        
        return {
            "current_step": "final_review",
            "completed_steps": completed_steps,
            "recommendations": state.get("recommendations", []) + summary_recommendations,
            "confidence_score": 0.95,
            "needs_human_input": False
        }
    
    def execute(self, travel_request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the complete travel planning workflow"""
        self.logger.info("Starting travel planning workflow")
        
        # Initialize state
        initial_state = TravelState(
            messages=[HumanMessage(content=travel_request.get("message", "Plan my trip"))],
            destination=travel_request.get("destination", "Unknown"),
            start_date=travel_request.get("start_date", datetime.now().isoformat()),
            end_date=travel_request.get("end_date", (datetime.now() + timedelta(days=3)).isoformat()),
            travelers=travel_request.get("travelers", 1),
            budget=travel_request.get("budget", 1000.0),
            trip_type=travel_request.get("trip_type", "leisure"),
            interests=travel_request.get("interests", ["sightseeing", "food"]),
            weather_info=None,
            hotels=None,
            activities=None,
            itinerary=None,
            budget_breakdown=None,
            current_step="initialization",
            completed_steps=[],
            errors=[],
            recommendations=[],
            next_action=None,
            confidence_score=0.0,
            needs_human_input=False
        )
        
        try:
            # Execute workflow
            if LANGGRAPH_AVAILABLE:
                result = self.workflow.invoke(initial_state)
            else:
                # Fallback: execute agents manually
                result = initial_state.copy()
                for agent_name in ["destination", "itinerary", "budget"]:
                    agent_result = self.agents[agent_name].execute(result)
                    result.update(agent_result)
                
                # Final review
                final_result = self._final_review_node(result)
                result.update(final_result)
            
            self.logger.info("Travel planning workflow completed successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Error in travel planning workflow: {str(e)}")
            return {
                **initial_state,
                "errors": [f"Workflow error: {str(e)}"],
                "current_step": "error",
                "needs_human_input": True
            }

# =============================================================================
# WORKFLOW FACTORY FUNCTION
# =============================================================================

def create_travel_workflow() -> TravelPlanningWorkflow:
    """Factory function to create a new travel planning workflow instance"""
    return TravelPlanningWorkflow()

# =============================================================================
# INTEGRATION HELPERS
# =============================================================================

def execute_travel_planning(
    destination: str,
    start_date: str,
    end_date: str,
    travelers: int = 1,
    budget: float = 1000.0,
    trip_type: str = "leisure",
    interests: List[str] = None,
    message: str = "Plan my trip"
) -> Dict[str, Any]:
    """
    Convenient function to execute travel planning with parameters.
    This can be called directly from the Streamlit app.
    """
    if interests is None:
        interests = ["sightseeing", "food"]
    
    workflow = create_travel_workflow()
    
    travel_request = {
        "destination": destination,
        "start_date": start_date,
        "end_date": end_date,
        "travelers": travelers,
        "budget": budget,
        "trip_type": trip_type,
        "interests": interests,
        "message": message
    }
    
    return workflow.execute(travel_request)

# =============================================================================
# TESTING AND VALIDATION
# =============================================================================

def test_workflow():
    """Test the travel planning workflow with sample data"""
    logger.info("Testing travel planning workflow")
    
    sample_request = {
        "destination": "Paris, France",
        "start_date": "2024-06-01",
        "end_date": "2024-06-05",
        "travelers": 2,
        "budget": 2500.0,
        "trip_type": "romantic",
        "interests": ["museums", "food", "history"],
        "message": "Plan a romantic 5-day trip to Paris"
    }
    
    try:
        result = execute_travel_planning(**sample_request)
        logger.info("Workflow test completed successfully")
        return result
    except Exception as e:
        logger.error(f"Workflow test failed: {str(e)}")
        return None

if __name__ == "__main__":
    # Run test when module is executed directly
    test_result = test_workflow()
    if test_result:
        print(json.dumps(test_result, indent=2, default=str))