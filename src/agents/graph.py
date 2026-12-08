
from langgraph.graph import StateGraph, START, END

from src.agents.state import AgentWeatherState
from src.agents.forecast_agent import forecast_node
from src.agents.alert_agent import alert_node
from src.agents.report_agent import report_node


def build_agent_graph():
    """Build the AgentWeather multi-agent workflow."""

    workflow = StateGraph(AgentWeatherState)

    # Register agents
    workflow.add_node("forecast", forecast_node)
    workflow.add_node("alerts", alert_node)
    workflow.add_node("report", report_node)

    # Define execution order
    workflow.add_edge(START, "forecast")
    workflow.add_edge("forecast", "alerts")
    workflow.add_edge("alerts", "report")
    workflow.add_edge("report", END)

    return workflow.compile()


# Compiled AgentWeather workflow
agent_graph = build_agent_graph()
