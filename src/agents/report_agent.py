
from src.agents.forecast_agent import generate_forecast_insights


def report_node(state):
    """Generate an AI-powered weather report."""

    forecast = state.get("forecast", {})

    if not forecast:
        raise ValueError("Forecast data is missing.")

    insights = generate_forecast_insights(forecast)

    return {
        "insights": insights,
        "report": insights,
    }
