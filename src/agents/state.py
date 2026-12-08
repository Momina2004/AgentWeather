
from typing import TypedDict, Any


class AgentWeatherState(TypedDict, total=False):
    forecast: dict[str, Any]
    insights: str
    alerts: list[dict[str, Any]]
    report: str
    error: str
