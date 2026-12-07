
# AgentWeather configurable alert rules

# US AQI category thresholds
AQI_LEVELS = [
    (50, "Good"),
    (100, "Moderate"),
    (150, "Unhealthy for Sensitive Groups"),
    (200, "Unhealthy"),
    (300, "Very Unhealthy"),
    (float("inf"), "Hazardous"),
]

# Initial configurable weather thresholds
WEATHER_THRESHOLDS = {
    "temperature": {
        "warning": 35,
        "critical": 40,
    },
    "precipitation": {
        "warning": 5,
        "critical": 15,
    },
    "humidity": {
        "warning": 85,
        "critical": 95,
    },
    "wind_speed": {
        "warning": 10,
        "critical": 15,
    },
}


def get_aqi_level(aqi):
    """Return the US AQI category for a given AQI value."""
    if aqi is None or aqi < 0:
        return None

    for upper_limit, level in AQI_LEVELS:
        if aqi <= upper_limit:
            return level


def evaluate_alerts(forecast):
    """
    Evaluate a one-hour weather forecast.

    Args:
        forecast: Dictionary containing forecast values.

    Returns:
        List of generated alerts.
    """
    alerts = []

    if forecast.get("aqi") is not None:
        aqi = forecast["aqi"]
        level = get_aqi_level(aqi)

        if level not in ("Good", "Moderate", None):
            alerts.append({
                "variable": "aqi",
                "level": level,
                "value": aqi,
                "message": f"Air quality alert: {level} (AQI: {aqi}).",
            })

    for variable, thresholds in WEATHER_THRESHOLDS.items():
        value = forecast.get(variable)

        if value is None:
            continue

        if value >= thresholds["critical"]:
            severity = "critical"
        elif value >= thresholds["warning"]:
            severity = "warning"
        else:
            continue

        alerts.append({
            "variable": variable,
            "level": severity,
            "value": value,
            "message": (
                f"{severity.title()} {variable.replace('_', ' ')} "
                f"alert: {value}."
            ),
        })

    return alerts
