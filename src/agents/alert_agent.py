
def alert_node(state):
    """Process weather and air-quality alerts."""

    forecast = state.get("forecast", {})
    alerts = forecast.get("alerts", [])

    if alerts:
        print(f"Alert Agent: {len(alerts)} alert(s) detected.")
    else:
        print("Alert Agent: No active alerts.")

    return {
        "alerts": alerts
    }
