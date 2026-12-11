"""Run the AgentWeather multi-agent workflow."""

from src.agents.graph import agent_graph


def main():
    print("\nStarting AgentWeather AI workflow...")
    print("-" * 50)

    try:
        result = agent_graph.invoke({})

        forecast = result.get("forecast", {})
        alerts = result.get("alerts", [])
        report = result.get("report", "No report generated.")

        print("\nNEXT-HOUR FORECAST")
        print("-" * 50)

        for key, value in forecast.items():
            if key != "alerts":
                print(f"{key}: {value}")

        print("\nWEATHER ALERTS")
        print("-" * 50)

        if alerts:
            for alert in alerts:
                print(alert)
        else:
            print("No active alerts.")

        print("\nAI WEATHER REPORT")
        print("-" * 50)
        print(report)

        print("\nAgentWeather workflow completed successfully.")

    except Exception as error:
        print(f"\nAgentWeather workflow failed: {error}")
        raise


if __name__ == "__main__":
    main()
