
from groq import Groq

from config.settings import GROQ_API_KEY


def create_groq_client():
    """Create and return a Groq API client."""

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return Groq(api_key=GROQ_API_KEY)


def generate_forecast_insights(forecast):
    """Generate natural-language insights from weather predictions."""

    client = create_groq_client()

    prompt = f"""
You are AgentWeather, an AI weather and air-quality assistant
for Karachi, Pakistan.

Analyze the following next-hour forecast:

Temperature: {forecast.get('temperature')} °C
Humidity: {forecast.get('humidity')} %
Wind speed: {forecast.get('wind_speed')} m/s
Wind direction: {forecast.get('wind_direction')} degrees
AQI: {forecast.get('aqi')}
Precipitation: {forecast.get('precipitation')} mm
Rain probability: {forecast.get('rain_probability')}

Existing alerts:
{forecast.get('alerts', [])}

Provide:
1. A short weather summary.
2. An explanation of important weather conditions.
3. Air-quality guidance based on the provided AQI.
4. Practical recommendations for residents.

Important:
- Use only the supplied forecast information.
- Do not invent weather measurements.
- Do not claim certainty beyond the one-hour forecast.
- Clearly distinguish model predictions from observed conditions.
- Keep the response clear and concise.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You are a careful weather and air-quality analyst."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=600,
    )

    return response.choices[0].message.content


from src.models.predict import predict_next_hour


def forecast_node(state):
    """Generate the next-hour weather forecast."""

    forecast = predict_next_hour()

    return {
        "forecast": forecast,
        "alerts": forecast.get("alerts", []),
    }
