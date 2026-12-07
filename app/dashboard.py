import sys
from pathlib import Path

import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import predict_next_hour


st.set_page_config(
    page_title="AgentWeather | Karachi",
    page_icon="🌤️",
    layout="wide",
)

st.title("🌤️ AgentWeather")
st.subheader("AI-Powered Weather & Air Quality Forecast")
st.caption("Karachi, Pakistan | Next-Hour Forecast")

st.divider()


@st.cache_data(ttl=900)
def get_forecast():
    return predict_next_hour()


if st.button("🔄 Refresh Forecast", use_container_width=True):
    st.cache_data.clear()


try:
    with st.spinner("Collecting recent data and generating forecast..."):
        forecast = get_forecast()

    st.success(
        f"Forecast generated for {forecast['forecast_time']}"
    )

    st.markdown("### Weather Forecast")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Temperature",
        f"{forecast['temperature']:.1f} °C",
    )

    col2.metric(
        "Humidity",
        f"{forecast['humidity']:.1f} %",
    )

    col3.metric(
        "Wind Speed",
        f"{forecast['wind_speed']:.2f} m/s",
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Wind Direction",
        f"{forecast['wind_direction']:.1f}°",
    )

    col5.metric(
        "Precipitation",
        f"{forecast['precipitation']:.2f} mm",
    )

    col6.metric(
        "Rain Probability",
        f"{forecast['rain_probability'] * 100:.2f} %",
    )

    st.divider()

    st.markdown("### Air Quality")

    aqi = forecast["aqi"]

    st.metric("Air Quality Index (US AQI)", f"{aqi:.0f}")

    if aqi <= 50:
        st.success("Good air quality")
    elif aqi <= 100:
        st.info("Moderate air quality")
    elif aqi <= 150:
        st.warning("Unhealthy for sensitive groups")
    elif aqi <= 200:
        st.warning("Unhealthy air quality")
    elif aqi <= 300:
        st.error("Very unhealthy air quality")
    else:
        st.error("Hazardous air quality")

    st.divider()

    st.markdown("### Weather & Air Quality Alerts")

    alerts = forecast.get("alerts", [])

    if alerts:
        for alert in alerts:
            message = alert["message"]

            if alert["level"] == "critical":
                st.error(message)
            elif alert["level"] == "warning":
                st.warning(message)
            else:
                st.info(message)
    else:
        st.success("No active alerts for the forecast.")

    st.divider()

    st.markdown("### Forecast Information")

    st.write(f"**City:** {forecast['city']}")
    st.write(f"**Forecast time:** {forecast['forecast_time']}")
    st.write(f"**Data source:** {forecast['data_source']}")
    st.write("**Forecast horizon:** Next hour")

    st.caption(
        "AQI and precipitation use persistence baselines. "
        "Weather and air-quality inputs are modelled data, "
        "not direct local sensor measurements."
    )

except Exception as error:
    st.error("Unable to generate the forecast.")
    st.exception(error)
