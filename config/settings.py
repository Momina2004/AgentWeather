import os
from dotenv import load_dotenv

load_dotenv()

# Project location
CITY = "Karachi"
COUNTRY = "Pakistan"
LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "Asia/Karachi"

# API credentials
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_TOKEN = os.getenv("AQICN_API_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Hopsworks credentials
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")