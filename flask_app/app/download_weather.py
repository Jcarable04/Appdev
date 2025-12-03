from nasapower import get_power
import pandas as pd

# Coordinates for Oriental Mindoro
lon, lat = 121.6, 13.4

data = get_power(
    community='ag',
    lon=lon, lat=lat,
    start=2015, end=2025,
    parameters=['T2M_MAX', 'T2M_MIN', 'PRECTOT', 'RH2M', 'WS2M', 'ALLSKY_SFC_SW_DWN']
)
data.to_csv("mindoro_weather.csv")