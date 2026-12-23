"""GA1 descriptive analytics, kept separate from held-out model evaluation."""
import numpy as np
import pandas as pd

SEASONS=['Winter','Spring','Summer','Autumn']
WEATHER={
    'temperature_2m':'Temperature (2 m)', 'relative_humidity_2m':'Relative humidity (2 m)',
    'dew_point_2m':'Dew point', 'apparent_temperature':'Apparent temperature',
    'precipitation':'Precipitation','rain':'Rain','cloud_cover':'Cloud cover',
    'pressure_msl':'Sea-level pressure','surface_pressure':'Surface pressure',
    'wind_speed_10m':'Wind speed (10 m)','wind_speed_100m':'Wind speed (100 m)',
    'wind_gusts_10m':'Wind gusts (10 m)','wind_dir_10_sin':'Wind direction sine (10 m)',
    'wind_dir_10_cos':'Wind direction cosine (10 m)',
    'wind_dir_100_sin':'Wind direction sine (100 m)','wind_dir_100_cos':'Wind direction cosine (100 m)',
    'soil_temperature_0_to_7cm':'Soil temperature (0–7 cm)',
    'soil_temperature_7_to_28cm':'Soil temperature (7–28 cm)',
    'soil_temperature_28_to_100cm':'Soil temperature (28–100 cm)',
    'soil_temperature_100_to_255cm':'Soil temperature (100–255 cm)',
    'soil_moisture_0_to_7cm':'Soil moisture (0–7 cm)',
    'soil_moisture_7_to_28cm':'Soil moisture (7–28 cm)',
    'soil_moisture_28_to_100cm':'Soil moisture (28–100 cm)',
    'soil_moisture_100_to_255cm':'Soil moisture (100–255 cm)',
}
POLLUTANTS={'no2':'NO₂','o3':'O₃','pm10':'PM10','pm25':'PM2.5','so2':'SO₂'}
def season(month):
    return np.select([np.isin(month,[12,1,2]),np.isin(month,[3,4,5]),np.isin(month,[6,7,8])],SEASONS[:3],default='Autumn')
def label_target(r):
    r=r.copy();r['elevated']=r.pm25_class.eq('Elevated').astype(int)
    r['season']=season(r.index.month)
    return r
def episodes(r):
    """Count only contiguous Elevated timestamps. Missing/gap/Lower breaks an episode."""
    e=r.loc[r.pm25_class.eq('Elevated')].sort_index()
    if e.empty:
        return pd.DataFrame(columns=['start','end','hours','season'])
    s=e.index.to_series()
    groups=s.diff().ne(pd.Timedelta(hours=1)).cumsum()
    out=s.groupby(groups).agg(start='min',end='max',hours='size').reset_index(drop=True)
    out['season']=season(out.start.dt.month)
    return out
def rates(r,by):
    o=r.groupby(by,observed=True).elevated.agg(labelled_hours='size',elevated_hours='sum')
    o['elevated_rate']=o.elevated_hours/o.labelled_hours
    return o
def with_wind(h):
    h=h.copy()
    for n in (10,100):
        a=np.deg2rad(h[f'wind_direction_{n}m'])
        h[f'wind_dir_{n}_sin']=np.sin(a);h[f'wind_dir_{n}_cos']=np.cos(a)
    return h
def spearman(h):
    h=with_wind(h)
    return h[list(POLLUTANTS)+list(WEATHER)].corr(method='spearman').loc[list(POLLUTANTS),list(WEATHER)].rename(index=POLLUTANTS,columns=WEATHER)
