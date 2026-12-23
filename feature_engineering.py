"""Reproduce Section 2 of modelling(1).ipynb. No fitting or target leakage."""
import numpy as np
import pandas as pd

K=24
WHO_LIMIT=15
CORE_WEATHER=['temperature_2m','relative_humidity_2m','dew_point_2m','wind_speed_10m','wind_gusts_10m','cloud_cover','pressure_msl','precipitation']
SOIL=['soil_temperature_0_to_7cm','soil_moisture_0_to_7cm','soil_moisture_7_to_28cm','soil_moisture_28_to_100cm','soil_moisture_100_to_255cm']
RAW_COLUMNS=['dt','pm25','pm10',*CORE_WEATHER,'wind_direction_10m','weather_code','snowfall','snow_depth',*SOIL]

def build_features(hourly):
    """Input: one timestamp per hour with measurements/weather. Output: 45 features."""
    missing=set(RAW_COLUMNS)-set(hourly.columns)
    if missing:
        raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    g=hourly[RAW_COLUMNS].copy()
    g['dt']=pd.to_datetime(g['dt'],errors='raise')
    if g['dt'].duplicated().any(): raise ValueError('Duplicate timestamps')
    g=g.set_index('dt').sort_index()
    expected=pd.date_range(g.index.min(),g.index.max(),freq='h')
    if not g.index.equals(expected): raise ValueError('Hourly timestamps must be continuous')
    g=g.apply(pd.to_numeric,errors='raise')
    # Causal forward fill; never use a later pollutant reading.
    pm=g['pm25'].ffill(limit=3)
    pm10=g['pm10'].ffill(limit=3)
    lag=lambda x,h: x.shift(h,freq='h').reindex(x.index)
    p=pd.DataFrame(index=g.index)
    for h in [24,25,26,48]:
        p[f'pm25_lag_{h}']=lag(pm,h)
    shifted=lag(pm,K)
    for window,min_needed in [(6,4),(24,18)]:
        rolled=shifted.rolling(window,min_periods=min_needed)
        for stat in ['mean','max','min','std']:
            p[f'pm25_{stat}_{window}h']=getattr(rolled,stat)()
    p['pm25_was_elevated_24h_ago']=(p['pm25_mean_24h']>WHO_LIMIT).astype(float).where(p['pm25_mean_24h'].notna())
    p['pm10_mean_24h']=lag(pm10,K).rolling(24,min_periods=18).mean()
    w=g[CORE_WEATHER].copy()
    a=np.deg2rad(g['wind_direction_10m'])
    w['wind_dir_sin']=np.sin(a)
    w['wind_dir_cos']=np.cos(a)
    code=g['weather_code']
    w['wx_overcast']=(code==3).astype(int).where(code.notna())
    w['wx_drizzle']=code.isin([51,53,55]).astype(int).where(code.notna())
    w['wx_rain']=code.isin([61,63,65]).astype(int).where(code.notna())
    w['snow_present']=((g['snowfall']>0)|(g['snow_depth']>0)).astype(int).where(g[['snowfall','snow_depth']].notna().all(axis=1))
    w['wind_speed_mean_24h']=g['wind_speed_10m'].rolling(24,min_periods=24).mean()
    w['precipitation_sum_24h']=g['precipitation'].rolling(24,min_periods=24).sum()
    w['temperature_mean_24h']=g['temperature_2m'].rolling(24,min_periods=24).mean()
    w['pressure_change_24h']=g['pressure_msl']-lag(g['pressure_msl'],24)
    t=pd.DataFrame(index=g.index)
    t['month_sin']=np.sin(2*np.pi*g.index.month/12)
    t['month_cos']=np.cos(2*np.pi*g.index.month/12)
    t['hour_sin']=np.sin(2*np.pi*g.index.hour/24)
    t['hour_cos']=np.cos(2*np.pi*g.index.hour/24)
    t['month']=pd.Categorical(g.index.month,categories=range(1,13))
    t['hour']=pd.Categorical(g.index.hour,categories=range(24))
    t['day_of_week']=pd.Categorical(g.index.dayofweek,categories=range(7))
    t['is_weekend']=(g.index.dayofweek>=5).astype(int)
    return pd.concat([p,w,t,g[SOIL]],axis=1)
