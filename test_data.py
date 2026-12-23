"""Run Python test_data.py to reproduce data and prediction checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from analytics import label_target,episodes,rates,spearman
from feature_engineering import build_features,RAW_COLUMNS
from model_inference import load_model,predict
root=Path(__file__).parent
read=lambda n:pd.read_csv(root/f'data/{n}.csv.gz',parse_dates=['dt']).set_index('dt').sort_index()
h=read('eda_hourly');r=label_target(read('rolling_source'));x=read('features');res=read('results');b=load_model()
e=episodes(r)
assert (len(h),len(r),int(r.elevated.sum()),len(e),int(e.hours.max()),len(x))==(24816,24230,2135,49,262,24137)
assert round(rates(r,'season').loc['Spring','elevated_rate']*100,2)==15.04
assert round(spearman(h).loc['PM2.5','Wind direction sine (10 m)'],3)==.395
assert np.max(np.abs(predict(x,b)-res.probability))<1e-10
sample=pd.read_csv(root/'data/hourly_source.csv.gz')
sample=sample.loc[(sample.dt>='2025-02-08')&(sample.dt<'2025-02-12'),RAW_COLUMNS]
f=build_features(sample)[b['features']].dropna()
assert len(f)==48
assert np.max(np.abs(predict(f,b)-predict(x.loc[f.index],b)))<1e-10
print('All AirPulse data/model checks passed.')
