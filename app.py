"""WQD7001 GA2 — AirPulse: analytics and model deployment for Bloomsbury."""
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
alt.data_transformers.disable_max_rows()
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,
                             recall_score,f1_score,accuracy_score,confusion_matrix,
                             precision_recall_curve)
from feature_engineering import build_features, RAW_COLUMNS
from model_inference import load_model,predict,explain
from analytics import SEASONS,WEATHER,POLLUTANTS,episodes,rates,label_target,spearman

ROOT=Path(__file__).parent

def resource(folder,name):
    nested=ROOT/folder/name
    return nested if nested.is_file() else ROOT/name
TEAL='#087F8C'; NAVY='#14334B'; ORANGE='#C46A24'; GREY='#96ABBA'; LIMIT=15
st.set_page_config(page_title="AirPulse | Bloomsbury PM2.5",layout="wide",initial_sidebar_state="expanded")
st.markdown('''<style>
[data-testid="stAppViewContainer"]{background:#f8fafc;}
[data-testid="stSidebar"]{background:#14334b;color:#fff;}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#e5f3f6;}
[data-testid="stMetric"]{background:white;border:1px solid #dae6eb;border-radius:12px;padding:13px 16px;}
.block-container{padding-top:2rem;padding-bottom:2rem;}
.ap-brand {font-size:1.65rem;font-weight:800;letter-spacing:-.06rem;color:white;}
.ap-sub {font-size:.75rem;color:#bfdae4;line-height:1.4;margin-bottom:1.7rem;}
.ap-hero {background:linear-gradient(110deg,#14334b,#146b79);padding:28px 30px;color:white;border-radius:15px;margin-bottom:20px;}
.ap-hero h1{font-size:2.2rem;color:white;letter-spacing:-.06rem;margin:.3rem 0;}
.ap-hero p{color:#d8ecf0;margin:.4rem 0;font-size:1rem;}
.ap-kicker{font-size:.72rem;letter-spacing:.12em;color:#a9e8ed;font-weight:700;}
.ap-result{background:#fff;border:1px solid #dce8ed;border-radius:14px;padding:22px;}
.ap-result p{color:#566c7b;}
.ap-pill{display:inline-block;padding:6px 13px;border-radius:18px;font-weight:750;font-size:.9rem}
</style>''',unsafe_allow_html=True)
@st.cache_data
def data():
    read=lambda n:pd.read_csv(resource('data',f'{n}.csv.gz'),parse_dates=['dt']).set_index('dt').sort_index()
    return read('eda_hourly'),label_target(read('rolling_source')),read('features'),read('results')
H,Y,X,R=data()
B=load_model(resource('models','model.json')); CUT=B['threshold']

def sources():
    st.caption("Data: DEFRA UK-AIR (AURN), London Bloomsbury station, Open Government Licence v3.0; Open-Meteo historical weather (ERA5-based reanalysis; attribution as documented in GA1). Historical observations 1 Jan 2024–30 Oct 2026, GMT. Source processing: group GA1; model and reported SHAP: group GA2.")
    st.markdown("[DEFRA UK-AIR data](https://get-air-pollution-data.defra.gov.uk/hubpage) · [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api)")

def chart(c):
    st.altair_chart(c.configure_view(strokeWidth=0).configure_axis(labelColor='#526c7b',titleColor=NAVY,gridColor='#e6eef2').configure_legend(labelColor=NAVY,titleColor=NAVY),use_container_width=True)

def dates_filter(key):
    start,end=H.index.min().date(),H.index.max().date()
    d=st.date_input('Study date range',value=(start,end),min_value=start,max_value=end,key=key)
    if not isinstance(d,(tuple,list)) or len(d)!=2:
        st.info('Choose both a start and an end date.');st.stop()
    return pd.Timestamp(d[0]),pd.Timestamp(d[1])+pd.Timedelta(days=1)

def selected(d,lo,hi):return d[(d.index>=lo)&(d.index<hi)]
def pretty(x):return {'pm25_lag_24':'PM2.5 24h ago','pm25_lag_25':'PM2.5 25h ago','pm25_lag_26':'PM2.5 26h ago','pm25_lag_48':'PM2.5 48h ago','wind_dir_sin':'Wind direction (sine)','wind_speed_mean_24h':'24h mean wind speed','pressure_change_24h':'24h pressure change','temperature_mean_24h':'24h mean temperature'}.get(x,x.replace('_',' '))
def hero(title,description,kicker='AIRPULSE  ·  BLOOMSBURY, LONDON'):
    st.markdown(f'<div class="ap-hero"><div class="ap-kicker">{kicker}</div><h1>{title}</h1><p>{description}</p></div>',unsafe_allow_html=True)
def rate_chart(df,cat,title_x,sort=None):
    d=df.reset_index().rename(columns={df.index.name or 'index':cat})
    return alt.Chart(d).mark_bar(color=TEAL,cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
        x=alt.X(f'{cat}:N',sort=sort if sort is not None else '-y',title=title_x),
        y=alt.Y('elevated_rate:Q',axis=alt.Axis(format='%'),title='Elevated rate',scale=alt.Scale(domain=[0,max(.05,min(1,float(d.elevated_rate.max())*1.18))])),
        tooltip=[alt.Tooltip(f'{cat}:N',title=title_x),alt.Tooltip('elevated_rate:Q',format='.1%'),alt.Tooltip('labelled_hours:Q',format=',d'),alt.Tooltip('elevated_hours:Q',format=',d')]).properties(height=240)
def episode_metrics(r):
    e=episodes(r)
    return e
def metrics(d):
    y,pred,p=d.actual,d.predicted,d.probability
    return {'PR-AUC':average_precision_score(y,p),'ROC-AUC':roc_auc_score(y,p),'Elevated recall':recall_score(y,pred,zero_division=0),'Elevated precision':precision_score(y,pred,zero_division=0),'Elevated F1':f1_score(y,pred,zero_division=0),'Accuracy':accuracy_score(y,pred)}
def download_frame(label,d,filename,index=True):
    st.download_button(label,d.to_csv(index=index).encode('utf-8'),filename,'text/csv')

st.sidebar.markdown('<div class="ap-brand">AirPulse</div><div class="ap-sub">PM2.5 predictive analytics<br>Bloomsbury · Camden · London</div>',unsafe_allow_html=True)
page=st.sidebar.radio("Navigation",["Home","Air Quality Monitoring","Environmental Analytics","Risk Prediction","Model Performance"],label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Proposed for Camden Council's Air Quality Team. Independent academic prototype; not affiliated with Camden Council.")
st.sidebar.caption("Lower: ≤15 µg/m³ · Elevated: >15 µg/m³")
st.sidebar.caption("Study data, not live observations")

if page=="Home":
    hero("Air quality intelligence for Bloomsbury","Monitor historical PM2.5, understand associated environmental factors and explore model-based risk predictions.")
    e=episodes(Y); c=st.columns(4)
    c[0].metric('Hourly timeline',f'{len(H):,}')
    c[1].metric('Labelled 24-hour observations',f'{len(Y):,}')
    c[2].metric('Elevated hours',f'{Y.elevated.sum():,}',f'{Y.elevated.mean():.1%} of labelled hours',delta_color='off')
    c[3].metric('Elevated episodes',f'{len(e):,}')
    st.caption(f"Historical timeline: {H.index.min():%d %b %Y} to {H.index.max():%d %b %Y}. Modelling dataset: {len(X):,} complete observations, separate from the {len(Y):,} labelled historical hours.")
    left,right=st.columns([1.45,1])
    with left:
        st.subheader("Elevated conditions by season")
        chart(rate_chart(rates(Y,'season'),'Season','Season',SEASONS))
        st.caption("Percentage of available labelled hours above the project's 15 µg/m³ threshold.")
    with right:
        st.subheader("Monitoring location")
        st.map(pd.DataFrame({'latitude':[51.52229],'longitude':[-0.12589]}),latitude='latitude',longitude='longitude',zoom=12,height=280)
        st.caption("London Bloomsbury, AURN urban background station • 51.52229° N, 0.12589° W (GA1 Table 2). Map shows the study site only.")
    st.subheader("Key insights from the study")
    cols=st.columns(3)
    s=rates(Y,'season'); highest=s.elevated_rate.idxmax()
    cols[0].metric('Highest seasonal rate',f'{s.loc[highest,"elevated_rate"]:.1%}',highest,delta_color='off')
    cols[1].metric('Typical episode (mean)',f'{e.hours.mean():.1f} hours')
    cols[2].metric('Longest observed episode',f'{e.hours.max():.0f} hours')
    st.info("Monitoring teams can use historical patterns and model scores to prioritise further review. Predictions are not official alerts.")
    st.markdown("**Explore the dashboard:** Air Quality Monitoring addresses Objective 1; Environmental Analytics addresses Objective 2; Risk Prediction and Model Performance address Objective 3. This application integrates them for Objective 4.")
elif page=="Air Quality Monitoring":
    hero("Air Quality Monitoring","Investigate the temporal distribution, seasonal variation and consecutive Elevated episodes.")
    with st.container(border=True):
        latest_day=H.index.max().date()
        earliest_day=H.index.min().date()
        st.caption(f"Latest available historical data: {latest_day:%d %B %Y} · GMT")
        reporting_date=st.date_input("Reporting date (as of)",value=latest_day,min_value=earliest_day,max_value=latest_day,key='monitor_reporting_date')
        periods={"24 hours":1,"48 hours":2,"3 days":3,"7 days":7,"14 days":14,"30 days":30,"90 days":90,"180 days":180,"1 year (365 days)":365,"All available data":None}
        period_choice=st.selectbox("Period",list(periods),index=3,key='monitor_reporting_period')
        anchor=pd.Timestamp(reporting_date)
        window_end=anchor+pd.Timedelta(days=1)
        days=periods[period_choice]
        requested_start=window_end-pd.Timedelta(days=days) if days is not None else pd.Timestamp(earliest_day)
        window_start=max(requested_start,pd.Timestamp(earliest_day))
        st.divider()
        st.caption("Displayed historical reporting period")
        st.markdown(f"**{window_start:%d %b %Y} – {anchor:%d %b %Y}**")
        if requested_start<window_start:
            st.caption("The selected window begins before the dataset; only available study dates are included.")
    lo,hi=window_start,window_end
    h=selected(H,lo,hi); y=selected(Y,lo,hi)
    if y.empty:st.warning('No labelled rolling observations in this reporting period. Choose a different date or longer period.');st.stop()
    e=episodes(y)
    c=st.columns(4);c[0].metric('Labelled hours',f'{len(y):,}');c[1].metric('Elevated hours',f'{y.elevated.sum():,}');c[2].metric('Elevated share',f'{y.elevated.mean():.1%}');c[3].metric('Mean rolling PM2.5',f'{y.pm25_24h.mean():.1f} µg/m³')
    st.subheader("PM2.5 concentration over time")
    typ=st.radio("Measurement",['Rolling 24-hour PM2.5','Observed hourly PM2.5'],horizontal=True)
    gran=st.selectbox('Display resolution',['Daily mean','Hourly observations','Monthly mean'],index=1 if (hi-lo)<=pd.Timedelta(days=3) else 0,key='monitor_resolution')
    z=(y.pm25_24h if typ.startswith('Rolling') else h.pm25)
    z=z.resample({'Daily mean':'D','Hourly observations':'h','Monthly mean':'MS'}[gran]).mean()
    line=z.rename('concentration').reset_index();line.columns=['dt','concentration']
    # Explicit runs prevent bridging gaps in the line.
    line['run']=line.concentration.isna().cumsum()
    line=line.dropna()
    c1=alt.Chart(line).mark_line(color=TEAL,strokeWidth=1.7,point=len(line)<=1).encode(x=alt.X('dt:T',title=None),y=alt.Y('concentration:Q',title='PM2.5 (µg/m³)'),detail='run:N',tooltip=[alt.Tooltip('dt:T',title='GMT'),alt.Tooltip('concentration:Q',format='.2f',title='PM2.5')])
    if typ.startswith('Rolling'):
        rule=alt.Chart(pd.DataFrame({'limit':[LIMIT]})).mark_rule(color=ORANGE,strokeDash=[5,4]).encode(y='limit:Q')
        c1=c1+rule
    chart(c1.properties(height=275))
    st.caption("The reference line is relevant to the rolling 24-hour metric. Daily/monthly summaries average overlapping target values, not independent regulatory daily measurements. Missing periods are not connected.")
    st.divider()
    with st.expander("Historical PM2.5 risk predictions",expanded=True):
        st.caption("Model estimates for held-out dates within the same reporting period. Separate from measured concentrations; no training-period scores are shown.")
        held_series=R[R.period.isin(['Test','Late check'])].sort_index()
        period_rows=held_series.loc[(held_series.index>=window_start)&(held_series.index<window_end)]
        expected_count=int((window_end-window_start)/pd.Timedelta(hours=1))
        if period_rows.empty:
            st.warning("No held-out predictions in the selected period. Historical observations are still available above. Held-out predictions start on 1 December 2025.")
        else:
            period_probs=predict(X.loc[period_rows.index],B)
            ts=pd.DataFrame({'dt':period_rows.index,'probability':period_probs,'predicted_class':np.where(period_probs>=CUT,'Elevated','Lower'),'evaluation_period':period_rows.period.to_numpy()})
            # Separate line segments at missing hours so gaps are never joined.
            ts['segment']=ts.dt.diff().ne(pd.Timedelta(hours=1)).cumsum()
            totals=st.columns(3)
            totals[0].metric("Available predicted hours",f"{len(ts):,} / {expected_count:,}")
            totals[1].metric("Predicted Elevated hours",f"{int((period_probs>=CUT).sum()):,}")
            totals[2].metric("Peak estimated risk",f"{float(period_probs.max()):.1%}")
            if len(ts)<expected_count:
                st.warning(f"{expected_count-len(ts):,} selected hours have no eligible held-out prediction (training/validation dates, evaluation gaps or missing features). They are not filled or forecast.")
            st.caption(f"Available prediction timestamps: {period_rows.index.min():%d %b %Y, %H:%M} to {period_rows.index.max():%d %b %Y, %H:%M} GMT.")
            base=alt.Chart(ts).encode(
                x=alt.X('dt:T',title='Date and hour (GMT)',scale=alt.Scale(domain=[period_rows.index.min().isoformat(),(period_rows.index.max()+pd.Timedelta(hours=1)).isoformat()],type='utc'),axis=alt.Axis(format='%d %b %H:%M')),
                y=alt.Y('probability:Q',title='Estimated probability of Elevated PM2.5',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),
                tooltip=[alt.Tooltip('dt:T',title='GMT',format='%d %b %Y %H:%M'),alt.Tooltip('probability:Q',title='Estimated probability',format='.1%'),alt.Tooltip('predicted_class:N',title='Predicted class'),alt.Tooltip('evaluation_period:N',title='Evaluation period')])
            trace=base.mark_line(color=TEAL,strokeWidth=2).encode(detail='segment:N')
            points=base.mark_circle(size=26,opacity=.8).encode(color=alt.Color('predicted_class:N',scale=alt.Scale(domain=['Lower','Elevated'],range=[TEAL,ORANGE]),legend=alt.Legend(title='Predicted class')))
            threshold=alt.Chart(pd.DataFrame({'cutoff':[CUT]})).mark_rule(color=ORANGE,strokeDash=[5,4]).encode(y='cutoff:Q')
            chart((trace+points+threshold).properties(height=310))
            st.caption("Historical replay, not a live forecast. Dashed line: the model's 50% classification cut-off. The prediction is risk of the rolling 24-hour PM2.5 average exceeding 15 µg/m³, not a predicted concentration. Historical weather is used; probabilities are not independently calibrated.")
            if st.checkbox("View hourly prediction results",key="monitor_prediction_table"):
                result_ts=ts.drop(columns='segment')
                st.dataframe(result_ts,hide_index=True,use_container_width=True,column_config={'probability':st.column_config.NumberColumn('Estimated probability',format='percent')})
            download_frame('Download time-series predictions',ts.drop(columns='segment'),'airpulse_prediction_timeseries.csv',False)
    st.divider()
    c1,c2=st.columns(2)
    with c1:
        st.subheader("Seasonal Elevated rates")
        chart(rate_chart(rates(y,'season'),'Season','Season',SEASONS))
    with c2:
        st.subheader("Monthly Elevated rates")
        m=rates(y,y.index.to_period('M').astype(str));m.index.name='Month'
        chart(rate_chart(m,'Month','Year-month',list(m.index)))
    st.subheader("Calendar of Elevated conditions")
    years=sorted(set(y.index.year));year=st.selectbox('Calendar year',years,key='calendar')
    daily=rates(y[y.index.year==year],y[y.index.year==year].index.normalize());daily.index.name='date'
    grid=pd.DataFrame({'date':pd.date_range(f'{year}-01-01',f'{year}-12-31',freq='D')})
    grid=grid.merge(daily.reset_index(),on='date',how='left')
    grid['weekday']=grid.date.dt.day_name().str[:3]
    # calendar week columns, Monday-based, starts with week 0
    grid['week']=((grid.date.dt.dayofyear-1+pd.Timestamp(f'{year}-01-01').weekday())//7)
    grid['display']=grid.elevated_rate.apply(lambda x:f'{x:.1%}' if pd.notna(x) else 'No labelled data')
    base=alt.Chart(grid).encode(x=alt.X('week:O',axis=None),y=alt.Y('weekday:O',sort=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],title=None),tooltip=[alt.Tooltip('date:T',format='%d %b %Y'),alt.Tooltip('display:N',title='Elevated rate'),alt.Tooltip('labelled_hours:Q',title='Labelled hours')])
    c0=base.mark_rect(color='#e0e7eb',stroke='white',strokeWidth=.5)
    c=base.transform_filter('isValid(datum.elevated_rate)').mark_rect(stroke='white',strokeWidth=.5).encode(color=alt.Color('elevated_rate:Q',title='Elevated rate',scale=alt.Scale(domain=[0,1],range=['#dceff0','#e3a35b','#a5481c']),legend=alt.Legend(format='%')))
    chart((c0+c).properties(height=130))
    st.caption('Grey = no labelled data in the selected range. 100% means all available labelled hours that day were Elevated, not necessarily all 24.')
    st.subheader("Consecutive Elevated episodes")
    c=st.columns(3);c[0].metric('Episodes in selected range',f'{len(e):,}');c[1].metric('Mean duration',f'{e.hours.mean():.1f} h' if len(e) else '—');c[2].metric('Longest duration',f'{e.hours.max():.0f} h' if len(e) else '—')
    st.caption("An episode is a run of consecutive Elevated hourly labels; missing hours and Lower labels break runs. Date filtering can truncate episodes at the range boundaries.")
    if len(e):
        a,b=st.columns(2)
        with a:
            ep=e.groupby('season',observed=True).agg(episodes=('hours','size'),mean_duration=('hours','mean')).reindex(SEASONS).reset_index()
            chart(alt.Chart(ep).mark_bar(color=TEAL).encode(x=alt.X('season:N',sort=SEASONS,title=None),y=alt.Y('episodes:Q',title='Episode count'),tooltip=['season','episodes',alt.Tooltip('mean_duration:Q',format='.1f')]).properties(height=220))
        with b:
            chart(alt.Chart(e).mark_bar(color=ORANGE).encode(x=alt.X('hours:Q',bin=alt.Bin(maxbins=12),title='Duration (hours)'),y=alt.Y('count():Q',title='Episodes'),tooltip=['count()']).properties(height=220))
        with st.expander('View episode records'):
            st.dataframe(e.sort_values('hours',ascending=False),hide_index=True,use_container_width=True)
    download_frame('Download selected rolling observations',y,'airpulse_history.csv')

elif page=="Environmental Analytics":
    hero("Environmental Analytics","Examine observed pollutant–weather relationships and model feature importance.")
    lo,hi=dates_filter('analytics_range');h=selected(H,lo,hi)
    if h.pm25.notna().sum()<3:st.warning('Not enough observed PM2.5 measurements in this date range.');st.stop()
    corr=spearman(h)
    st.subheader("Spearman rank correlation with observed PM2.5")
    s=corr.loc['PM2.5'].dropna().sort_values(key=lambda x:x.abs(),ascending=False).head(12).rename('rho').reset_index().rename(columns={'index':'factor'})
    s['direction']=np.where(s.rho>=0,'Positive','Negative')
    chart(alt.Chart(s).mark_bar().encode(y=alt.Y('factor:N',sort=s.factor.tolist(),title=None),x=alt.X('rho:Q',title='Spearman ρ',scale=alt.Scale(domain=[-1,1])),color=alt.Color('direction:N',scale=alt.Scale(domain=['Positive','Negative'],range=[ORANGE,TEAL]),legend=alt.Legend(title='Association')),tooltip=['factor',alt.Tooltip('rho:Q',format='.3f')]).properties(height=345))
    st.caption("Pairwise complete raw observed hourly values; no imputation. Wind direction is encoded using sine/cosine. Weather code and snow variables are excluded from this correlation analysis. Correlation does not imply causation.")
    st.subheader("Pollutant–weather correlation heatmap")
    m=corr.rename_axis(index='pollutant',columns='factor').stack().rename('rho').reset_index()
    chart(alt.Chart(m).mark_rect().encode(x=alt.X('factor:N',sort=list(corr.columns),title=None,axis=alt.Axis(labelAngle=-55,labelLimit=160)),y=alt.Y('pollutant:N',sort=list(corr.index),title=None),color=alt.Color('rho:Q',scale=alt.Scale(domain=[-1,0,1],range=['#176886','#f4f6f4','#b65d20']),title='Spearman ρ'),tooltip=['pollutant','factor',alt.Tooltip('rho:Q',format='.3f')]).properties(height=175))
    st.subheader("Explore a weather relationship")
    factor=st.selectbox('Weather factor',['Wind speed (10 m)','Temperature (2 m)','Relative humidity (2 m)','Sea-level pressure','Precipitation'])
    col=next(k for k,v in WEATHER.items() if v==factor)
    d=h[['pm25',col]].dropna().rename(columns={col:'weather'})
    if len(d)>1200:d=d.sample(1200,random_state=8080)
    chart(alt.Chart(d.reset_index()).mark_circle(color=TEAL,opacity=.35,size=35).encode(x=alt.X('weather:Q',title=factor),y=alt.Y('pm25:Q',title='Observed hourly PM2.5 (µg/m³)'),tooltip=[alt.Tooltip('dt:T'),alt.Tooltip('weather:Q',format='.2f'),alt.Tooltip('pm25:Q',title='PM2.5 (µg/m³)',format='.2f')]).properties(height=260))
    st.caption('Up to 1,200 complete cases, sampled reproducibly; used for visualisation only.')
    st.divider()
    st.subheader("Model explainability: Logistic Regression")
    st.caption("Global SHAP results reported in the modelling notebook, section 8.2, on the fixed test period (not affected by the date filter above).")
    f=pd.DataFrame({'feature':['PM2.5 24h ago','Wind direction (sine)','24h mean wind speed','24h pressure change','24h mean temperature'],'importance':[.66,.38,.34,.29,.25]})
    chart(alt.Chart(f).mark_bar(color=TEAL).encode(y=alt.Y('feature:N',sort='-x',title=None),x=alt.X('importance:Q',title='Mean absolute SHAP (log-odds)'),tooltip=['feature',alt.Tooltip('importance:Q',format='.2f')]).properties(height=230))
    st.info('Historical PM2.5 and weather are the main contributors. Higher previous-day PM2.5 and lower wind speed were associated with higher model scores. SHAP explains model behaviour and does not establish causes or emission sources.')
elif page=="Risk Prediction":
    hero("PM2.5 Risk Prediction","Estimate the probability that the rolling 24-hour average ending at a selected timestamp is Elevated.")
    replay,batch=st.tabs(["Historical replay","Upload hourly CSV"])
    with replay:
        st.caption("Replay uses held-out historical data and observed weather. This is not a live forecast or a validated operational warning service.")
        st.subheader("Inspect an individual prediction")
        demo=st.selectbox("Prediction scenario",["Choose any held-out hour","Example • detected Elevated","Example • missed Elevated","Example • correct Lower"])
        if demo=="Choose any held-out hour":
            cols=st.columns(3)
            with cols[0]:period=st.selectbox('Held-out period',['Test','Late check'])
            held=R[R.period==period]
            with cols[1]:date=st.selectbox('Target date',sorted(set(held.index.date)),format_func=str)
            with cols[2]:target=st.selectbox('Target hour (GMT)',list(held[held.index.date==date].index),format_func=lambda t:t.strftime('%H:%M'))
        else:
            held=R[R.period=='Test']; mask={'Example • detected Elevated':(held.actual==1)&(held.predicted==1),'Example • missed Elevated':(held.actual==1)&(held.predicted==0),'Example • correct Lower':(held.actual==0)&(held.predicted==0)}[demo]
            target=held[mask].index[0];st.write(f"Selected test timestamp: **{target:%d %B %Y, %H:%M} GMT**. Example selected to illustrate this outcome.")
        row=X.loc[[target]]
        st.caption(f"Available pollution through {target-pd.Timedelta(hours=24):%d %b %Y, %H:%M}; historical weather through {target:%d %b %Y, %H:%M}. GMT.")
        c=st.columns(4)
        for col,label,key,unit in zip(c,['PM2.5 24h ago','Prior 24h mean PM2.5','24h mean temperature','24h mean wind speed'],['pm25_lag_24','pm25_mean_24h','temperature_mean_24h','wind_speed_mean_24h'],['µg/m³','µg/m³','°C','km/h']):
            col.metric(label,f'{row[key].iloc[0]:.1f} {unit}')
        if st.button('Generate prediction',type='primary'):st.session_state['scored_target']=str(target)
        if st.session_state.get('scored_target')==str(target):
            p=float(predict(row,B)[0]); elevated=p>=CUT;cls='Elevated' if elevated else 'Lower'
            c1,c2=st.columns([1,1]);c1.metric('Estimated Elevated probability',f'{p:.1%}');c2.metric('Predicted class',cls)
            st.progress(p);st.caption('The probability cut-off is 50%. Model estimates are not independently calibrated.')
            if elevated:st.warning('Prioritise further monitoring and review official air-quality information.')
            else:st.info('Continue routine monitoring. A Lower prediction does not guarantee safe air quality.')
            with st.expander('Reveal observed outcome'):
                a=R.loc[target];st.metric('Observed rolling 24-hour PM2.5',f'{a.pm25_24h:.2f} µg/m³')
                st.write('Observed class: **'+('Elevated' if a.actual else 'Lower')+'** • '+('Correct prediction' if bool(a.actual)==elevated else 'Incorrect prediction'))
            st.subheader('Factors in this individual prediction')
            e=explain(row,B).head(8).rename('log_odds').reset_index().rename(columns={'index':'feature'})
            e['feature']=e.feature.map(pretty);e['direction']=np.where(e.log_odds>=0,'Raises score','Lowers score')
            chart(alt.Chart(e).mark_bar().encode(y=alt.Y('feature:N',sort=e.feature.tolist(),title=None),x=alt.X('log_odds:Q',title='Contribution to log-odds'),color=alt.Color('direction:N',scale=alt.Scale(domain=['Raises score','Lowers score'],range=[ORANGE,TEAL])),tooltip=['feature',alt.Tooltip('log_odds:Q',format='.3f')]).properties(height=270))
            st.caption('Exact fitted coefficient × transformed feature contributions. Not SHAP. Positive terms raise the log-odds relative to standardized zero.')
            with st.expander('All 45 input features'):
                st.dataframe(row.T.rename(columns={target:'Value'}),use_container_width=True)
            download_frame('Download prediction',pd.DataFrame({'dt':[target],'estimated_elevated_probability':[p],'predicted_class':[cls]}),'airpulse_prediction.csv',False)
    with batch:
        st.subheader('Predict from uploaded hourly data')
        st.write('Upload hourly measurements and weather for the same monitoring site, using the original units and GMT time convention. The system prepares all 45 required features and runs the saved model. The sample is real historical data.')
        sample=pd.read_csv(resource('data','hourly_source.csv.gz'))
        example=sample.loc[(sample.dt>='2025-02-08')&(sample.dt<'2025-02-12'),RAW_COLUMNS]
        download_frame('Download sample input CSV',example,'sample_hourly_input.csv',False)
        st.caption('Use at least 49 consecutive hourly timestamps, preferably 72 or more. Weather through the target hour is required, including the 24-hour rolling weather window. If the target is in the future, those weather inputs would need forecasts. Never use unknown future pollutant observations.')
        upload=st.file_uploader('Upload your hourly CSV',type='csv')
        if upload is not None:
            try:
                d=pd.read_csv(upload)
                if len(d)<49:raise ValueError('Need at least 49 consecutive hourly timestamps.')
                if len(d)>50000:raise ValueError('Please upload at most 50,000 rows at a time.')
                for col in ['pm25','pm10']:
                    if col in d and (pd.to_numeric(d[col],errors='raise')<0).any():raise ValueError(f'{col} must not contain negative measurements.')
                F=build_features(d)[B['features']].dropna()
                F=F.loc[np.isfinite(F.astype(float)).all(axis=1)]
                if F.empty:raise ValueError('No complete feature rows. Check missing measurements and weather inputs.')
                P=predict(F,B)
                result=pd.DataFrame({'dt':F.index,'estimated_elevated_probability':P,'predicted_class':np.where(P>=CUT,'Elevated','Lower')})
                st.success(f'Scored {len(result):,} of {len(d):,} uploaded hours; {len(d)-len(result):,} omitted for incomplete features or lag history.')
                st.dataframe(result,hide_index=True,use_container_width=True)
                download_frame('Download batch predictions',result,'airpulse_batch_predictions.csv',False)
            except Exception as e:st.error('Unable to score CSV: '+str(e))
else:
    hero("Model Performance","Evaluate how reliably Logistic Regression distinguishes Lower and Elevated PM2.5 in held-out data.")
    period=st.radio('Evaluation period',['Test','Late check'],horizontal=True)
    d=R[R.period==period]; m=metrics(d); y=d.actual; pred=d.predicted
    c=st.columns(3)
    c[0].metric('PR-AUC',f'{m["PR-AUC"]:.3f}');c[1].metric('ROC-AUC',f'{m["ROC-AUC"]:.3f}');c[2].metric('Elevated recall',f'{m["Elevated recall"]:.1%}')
    c=st.columns(3);c[0].metric('Elevated precision',f'{m["Elevated precision"]:.1%}');c[1].metric('Elevated F1',f'{m["Elevated F1"]:.3f}');c[2].metric('Accuracy',f'{m["Accuracy"]:.1%}')
    st.caption(f'{len(d):,} held-out hours; {y.sum():,} actual Elevated ({y.mean():.1%}). No-skill PR-AUC baseline: {y.mean():.3f}. 50% probability cut-off.')
    a,b=st.columns(2)
    with a:
        st.subheader('Confusion matrix')
        cm=confusion_matrix(y,pred,labels=[0,1])
        cm_df=pd.DataFrame([(actual,predicted,int(cm[i,j]),i==j) for i,actual in enumerate(['Lower','Elevated']) for j,predicted in enumerate(['Lower','Elevated'])],columns=['actual','predicted','count','correct'])
        c=alt.Chart(cm_df).encode(x=alt.X('predicted:N',sort=['Lower','Elevated'],title='Predicted'),y=alt.Y('actual:N',sort=['Lower','Elevated'],title='Observed'),tooltip=['actual','predicted','count'])
        chart((c.mark_rect().encode(color=alt.Color('correct:N',scale=alt.Scale(domain=[True,False],range=['#d1eae8','#f7dcbf']),legend=None))+c.mark_text(fontSize=22,fontWeight='bold',color=NAVY).encode(text=alt.Text('count:Q',format=',d'))).properties(height=235))
        st.warning(f'{cm[1,0]:,} of {cm[1].sum():,} actual Elevated hours were missed.')
    with b:
        st.subheader('Precision–recall curve')
        precision,recall,_=precision_recall_curve(y,d.probability)
        q=pd.DataFrame({'recall':recall,'precision':precision})
        curve=alt.Chart(q).mark_line(color=TEAL,interpolate='step-after').encode(x=alt.X('recall:Q',scale=alt.Scale(domain=[0,1]),title='Recall'),y=alt.Y('precision:Q',scale=alt.Scale(domain=[0,1]),title='Precision'),tooltip=[alt.Tooltip('recall:Q',format='.2f'),alt.Tooltip('precision:Q',format='.2f')])
        line=alt.Chart(pd.DataFrame({'baseline':[float(y.mean())]})).mark_rule(color=GREY,strokeDash=[4,4]).encode(y='baseline:Q')
        dot=alt.Chart(pd.DataFrame({'recall':[m['Elevated recall']],'precision':[m['Elevated precision']]})).mark_circle(size=80,color=ORANGE).encode(x='recall:Q',y='precision:Q')
        chart((curve+line+dot).properties(height=235))
        st.caption('Dashed line: Elevated prevalence. Orange dot: fixed 0.50 cut-off.')
    st.subheader("Performance across evaluation periods")
    comparison=pd.DataFrame([{'period':period,'metric':k,'value':v} for period in ['Test','Late check'] for k,v in metrics(R[R.period==period]).items() if k in ['PR-AUC','Elevated recall','Elevated F1']])
    chart(alt.Chart(comparison).mark_bar().encode(x=alt.X('metric:N',title=None),xOffset='period:N',y=alt.Y('value:Q',scale=alt.Scale(domain=[0,1]),title='Score'),color=alt.Color('period:N',scale=alt.Scale(domain=['Test','Late check'],range=[TEAL,ORANGE]),title=None),tooltip=['period','metric',alt.Tooltip('value:Q',format='.3f')]).properties(height=240))
    st.warning("The model missed 186 of 354 Elevated test hours and 110 of 119 late-check Elevated hours. Use it only for exploratory decision support, not as a standalone warning system.")
    st.caption("Test: Dec 2025–Mar 2026; late check: 2 Apr–30 Oct 2026. Model fitted through 29 Nov 2025. No change to the team's selected model, threshold or temporal evaluation split.")
st.divider()
sources()
