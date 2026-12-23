# AirPulse — PM2.5 predictive analytics in Bloomsbury, London

WQD7001 Principles of Data Science, Group Assignment 2. Academic decision-support prototype proposed for Camden Council's Air Quality Team; not an official Council system.

## Start here: deploy to Streamlit Community Cloud

1. Extract this ZIP on your computer. Open the extracted AirPulse_Streamlit_GA2 folder.
2. Create a GitHub repository (suggested name: AirPulse-GA2). Public repository only if your group permits public sharing of the data and model; otherwise use a private repository and authorised viewers. Include data-source attributions.
3. In the repository, choose Add file > Upload files. Drag the contents of this folder, not the ZIP itself. The main app.py and requirements.txt must be at the repository root; preserve the data and models folders. Commit the upload.
4. Open https://share.streamlit.io and sign in with GitHub. Select Create app and the existing-app option; choose your repository, branch (typically main), and main file path app.py. If you uploaded the entire enclosing folder, use AirPulse_Streamlit_GA2/app.py instead. Deploy.
5. After deployment, test all five pages, CSV sample upload, date filters, model prediction and downloadable results. Copy the real streamlit.app URL; share with your group and lecturer, with visibility set appropriately. Do not claim the application is deployed before verifying the actual URL.
6. If Streamlit reports an error, send the complete build or app log. Python 3.12 is recommended.

Official instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Optional local run

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## GA1 objectives and pages

- Home: model and study scope, location, summary, and decision context.
- Air Quality Monitoring (RO1): full labelled historical data, not restricted to modelling rows. Date filter, concentration trend, seasonal/monthly Elevated shares, calendar heatmap, consecutive Elevated episode durations and export.
- Environmental Analytics (RO2): Spearman pollutant–weather heatmap, ranking, scatterplot, global SHAP results from notebook Section 8.2. The date filter changes descriptive analysis only, not the fixed test-set SHAP results.
- Risk Prediction (RO3): held-out replay, input preview, Generate prediction, revealed observed outcome, local log-odds contributions, CSV batch prediction using 45 features generated automatically.
- Model Performance (RO3): fixed test and late-check scores, confusion matrix, PR curve, comparison, limitations.
- RO4 integrates the above in a Streamlit application.

## Data distinctions and source attribution

Hourly timeline: 24,816 timestamps. Rolling 24-hour labelled dataset: 24,230 hours, 2,135 Elevated and 22,095 Lower. Complete modelling features: 24,137 rows (2,135 Elevated; 22,002 Lower).
The historical monitoring pages use all labelled rolling observations, and correlations use observed raw hourly values (pairwise complete), not model-only rows. Seasonal rates and 49 episodes, mean duration 43.57 hours, longest duration 262 hours reproduce the GA1 report.
Sources: DEFRA UK-AIR AURN London Bloomsbury station (51.52229 N, -0.12589 W; Open Government Licence v3.0 as identified in GA1); Open-Meteo ERA5-based historical weather as identified in GA1. The source providers and source links are shown in the app. The study timezone is GMT.
- https://get-air-pollution-data.defra.gov.uk/hubpage
- https://open-meteo.com/en/docs/historical-weather-api
- Group GA1 report, sections 1–4, 6.1, 6.3 and 7.
- Group GA2 modelling(1).ipynb, sections 2–9.
No personal data or report with student IDs included in the package. Confirm the original data terms and group authorisation before public deployment.

## Model and validation

Original selected Logistic Regression pipeline and its exported equivalent model.json are included. Inference is based on the fitted one-hot categories, scaler parameters, coefficients and intercept; no model retraining or threshold change. Portable JSON avoids scikit-learn artifact version incompatibility.
GA1 stated next-hour prediction, but the trained model classifies the rolling 24-hour average ending at t, with pollution values only through t-24 and weather through t. Historical replay uses observed weather, so it is not a validated future forecast. Elevated is >15 µg/m³, Lower ≤15 µg/m³; neither class is a medical declaration of safety. Model decision probability cut-off is 0.50. The model is not independently calibrated. It is not a public warning service.
The original pipeline and portable prediction were previously matched within 5.55e-16. Revised data checks reproduce the row counts, seasonal rates, episodes and top Spearman coefficients; portable probabilities matched the previous validated results within 4.45e-16. The CSV sample scores 48 complete rows from 96 consecutive hours and matches historical inference.
Test period: 2,904 hours, 354 Elevated, PR-AUC 0.677, recall 0.475. Late check: 5,020 hours, 119 Elevated, PR-AUC 0.210, recall 0.076. At the selected threshold, 186 and 110 actual Elevated hours respectively are missed.
Python compilation and computation tests passed. Streamlit and Altair were not installed in the execution environment, and the actual browser UI was not rendered or deployed here. Test immediately after deployment.

## Presentation flow (90 seconds)

1. Home: Camden Council use case, Bloomsbury, 2,135 Elevated hours.
2. Monitoring: filter a period, show spring Elevated rate and calendar of episodes.
3. Risk Prediction: select Example • detected Elevated and Generate prediction; show 54.5% score, reveal observed 16.80 µg/m³.
4. Model Performance: show test precision/recall and switch to late check; explain why monitoring staff should not rely on a negative model prediction.
5. Demonstrate sample CSV upload if time permits. State the limitations, model source and the live website URL.
