"""Portable inference: original fitted encoder, scaler, coefficients and intercept.
No refitting. Avoids joblib cross-version deserialization during deployment.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def load_model(path=Path(__file__).parent/'models/model.json'):
    return json.loads(Path(path).read_text())

def transform(X,bundle):
    X=X[bundle['features']]
    if X.isna().any().any(): raise ValueError('Incomplete model features')
    out=[]
    for col,cats in zip(bundle['category_columns'],bundle['categories']):
        out.extend([(X[col].astype(int).to_numpy()==c).astype(float) for c in cats])
    z=(X[bundle['numeric_columns']].to_numpy(float)-np.asarray(bundle['mean']))/np.asarray(bundle['scale'])
    return np.column_stack([*out,z])

def predict(X,bundle):
    z=transform(X,bundle)
    eta=z@np.asarray(bundle['coef'])+bundle['intercept']
    # Stable sigmoid
    return np.exp(-np.logaddexp(0,-eta))

def explain(row,bundle):
    """Exact standardized numeric log-odds terms, relative to scaled zero.
    For category terms, group their one-hot contributions by original feature.
    Not SHAP; sums to logit together with intercept.
    """
    contributions=transform(row,bundle)[0]*np.asarray(bundle['coef'])
    names=bundle['category_columns']+bundle['numeric_columns']
    offset=0; values=[]
    for cats in bundle['categories']:
        values.append(contributions[offset:offset+len(cats)].sum());offset+=len(cats)
    values.extend(contributions[offset:])
    return pd.Series(values,index=names).sort_values(key=lambda x:x.abs(),ascending=False)
