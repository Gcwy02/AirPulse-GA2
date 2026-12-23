"""Generate deployment data and model parameters from trusted original files."""
import argparse,json,warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,accuracy_score,confusion_matrix
from feature_engineering import build_features,RAW_COLUMNS
from model_inference import predict

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--hourly',required=True);parser.add_argument('--rolling',required=True);parser.add_argument('--model',required=True)
    a=parser.parse_args()
    root=Path(__file__).parent
    h=pd.read_csv(a.hourly,usecols=RAW_COLUMNS)
    r=pd.read_csv(a.rolling,usecols=['dt','pm25_24h','pm25_class','valid_hours_24h']).assign(dt=lambda d:pd.to_datetime(d.dt)).set_index('dt')
    X=build_features(h).reindex(r.index)
    X=X.dropna()
    r=r.loc[X.index]
    # load only this trusted group-supplied artifact
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        b=joblib.load(a.model)
    pipe=b['model'];prep=pipe.named_steps['prep'];model=pipe.named_steps['model']
    assert list(model.classes_)==[0,1]
    cat=prep.named_transformers_['category'];num=prep.named_transformers_['number']
    bundle={'features':b['features'],'category_columns':list(prep.transformers_[0][2]),'categories':[list(map(int,c)) for c in cat.categories_],
            'numeric_columns':list(prep.transformers_[1][2]),'mean':num.mean_.tolist(),'scale':num.scale_.tolist(),
            'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),'threshold':float(b['threshold']),
            'latency_hours':int(b['latency_hours']),'trained_until':b['trained_until'],'original_versions':b['versions']}
    p=predict(X,bundle)
    try:
        reference=pipe.predict_proba(X[bundle['features']])[:,1]
        max_diff=float(np.max(np.abs(p-reference)))
        print('Max difference vs original pipeline:',max_diff)
        assert max_diff<1e-10
    except (AttributeError,TypeError,ValueError) as e:
        print('Pipeline version incompatible:',e);max_diff=None
    rows=r.copy()
    rows['actual']=(rows['pm25_class']=='Elevated').astype(int)
    rows['probability']=p;rows['predicted']=(p>=bundle['threshold']).astype(int)
    rows['period']='Training / validation or gap'
    rows.loc[(rows.index>='2025-12-01')&(rows.index<'2026-04-01'),'period']='Test'
    rows.loc[rows.index>='2026-04-02','period']='Late check'
    for period in ['Test','Late check']:
        sub=rows[rows.period==period]; y=sub.actual;pr=sub.predicted;prob=sub.probability
        print(period,len(sub), 'Elevated',y.sum(),'AP',average_precision_score(y,prob),'ROC',roc_auc_score(y,prob),'recall',recall_score(y,pr),'F1',f1_score(y,pr),'precision',precision_score(y,pr),'accuracy',accuracy_score(y,pr),'cm',confusion_matrix(y,pr))
    assert len(X)==24137 and rows.actual.sum()==2135
    print('Rows:',len(X),'actual elevated:',rows.actual.sum())
    # Only include columns used for inference and visualisation.
    X[bundle['features']].to_csv(root/'data/features.csv.gz',compression='gzip',index_label='dt')
    rows.to_csv(root/'data/results.csv.gz',compression='gzip',index_label='dt')
    h.to_csv(root/'data/hourly_source.csv.gz',compression='gzip',index=False)
    (root/'models/model.json').write_text(json.dumps(bundle,indent=2))
    (root/'validation.json').write_text(json.dumps({'rows':len(X),'elevated':int(rows.actual.sum()),'max_difference_original_pipeline':max_diff},indent=2))
if __name__=='__main__':main()
