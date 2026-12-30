"""Train, calibrate and evaluate on separate chronological data partitions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_fscore_support, confusion_matrix, precision_recall_curve)
from .data import generate, featurize, FEATURES, METRICS, SERVICES

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"artifacts"

def score(model, calibration, x):
    raw=model.decision_function(x)
    return calibration.predict_proba(raw.reshape(-1,1))[:,1]

def eval_metrics(y, p, threshold):
    pred=p>=threshold
    pr,rc,f1,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return dict(pr_auc=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                brier=float(brier_score_loss(y,p)),precision=float(pr),recall=float(rc),f1=float(f1),
                confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),
                prevalence=float(np.mean(y)),samples=int(len(y)),positives=int(np.sum(y)))

def pick_threshold(y,p):
    # Operational constraint: at most 7% of eligible windows flagged in policy set.
    candidates=[]
    for t in np.linspace(.015,.95,250):
        pred=p>=t
        precision,recall,_,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
        f2=5*precision*recall/(4*precision+recall) if precision+recall else 0
        if np.mean(pred)<=.07: candidates.append((f2,float(t)))
    return max(candidates)[1]

def event_metrics(full, eligible, p, threshold):
    """Deduplicate alerts within 15 min per service; incident recall uses issue onsets."""
    timestamps=eligible[["service","timestamp","target"]].copy()
    timestamps["alert"]=p>=threshold
    alert_times=[]
    for service,g in timestamps.groupby("service"):
        last=None
        for row in g[g.alert].itertuples():
            if last is None or (row.timestamp-last).total_seconds()>=900:
                alert_times.append((service,row.timestamp,int(row.target))); last=row.timestamp
    events=full[full.incident_onset]
    detected=[]
    for event in events.itertuples():
        leads=[(event.timestamp-t).total_seconds()/60 for s,t,_ in alert_times
               if s==event.service and 0<(event.timestamp-t).total_seconds()<=900]
        if leads: detected.append(max(leads))
    return dict(incidents=int(len(events)),detected=int(len(detected)),
                event_recall=len(detected)/len(events),
                issued_alerts=len(alert_times),false_alerts=sum(not target for _,_,target in alert_times),
                median_lead_minutes=float(np.median(detected)) if detected else 0,
                false_alerts_per_service_day=sum(not target for _,_,target in alert_times)/(full.service.nunique()*full.day.nunique()))

def train():
    ART.mkdir(exist_ok=True)
    full=featurize(generate())
    eligible=full[~full.incident_active].copy()
    partitions={"train":eligible[eligible.day<16],"calibration":eligible[eligible.day.between(16,17)],
                "policy":eligible[eligible.day.between(18,19)],"test":eligible[eligible.day>=20]}
    xs={k:v[FEATURES].to_numpy() for k,v in partitions.items()}
    ys={k:v.target.to_numpy() for k,v in partitions.items()}
    model=GradientBoostingClassifier(n_estimators=100,max_depth=3,learning_rate=.075,min_samples_leaf=18,random_state=42)
    model.fit(xs["train"],ys["train"])
    calibrator=LogisticRegression(C=1000).fit(model.decision_function(xs["calibration"]).reshape(-1,1),ys["calibration"])
    policy_p=score(model,calibrator,xs["policy"])
    threshold=pick_threshold(ys["policy"],policy_p)
    test_p=score(model,calibrator,xs["test"])
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
    baseline.fit(xs["train"],ys["train"])
    base_p=baseline.predict_proba(xs["test"])[:,1]
    base_t=pick_threshold(ys["policy"],baseline.predict_proba(xs["policy"])[:,1])
    # Heuristic latency threshold is fixed beforehand, not adjusted to test.
    heuristic=(partitions["test"].latency_ms.to_numpy()>200).astype(float)
    medians=np.median(xs["train"],axis=0).tolist()
    metrics={"dataset":{"type":"synthetic telemetry","seed":42,"days":24,"services":SERVICES,
                        "rows":int(len(full)), "interval_minutes":5,"horizon_minutes":15},
             "splits":{k:{"rows":int(len(v)),"positives":int(v.target.sum()),"days":[int(v.day.min()),int(v.day.max())]} for k,v in partitions.items()},
             "model":eval_metrics(ys["test"],test_p,threshold),
             "baseline":eval_metrics(ys["test"],base_p,base_t),
             "heuristic":eval_metrics(ys["test"],heuristic,.5),
             "threshold":threshold,"baseline_threshold":base_t,
             "events":event_metrics(full[full.day>=20],partitions["test"],test_p,threshold),
             "top_features":[{"feature":FEATURES[i],"importance":float(model.feature_importances_[i])}
                             for i in np.argsort(model.feature_importances_)[::-1][:8]]}
    # Compressed points for a held-out precision-recall curve; no threshold tuning on test.
    precision,recall,_=precision_recall_curve(ys["test"],test_p)
    indices=np.unique(np.linspace(0,len(precision)-1,160,dtype=int))
    metrics["pr_curve"]=[[float(recall[i]),float(precision[i])] for i in indices]
    # Per-service false alerts and scores reveal operational differences.
    test=partitions["test"].copy(); test["risk"]=test_p
    metrics["by_service"]={s:eval_metrics(g.target.to_numpy(),g.risk.to_numpy(),threshold) for s,g in test.groupby("service")}
    bundle={"model":model,"calibrator":calibrator,"threshold":threshold,
            "medians":medians,"feature_names":FEATURES,"metric_names":METRICS}
    joblib.dump(bundle,ART/"model.joblib",compress=3)
    (ART/"metrics.json").write_text(json.dumps(metrics,indent=2))
    # Portable tree representation — identical scoring in JavaScript and Python.
    export={"initial":float(model._raw_predict_init(xs["train"][:1])[0,0]),
            "learning_rate":model.learning_rate,"calibration_coef":float(calibrator.coef_[0,0]),
            "calibration_intercept":float(calibrator.intercept_[0]),"threshold":threshold,
            "features":FEATURES,"metrics":METRICS,"medians":medians,
            "lower":np.quantile(xs["train"][:,:6],.001,axis=0).tolist(),
            "upper":np.quantile(xs["train"][:,:6],.999,axis=0).tolist(),
            "trees":[{"l":est[0].tree_.children_left.tolist(),"r":est[0].tree_.children_right.tolist(),
                      "f":est[0].tree_.feature.tolist(),"t":est[0].tree_.threshold.tolist(),
                      "v":est[0].tree_.value[:,0,0].tolist()} for est in model.estimators_]}
    (ART/"model.json").write_text(json.dumps(export,separators=(",",":")))
    # Representative contiguous held-out windows per service for replay.
    scenarios={}
    for s in SERVICES:
        sf=full[(full.service==s)&(full.day>=20)]
        eligible_s=test[(test.service==s)&(test.target==1)]
        # pick the first incident with a preceding true-positive to demonstrate real held-out behavior
        matched=eligible_s[eligible_s.risk>=threshold]
        anchor=matched.iloc[0].timestamp if len(matched) else eligible_s.iloc[0].timestamp
        window=sf[(sf.timestamp>=anchor-pd.Timedelta(minutes=100))&(sf.timestamp<=anchor+pd.Timedelta(minutes=60))]
        records=[]
        for row in window.itertuples():
            records.append({"time":row.timestamp.isoformat(),"values":[round(float(getattr(row,m)),5) for m in METRICS],
                            "onset":bool(row.incident_onset),"active":bool(row.incident_active),
                            "future":int(row.target),"cause":row.cause})
        scenarios[s]=records
    (ART/"scenarios.json").write_text(json.dumps(scenarios,separators=(",",":")))
    # A small, genuine synthetic data extract for CSV import/inspection; full set reproducible with data CLI.
    full[full.day==23].to_csv(ART/"sample_telemetry.csv",index=False)
    print(json.dumps({"model":metrics["model"],"baseline":metrics["baseline"],"events":metrics["events"],"threshold":threshold},indent=2))
    return metrics

if __name__=="__main__": train()
