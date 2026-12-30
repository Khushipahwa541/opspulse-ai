"""Online inference, input validation and local counterfactual sensitivity."""
from pathlib import Path
import json
import math
from .data import METRICS, features_from_window

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/"artifacts"/"model.json"
BOUNDS={"latency_ms":(0,100000),"error_pct":(0,100),"cpu_pct":(0,100),
        "memory_pct":(0,100),"queue_depth":(0,10000000),"req_per_s":(0,10000000)}

def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text())

def float32(x):
    import struct
    return struct.unpack("f",struct.pack("f",x))[0]

def predict_features(model, features):
    x=[float32(float(v)) for v in features]
    raw=model["initial"]
    for tree in model["trees"]:
        node=0
        while tree["l"][node]!=-1:
            node=tree["l"][node] if x[tree["f"][node]]<=tree["t"][node] else tree["r"][node]
        raw+=model["learning_rate"]*tree["v"][node]
    z=model["calibration_coef"]*raw+model["calibration_intercept"]
    return 1/(1+math.exp(-max(-700,min(700,z))))

def validate(window):
    if len(window)!=3: raise ValueError("Send exactly three consecutive 5-minute samples, oldest first.")
    for row in window:
        if set(row)!=set(METRICS): raise ValueError("Each sample must contain all six metrics, and no extra fields.")
        for m,(lo,hi) in BOUNDS.items():
            v=float(row[m])
            if not math.isfinite(v) or not lo<=v<=hi: raise ValueError(f"{m} outside valid range [{lo}, {hi}].")

def predict(window, model=None):
    validate(window)
    m=model or load_model()
    x=features_from_window(window).tolist()
    risk=predict_features(m,x)
    impacts=[]
    for i,metric in enumerate(METRICS):
        swapped=x.copy()
        for j in [i,i+6,i+12]: swapped[j]=m["medians"][j]
        impacts.append({"metric":metric,"risk_change":risk-predict_features(m,swapped)})
    impacts.sort(key=lambda a:abs(a["risk_change"]),reverse=True)
    ood=[name for i,name in enumerate(METRICS) if x[i]<m["lower"][i] or x[i]>m["upper"][i]]
    return {"risk":risk,"threshold":m["threshold"],"alert":risk>=m["threshold"],
            "horizon_minutes":15,"sensitivity":impacts,"outside_training_range":ood,
            "model_version":"1.0.0","disclaimer":"Synthetic-data demo; sensitivities are not causal diagnoses."}
