"""Score chronological telemetry CSVs without requiring the REST API.
Required columns: service, timestamp, six telemetry metrics; all other columns ignored.
"""
import argparse
import pandas as pd
from .data import METRICS
from .inference import predict,load_model

def score_csv(source,destination):
    df=pd.read_csv(source)
    required=["service","timestamp"]+METRICS
    missing=set(required)-set(df.columns)
    if missing: raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    df=df[required].copy()
    df["timestamp"]=pd.to_datetime(df["timestamp"],utc=True,errors="raise")
    if df["service"].isna().any() or df.duplicated(["service","timestamp"]).any():
        raise ValueError("Service names must be present; duplicate service/timestamp rows not allowed.")
    df=df.sort_values(["service","timestamp"])
    model=load_model(); out=[]
    for service,g in df.groupby("service"):
        for i in range(2,len(g)):
            w=g.iloc[i-2:i+1]
            if not (w.timestamp.diff().iloc[1:]==pd.Timedelta(minutes=5)).all(): continue
            r=predict(w[METRICS].to_dict("records"),model)
            out.append({"service":service,"timestamp":w.iloc[-1].timestamp,
                        "risk":r["risk"],"alert":r["alert"],"top_sensitivity":r["sensitivity"][0]["metric"],
                        "outside_training_range":";".join(r["outside_training_range"])})
    pd.DataFrame(out,columns=["service","timestamp","risk","alert","top_sensitivity","outside_training_range"]).to_csv(destination,index=False)
    print(f"Scored {len(out)} windows; saved {destination}")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("destination")
    a=p.parse_args();score_csv(a.source,a.destination)
if __name__=="__main__":main()
