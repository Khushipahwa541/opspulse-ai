"""Reproducible synthetic telemetry with incident labels and decoy disturbances."""
import numpy as np
import pandas as pd

SERVICES = ["Checkout", "Payments", "Search", "Identity", "Inventory", "Notifications"]
METRICS = ["latency_ms", "error_pct", "cpu_pct", "memory_pct", "queue_depth", "req_per_s"]
FEATURES = METRICS + [f"{m}_mean3" for m in METRICS] + [f"{m}_delta3" for m in METRICS]
CAUSES = ["Traffic overload", "Database bottleneck", "Memory pressure", "Dependency failure"]
START = pd.Timestamp("2026-01-01", tz="UTC")
FREQ = 288  # 5-minute samples per day
HORIZON = 3

def generate(seed=42, days=24):
    """Simulate normal variation, true incidents, and similar-looking benign spikes.
    Cause, future outcome, date and identity are never included as features.
    """
    rng = np.random.default_rng(seed)
    frames = []
    # per-service offsets permit different normal operating points.
    offsets = np.array([[0,0,0,0,0,0],[18,.12,5,4,3,-35],[-12,-.06,7,-6,-2,60],
                        [10,.06,-5,3,1,-55],[30,.18,1,8,4,-20],[-30,-.02,-7,-3,-3,-80]])
    signatures = np.array([[90,1.7,23,5,46,75],[145,1.1,7,4,48,0],
                           [65,.5,6,20,19,-4],[106,3.5,5,2,20,-27]])
    for day in range(days):
        for sid, service in enumerate(SERVICES):
            x = np.arange(FREQ)
            wave = np.sin((x-60)/FREQ*2*np.pi)
            demand = 0.8*wave + .25*np.sin(x/FREQ*4*np.pi)
            base = np.array([115,.35,40,53,8,170])+offsets[sid]
            normal = base + demand[:,None]*np.array([25,.16,12,4,6,75])
            # Autocorrelated daily random walks plus independent noise.
            noise = rng.normal(0,[10,.16,4,2.5,3,12],(FREQ,6))
            for t in range(1,FREQ):
                noise[t] += .58*noise[t-1]
            v = normal+noise+rng.normal(0,[9,.08,4,3,2,14],(1,6))
            if day >= 20: # deliberately held-out distribution shift
                v += np.array([12,.08,3,3,2,10])
            active = np.zeros(FREQ,dtype=bool)
            onset = np.zeros(FREQ,dtype=bool)
            cause = np.full(FREQ,"",dtype=object)
            used = []
            # Real fault launches and benign decoys: similar leading trends but distinct outcomes.
            for truth, n in [(True,int(rng.integers(1,4))), (False,int(rng.integers(2,6)))]:
                for _ in range(n):
                    options = [i for i in range(20,FREQ-22) if all(abs(i-j)>25 for j in used)]
                    if not options: continue
                    t = int(rng.choice(options)); used.append(t)
                    ci=int(rng.integers(0,4)); sig=signatures[ci].copy()
                    pre=int(rng.integers(4,9)); length=int(rng.integers(4,12))
                    strength=float(rng.uniform(.44,1.05))
                    if not truth: strength*=rng.uniform(.60,1.12)
                    mask=rng.uniform(.7,1.3,6)
                    # Partial warning signal; abrupt incidents are explicitly possible.
                    if truth and rng.random()<.15: strength*=.16
                    for k in range(pre):
                        f=((k+1)/pre)**rng.uniform(1.0,2.0)
                        v[t-pre+k]+=sig*mask*strength*f
                    if truth:
                        onset[t]=True; active[t:t+length]=True; cause[t:t+length]=CAUSES[ci]
                        v[t:t+length]+=sig*mask*rng.uniform(1.6,2.25)
                        for k in range(4):
                            v[t+length+k]+=sig*mask*(.65-.13*k)
                    else:
                        for k in range(4):
                            v[t+k]+=sig*mask*strength*(1-k/4)
            v=np.clip(v,[5,0,0,0,0,0],[1600,100,100,100,2000,2500])
            frame=pd.DataFrame(v,columns=METRICS)
            frame["timestamp"]=START+pd.to_timedelta(5*(day*FREQ+x),unit="min")
            frame["day"]=day; frame["service"]=service
            frame["incident_onset"]=onset; frame["incident_active"]=active; frame["cause"]=cause
            # Future outcome for scoring only. Current active incidents excluded from training/evaluation.
            target=np.zeros(FREQ,dtype=int)
            for h in range(1,HORIZON+1): target[:-h] |= onset[h:]
            frame["target"]=target
            frames.append(frame)
    return pd.concat(frames,ignore_index=True).sort_values(["service","timestamp"]).reset_index(drop=True)

def featurize(df):
    """Trailing features only; stable per-service grouping, no future information."""
    df=df.sort_values(["service","timestamp"]).copy()
    group=df.groupby("service",sort=False)
    for m in METRICS:
        df[f"{m}_mean3"]=group[m].transform(lambda x:x.rolling(3,min_periods=1).mean())
        df[f"{m}_delta3"]=df[m]-group[m].shift(2).fillna(df[m])
    return df

def features_from_window(window):
    """Exactly 3 or more ordered 5-minute observations; only the final 3 used."""
    a=np.asarray([[row[m] for m in METRICS] for row in window[-3:]],dtype=float)
    if len(a)!=3 or not np.isfinite(a).all():
        raise ValueError("Provide at least three complete, finite telemetry samples.")
    return np.concatenate([a[-1],a.mean(axis=0),a[-1]-a[0]])
