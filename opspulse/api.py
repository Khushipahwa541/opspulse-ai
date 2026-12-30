"""FastAPI inference service. Run: uvicorn opspulse.api:app --reload"""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .inference import load_model, predict

app=FastAPI(title="OpsPulse AI",version="1.0.0",description="Synthetic telemetry demo: 15-minute incident warning.")
model=load_model()

class Sample(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    latency_ms: float=Field(ge=0,le=100000)
    error_pct: float=Field(ge=0,le=100)
    cpu_pct: float=Field(ge=0,le=100)
    memory_pct: float=Field(ge=0,le=100)
    queue_depth: float=Field(ge=0,le=10000000)
    req_per_s: float=Field(ge=0,le=10000000)

class Request(BaseModel):
    model_config=ConfigDict(extra="forbid")
    window:list[Sample]=Field(min_length=3,max_length=3)

@app.get("/health")
def health(): return {"status":"ok","model_version":"1.0.0","data":"synthetic"}

@app.post("/predict")
def inference(request:Request):
    try: return predict([s.model_dump() for s in request.window], model)
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
