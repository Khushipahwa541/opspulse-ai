import json
import unittest
from pathlib import Path
import numpy as np
import joblib
from opspulse.data import generate,featurize,features_from_window,METRICS,FEATURES
from opspulse.inference import predict,predict_features,load_model
from opspulse.train import score

ROOT=Path(__file__).resolve().parents[1]
class TestOpsPulse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=featurize(generate())
        cls.model=load_model()
        cls.bundle=joblib.load(ROOT/"artifacts"/"model.joblib")

    def test_tree_export_parity(self):
        x=self.frame.sample(200,random_state=202)[FEATURES].to_numpy()
        expected=score(self.bundle["model"],self.bundle["calibrator"],x)
        actual=np.array([predict_features(self.model,row) for row in x])
        np.testing.assert_allclose(expected,actual,atol=1e-10,rtol=1e-9)

    def test_live_window_parity(self):
        group=self.frame[self.frame.service=="Checkout"].iloc[100:103]
        window=group[METRICS].to_dict("records")
        np.testing.assert_allclose(features_from_window(window),group.iloc[-1][FEATURES].to_numpy(dtype=float))
        result=predict(window,self.model)
        self.assertTrue(0<=result["risk"]<=1)
        self.assertEqual(result["alert"],result["risk"]>=result["threshold"])
        self.assertEqual(len(result["sensitivity"]),6)

    def test_future_features_do_not_leak(self):
        group=self.frame[self.frame.service=="Checkout"].iloc[:50][["service","timestamp"]+METRICS].copy()
        original=featurize(group).iloc[20][FEATURES].to_numpy(dtype=float)
        group.loc[group.index[21:],METRICS]=999
        changed=featurize(group).iloc[20][FEATURES].to_numpy(dtype=float)
        np.testing.assert_allclose(original,changed)

    def test_label_excludes_current_incidents(self):
        frame=self.frame
        for _,g in frame.groupby("service"):
            for i in np.flatnonzero(g.target.to_numpy())[:50]:
                self.assertTrue(g.incident_onset.iloc[i+1:i+4].any())

    def test_validation(self):
        window=self.frame.iloc[:3][METRICS].to_dict("records")
        window[0]["cpu_pct"]=101
        with self.assertRaises(ValueError): predict(window,self.model)
        with self.assertRaises(ValueError): predict(window[:2],self.model)
        window[0]["cpu_pct"]=float("nan")
        with self.assertRaises(ValueError): predict(window,self.model)

    def test_api(self):
        from fastapi.testclient import TestClient
        from opspulse.api import app
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code,200)
            group=self.frame[self.frame.service=="Checkout"].iloc[100:103]
            body={"window":group[METRICS].to_dict("records")}
            response=client.post("/predict",json=body)
            self.assertEqual(response.status_code,200)
            self.assertAlmostEqual(response.json()["risk"],predict(body["window"],self.model)["risk"],places=12)
            self.assertEqual(client.post("/predict",json={"window":body["window"][:2]}).status_code,422)

    def test_splits(self):
        metrics=json.loads((ROOT/"artifacts"/"metrics.json").read_text())
        splits=metrics["splits"]
        self.assertLess(splits["train"]["days"][1],splits["calibration"]["days"][0])
        self.assertLess(splits["calibration"]["days"][1],splits["policy"]["days"][0])
        self.assertLess(splits["policy"]["days"][1],splits["test"]["days"][0])
        self.assertEqual(sum(sum(row) for row in metrics["model"]["confusion"]),metrics["model"]["samples"])

if __name__=="__main__":unittest.main()
