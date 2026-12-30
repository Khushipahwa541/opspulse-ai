from pathlib import Path
root=Path(__file__).resolve().parent
html=(root/"web/dashboard.template.html").read_text()
for token,name in [("__MODEL__","model.json"),("__METRICS__","metrics.json"),("__SCENARIOS__","scenarios.json")]:
    html=html.replace(token,(root/"artifacts"/name).read_text())
(root/"web/OpsPulse-AI.html").write_text(html)
print("Dashboard built: web/OpsPulse-AI.html")
