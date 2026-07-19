"""
dashboard.py — HTML Dashboard for Drift Monitoring

Generates a self-contained HTML dashboard showing:
  - PSI / CSI / KL-Divergence metrics
  - Feature-level drift heatmap
  - Model performance impact
"""
import json
import numpy as np
import pandas as pd
from typing import Dict


def generate_dashboard_html(
    drift_results: pd.DataFrame,
    performance_results: pd.DataFrame,
    save_path: str = "drift_dashboard.html",
) -> str:
    """Generate a self-contained HTML dashboard for drift monitoring."""

    # Prepare data for JS
    drift_json = drift_results.to_json(orient="records")
    perf_json = performance_results.to_json(orient="records")

    # Get unique features and methods
    features = drift_results["feature"].unique().tolist()[:10]
    methods = drift_results["method"].unique().tolist()

    # Build heatmap data
    heatmap_data = []
    for _, row in drift_results.iterrows():
        if row["feature"] in features:
            heatmap_data.append({
                "feature": row["feature"],
                "method": row["method"],
                "drift": 1 if row["drift_detected"] else 0,
                "statistic": round(row["statistic"], 4),
            })

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Drift Monitoring Dashboard</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #0f172a; color: #e2e8f0; padding: 20px; }}
h1 {{ color: #38bdf8; margin-bottom: 8px; font-size: 24px; }}
h2 {{ color: #94a3b8; font-size: 16px; margin-bottom: 20px; font-weight: normal; }}
h3 {{ color: #f1f5f9; margin: 20px 0 12px; font-size: 18px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }}
.card {{ background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; }}
.metric {{ display: inline-block; background: #334155; border-radius: 8px; padding: 12px 20px;
           margin: 5px; text-align: center; }}
.metric .value {{ font-size: 28px; font-weight: bold; }}
.metric .label {{ font-size: 12px; color: #94a3b8; }}
.green {{ color: #4ade80; }} .red {{ color: #f87171; }} .yellow {{ color: #fbbf24; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; }}
th {{ color: #94a3b8; font-weight: 600; }}
.drift-yes {{ background: #7f1d1d; color: #fca5a5; padding: 2px 8px; border-radius: 4px; font-size: 11px; }}
.drift-no {{ background: #14532d; color: #86efac; padding: 2px 8px; border-radius: 4px; font-size: 11px; }}
.bar {{ height: 20px; border-radius: 4px; display: inline-block; min-width: 4px; }}
.perf-row {{ display: flex; align-items: center; margin: 8px 0; }}
.perf-label {{ width: 160px; font-size: 13px; }}
.perf-bar-bg {{ flex: 1; background: #334155; border-radius: 4px; height: 24px; position: relative; }}
.perf-bar {{ height: 24px; border-radius: 4px; transition: width 0.5s; }}
.perf-val {{ position: absolute; right: 8px; top: 3px; font-size: 12px; }}
</style></head><body>
<h1>Model Monitoring & Drift Detection Dashboard</h1>
<h2>PSI · KL-Divergence · KS Test · Wasserstein Distance</h2>

<div class="grid">
<div class="card">
<h3>Drift Detection Summary</h3>
<div id="summary-metrics"></div>
</div>
<div class="card">
<h3>Performance Impact</h3>
<div id="perf-chart"></div>
</div>
</div>

<div class="card" style="margin-top:20px;">
<h3>Feature × Method Drift Heatmap</h3>
<table id="heatmap-table"><thead><tr><th>Feature</th></tr></thead><tbody></tbody></table>
</div>

<div class="card" style="margin-top:20px;">
<h3>Detailed Drift Statistics</h3>
<table id="detail-table">
<thead><tr><th>Feature</th><th>Method</th><th>Statistic</th><th>P-value</th><th>Drift?</th></tr></thead>
<tbody></tbody>
</table>
</div>

<script>
const driftData = {drift_json};
const perfData = {perf_json};
const heatmap = {json.dumps(heatmap_data)};
const features = {json.dumps(features)};
const methods = {json.dumps(methods)};

// Summary metrics
const total = driftData.length;
const drifted = driftData.filter(d => d.drift_detected).length;
const rate = (drifted / total * 100).toFixed(1);
const cls = drifted/total > 0.5 ? 'red' : drifted/total > 0.2 ? 'yellow' : 'green';
document.getElementById('summary-metrics').innerHTML = `
  <div class="metric"><div class="value ${{cls}}">${{rate}}%</div><div class="label">Drift Rate</div></div>
  <div class="metric"><div class="value">${{drifted}}</div><div class="label">Drifted</div></div>
  <div class="metric"><div class="value">${{total - drifted}}</div><div class="label">Stable</div></div>
  <div class="metric"><div class="value">${{features.length}}</div><div class="label">Features</div></div>`;

// Performance chart
let perfHtml = '';
perfData.forEach(p => {{
  const pct = (p.accuracy * 100).toFixed(1);
  const color = p.accuracy_drop > 0.05 ? '#f87171' : p.accuracy_drop > 0 ? '#fbbf24' : '#4ade80';
  perfHtml += `<div class="perf-row">
    <div class="perf-label">${{p.scenario}}</div>
    <div class="perf-bar-bg">
      <div class="perf-bar" style="width:${{pct}}%;background:${{color}}"></div>
      <div class="perf-val">${{pct}}%</div>
    </div></div>`;
}});
document.getElementById('perf-chart').innerHTML = perfHtml;

// Heatmap
let hdr = '<tr><th>Feature</th>';
methods.forEach(m => hdr += `<th>${{m}}</th>`);
hdr += '</tr>';
document.querySelector('#heatmap-table thead').innerHTML = hdr;
let tbody = '';
features.forEach(f => {{
  tbody += `<tr><td>${{f}}</td>`;
  methods.forEach(m => {{
    const cell = heatmap.find(h => h.feature === f && h.method === m);
    if (cell) {{
      const cls = cell.drift ? 'drift-yes' : 'drift-no';
      tbody += `<td><span class="${{cls}}">${{cell.drift ? 'DRIFT' : 'OK'}} (${{cell.statistic}})</span></td>`;
    }} else tbody += '<td>-</td>';
  }});
  tbody += '</tr>';
}});
document.querySelector('#heatmap-table tbody').innerHTML = tbody;

// Detail table
let dtbody = '';
driftData.forEach(d => {{
  const cls = d.drift_detected ? 'drift-yes' : 'drift-no';
  const label = d.drift_detected ? 'YES' : 'NO';
  const pval = d.p_value !== null ? d.p_value.toFixed(6) : 'N/A';
  dtbody += `<tr><td>${{d.feature}}</td><td>${{d.method}}</td><td>${{d.statistic.toFixed(4)}}</td><td>${{pval}}</td><td><span class="${{cls}}">${{label}}</span></td></tr>`;
}});
document.querySelector('#detail-table tbody').innerHTML = dtbody;
</script></body></html>"""

    with open(save_path, "w") as f:
        f.write(html)
    print(f"✓ Dashboard saved to: {save_path}")
    return save_path
