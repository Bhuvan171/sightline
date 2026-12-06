"""Build standalone interactive HTML report (site/sar.html) with leaderboard, knob breakdowns, and SVG map inspector.

python -m sightline.sar_report --data data/sar --results results/sar --out site/sar.html
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import shutil
from pathlib import Path

from sightline.sar_metrics import summarize_model


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _num(val: float | None, fmt: str = ".2f") -> str:
    return "—" if val is None else format(val, fmt)


def build_sar_report(data_dir: Path, results_dir: Path, out_html: Path, max_scenes: int = 24) -> Path:
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    img_out = out_html.parent / "sar_img"
    img_out.mkdir(parents=True, exist_ok=True)

    items = [json.loads(l) for l in open(data_dir / "items.jsonl")]
    scenes = [json.loads(l) for l in open(data_dir / "scenes.jsonl")]
    items_by_id = {it["id"]: it for it in items}
    build_log = json.loads((data_dir / "build_log.json").read_text()) if (data_dir / "build_log.json").exists() else {}

    model_rows: dict[str, list[dict]] = {}
    summaries: list[dict] = []
    for f in sorted(glob.glob(str(results_dir / "*.jsonl"))):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows:
            continue
        name = Path(f).stem
        model_rows[name] = rows
        s = summarize_model(items_by_id, rows)
        s["name"] = name
        summaries.append(s)

    # Sort non-baselines first by S2 strict F1, then baselines
    summaries.sort(key=lambda s: (s["name"].startswith("baseline-"), -(s["s2_f1_strict"] or 0.0)))

    # Copy images & package scene inspector payload
    by_model_item = {name: {r["id"]: r for r in rows} for name, rows in model_rows.items()}
    inspector_scenes = []
    for sc in scenes[:max_scenes]:
        sid = sc["scene_id"]
        src_img = data_dir / sc["image"]
        dst_name = f"{sid}.jpg"
        if src_img.exists():
            shutil.copy2(src_img, img_out / dst_name)
        src_ver = data_dir / sc["verify_image"]
        ver_name = f"{sid}_gt.jpg"
        if src_ver.exists():
            shutil.copy2(src_ver, img_out / ver_name)

        preds = {}
        for name, rmap in by_model_item.items():
            r1 = rmap.get(f"{sid}-S1")
            r2 = rmap.get(f"{sid}-S2")
            r3 = rmap.get(f"{sid}-S3")
            preds[name] = dict(
                s1=r1.get("pred") if r1 else None,
                s2=r2.get("pred") if r2 else None,
                s2_f1=r2["grade"]["strict"]["f1"] if (r2 and "grade" in r2 and "strict" in r2["grade"]) else None,
                s2_raw=(r2.get("raw") or "")[:600] if r2 else "",
                s3=r3.get("pred") if r3 else None,
            )
        inspector_scenes.append(
            dict(
                scene_id=sid,
                site=sc["site"],
                image=f"sar_img/{dst_name}",
                verify_image=f"sar_img/{ver_name}",
                knobs=sc["knobs"],
                fires=[[f["x"], f["y"]] for f in sc.get("fires", sc.get("people", []))],
                distractors=[[d["x"], d["y"], d["kind"]] for d in sc["distractors"]],
                preds=preds,
            )
        )

    lb_rows_html = []
    for s in summaries:
        cls = "baseline" if s["name"].startswith("baseline-") else "model"
        lb_rows_html.append(
            f"<tr class='{cls}'>"
            f"<td><b>{html.escape(s['name'])}</b></td>"
            f"<td>{_pct(s['s2_f1_strict'])}</td>"
            f"<td>{_pct(s['s2_f1_relaxed'])}</td>"
            f"<td>{_pct(s['s2_recall_strict'])}</td>"
            f"<td>{_pct(s['s2_prec_strict'])}</td>"
            f"<td>{_num(s['s2_mean_err'])}</td>"
            f"<td>{_pct(s['s1_acc'])}</td>"
            f"<td>{_pct(s['s1_empty_fpr'])}</td>"
            f"<td>{_pct(s['s3_acc'])}</td>"
            f"<td>{_num(s['s3_mae'])}</td>"
            f"<td>{_pct(s['s2_twin_both_ok'])}</td>"
            f"<td>{_pct(s['cross_task_consistency'])}</td>"
            f"</tr>"
        )

    knob_cards = []
    for knob, label in [
        ("altitude_tier", "Simulated Drone Altitude (Scale)"),
        ("clutter_tier", "Terrain Visual Clutter"),
        ("fire_stage", "Fire Stage (Active vs. Smoldering)"),
        ("occlusion", "Partial Canopy Occlusion"),
        ("lighting", "Lighting & Atmospheric Haze"),
    ]:
        rows_k = []
        for s in summaries:
            bk = s["breakdowns"].get(knob, {})
            cells = "".join(f"<td>{_pct(v)}</td>" for _, v in bk.items())
            rows_k.append(f"<tr><td>{html.escape(s['name'])}</td>{cells}</tr>")
        headers = "".join(f"<th>{html.escape(k)}</th>" for k in (summaries[0]["breakdowns"].get(knob, {}) if summaries else {}))
        knob_cards.append(
            f"<div class='card'><h3>{html.escape(label)} (S2 Strict F1 @ ±6)</h3>"
            f"<table><thead><tr><th>Model</th>{headers}</tr></thead><tbody>{''.join(rows_k)}</tbody></table></div>"
        )

    payload = json.dumps(dict(models=[s["name"] for s in summaries], scenes=inspector_scenes))

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SightLine Fire-SAR — Aerial Forest Fire Detection &amp; Localization Benchmark</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --mut:#8b949e; --acc:#58a6ff; --ok:#3fb950; --bad:#f85149; --warn:#d29922; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:28px 20px 64px; }}
  h1,h2,h3 {{ margin:0 0 12px; font-weight:650; }}
  p.sub {{ color:var(--mut); margin:0 0 24px; max-width:860px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:24px; }}
  .stat {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px 16px; }}
  .stat .v {{ font-size:24px; font-weight:700; color:var(--acc); }}
  .stat .k {{ font-size:12px; color:var(--mut); text-transform:uppercase; letter-spacing:.04em; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--bd); text-align:right; white-space:nowrap; }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ color:var(--mut); font-weight:600; font-size:12px; }}
  tr.baseline {{ color:var(--mut); background:rgba(255,255,255,0.02); }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:16px; }}
  .inspector {{ display:grid; grid-template-columns:minmax(320px,620px) 1fr; gap:20px; align-items:start; }}
  @media (max-width:960px) {{ .inspector {{ grid-template-columns:1fr; }} }}
  .map-box {{ position:relative; width:100%; max-width:620px; border:1px solid var(--bd); border-radius:8px; overflow:hidden; }}
  .map-box img {{ width:100%; display:block; }}
  .map-box svg {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; align-items:center; }}
  select, button {{ background:#0d1117; color:var(--fg); border:1px solid var(--bd); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:11px; border:1px solid var(--bd); margin-right:6px; color:var(--mut); }}
  pre {{ background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:12px; white-space:pre-wrap; font-size:12px; max-height:240px; overflow:auto; }}
  .legend {{ font-size:12px; color:var(--mut); margin-top:8px; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; vertical-align:middle; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>SightLine Fire-SAR — Aerial Forest Fire Detection &amp; Localization</h1>
  <p class="sub">Top-down real forested aerial tiles (8 cm/px PDOK orthophotos) with realistic early-stage forest fires (charred burn scar, active flames / smoldering embers, partial canopy occlusion, drifting smoke plumes) and wildfire false-positive distractors (morning mist wisps, autumn foliage patches, dark clearings). Evaluated with Hungarian bipartite matching on a 0–100 map coordinate grid.</p>

  <div class="stats">
    <div class="stat"><div class="v">{len(scenes)}</div><div class="k">Fire-Watch Scenes</div></div>
    <div class="stat"><div class="v">{len(items)}</div><div class="k">Total Items (S1/S2/S3)</div></div>
    <div class="stat"><div class="v">{len(summaries)}</div><div class="k">Evaluated Models &amp; Baselines</div></div>
    <div class="stat"><div class="v">±6 / ±10</div><div class="k">Grid Tolerances (0–100)</div></div>
    <div class="stat"><div class="v">{sum(build_log.get('drops', {}).values())}</div><div class="k">Dropped Low-Contrast/Tight Scenes</div></div>
  </div>

  <div class="card">
    <h2>Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Model / Baseline</th>
          <th>S2 F1 @±6</th>
          <th>S2 F1 @±10</th>
          <th>S2 Recall @±6</th>
          <th>S2 Prec @±6</th>
          <th>Mean Err</th>
          <th>S1 Presence</th>
          <th>S1 Empty FPR</th>
          <th>S3 Count Acc</th>
          <th>S3 MAE</th>
          <th>Twin Exact</th>
          <th>Consistency</th>
        </tr>
      </thead>
      <tbody>{''.join(lb_rows_html)}</tbody>
    </table>
  </div>

  <div class="grid2">{''.join(knob_cards)}</div>

  <div class="card">
    <h2>Interactive Map Inspector</h2>
    <div class="controls">
      <label>Scene: <select id="sceneSel"></select></label>
      <label>Model overlay: <select id="modelSel"></select></label>
      <label><input type="checkbox" id="showGt" checked> Fire Core GT (±6 circle)</label>
      <label><input type="checkbox" id="showDis" checked> Distractors</label>
      <label><input type="checkbox" id="showPred" checked> Model Predictions</label>
    </div>
    <div class="inspector">
      <div>
        <div class="map-box">
          <img id="mapImg" alt="SAR scene">
          <svg id="mapSvg" viewBox="0 0 1024 1024"></svg>
        </div>
        <div class="legend">
          <span class="dot" style="background:var(--ok)"></span>Fire ignition core (r = 6 map units)
          &nbsp;&nbsp;<span class="dot" style="background:var(--warn)"></span>Distractor (mist / autumn foliage / dark clearing)
          &nbsp;&nbsp;<span class="dot" style="background:#ff4d6d"></span>Model predicted (x, y)
        </div>
      </div>
      <div>
        <div id="sceneMeta" style="margin-bottom:10px;"></div>
        <div id="predSummary" style="margin-bottom:10px;"></div>
        <h3>Model S2 Reasoning</h3>
        <pre id="predRaw"></pre>
        <p style="font-size:12px;color:var(--mut);">QC Verification image with 4× zoom crops: <a id="verifyLink" href="#" target="_blank" style="color:var(--acc);">Open GT zoom strip</a></p>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {payload};
const sceneSel = document.getElementById('sceneSel');
const modelSel = document.getElementById('modelSel');
const showGt = document.getElementById('showGt');
const showDis = document.getElementById('showDis');
const showPred = document.getElementById('showPred');

DATA.scenes.forEach((s, i) => {{
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `${{s.scene_id}} · ${{s.site}} · ${{s.knobs.altitude_tier}} · ${{s.knobs.fire_stage}} · n=${{s.knobs.n_fires}}` + (s.twin_role ? ` [${{s.twin_role}}]` : '');
  sceneSel.appendChild(opt);
}});
DATA.models.forEach(m => {{
  const opt = document.createElement('option');
  opt.value = m;
  opt.textContent = m;
  modelSel.appendChild(opt);
}});

function toPx(u) {{ return 40 + (u / 100) * 944; }}

function render() {{
  const sc = DATA.scenes[sceneSel.value || 0];
  const m = modelSel.value;
  document.getElementById('mapImg').src = sc.image;
  document.getElementById('verifyLink').href = sc.verify_image;

  const k = sc.knobs;
  document.getElementById('sceneMeta').innerHTML =
    `<span class="pill">Altitude: ${{k.altitude_tier}} (${{k.span_m}}m)</span>` +
    `<span class="pill">Stage: ${{k.fire_stage}}</span>` +
    `<span class="pill">Clutter: ${{k.clutter_tier}}</span>` +
    `<span class="pill">Occlusion: ${{k.occlusion}}</span>` +
    `<span class="pill">Lighting: ${{k.lighting}}</span>` +
    `<span class="pill">Fires: ${{k.n_fires}}</span>` +
    `<span class="pill">Distractors: ${{k.n_distractors}}</span>`;

  const svg = document.getElementById('mapSvg');
  let els = [];
  const rTol = (6.0 / 100.0) * 944.0;
  if (showDis.checked) {{
    sc.distractors.forEach(([x, y, kind]) => {{
      const px = toPx(x), py = toPx(y);
      els.push(`<rect x="${{px-11}}" y="${{py-11}}" width="22" height="22" fill="none" stroke="#d29922" stroke-width="2" stroke-dasharray="4 3"/>`);
    }});
  }}
  if (showGt.checked) {{
    sc.fires.forEach(([x, y], idx) => {{
      const px = toPx(x), py = toPx(y);
      els.push(`<circle cx="${{px}}" cy="${{py}}" r="${{rTol}}" fill="rgba(63,185,80,0.12)" stroke="#3fb950" stroke-width="2.5"/>`);
      els.push(`<circle cx="${{px}}" cy="${{py}}" r="4" fill="#3fb950"/>`);
    }});
  }}
  const p = (sc.preds && sc.preds[m]) || {{}};
  if (showPred.checked && Array.isArray(p.s2)) {{
    p.s2.forEach(([x, y]) => {{
      const px = toPx(x), py = toPx(y);
      els.push(`<line x1="${{px-9}}" y1="${{py-9}}" x2="${{px+9}}" y2="${{py+9}}" stroke="#ff4d6d" stroke-width="3"/>`);
      els.push(`<line x1="${{px+9}}" y1="${{py-9}}" x2="${{px-9}}" y2="${{py+9}}" stroke="#ff4d6d" stroke-width="3"/>`);
    }});
  }}
  svg.innerHTML = els.join('');

  document.getElementById('predSummary').innerHTML =
    `<b>GT Fires:</b> ${{JSON.stringify(sc.fires)}}<br>` +
    `<b>${{m}}</b> → S1: <code>${{p.s1 ?? '—'}}</code> · S2: <code>${{JSON.stringify(p.s2 ?? '—')}}</code> (F1@6=${{p.s2_f1 ?? '—'}}) · S3: <code>${{p.s3 ?? '—'}}</code>`;
  document.getElementById('predRaw').textContent = p.s2_raw || '(No reasoning trace for baseline / model not evaluated yet)';
}}

[sceneSel, modelSel, showGt, showDis, showPred].forEach(el => el.addEventListener('change', render));
render();
</script>
</body>
</html>"""
    out_html.write_text(page)
    return out_html


def main():
    ap = argparse.ArgumentParser(description="Build interactive HTML report for SightLine SAR.")
    ap.add_argument("--data", default="data/sar")
    ap.add_argument("--results", default="results/sar")
    ap.add_argument("--out", default="site/sar.html")
    ap.add_argument("--max-scenes", type=int, default=24)
    args = ap.parse_args()
    out = build_sar_report(Path(args.data), Path(args.results), Path(args.out), max_scenes=args.max_scenes)
    print(f"Wrote SAR report -> {out}")


if __name__ == "__main__":
    main()
