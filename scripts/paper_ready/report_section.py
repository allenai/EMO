#!/usr/bin/env python3
"""The "Paper-ready" tab of the Disjoint Training Report (built by scripts/olmoe3_routing/build_report.py) and the LR-sweep analysis behind it.

Reads scripts/paper_ready/results/lr_sweep.json (written by `lr_sweep.py --export`), so it needs neither weka nor Beaker.
  python3 scripts/paper_ready/report_section.py      # print the analysis
"""
import json, math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results/lr_sweep.json"
SPLIT = Path(__file__).resolve().parent / "results/split.json"
SHADES = {"4": "#84b9f3", "8": "#338ced", "16": "#1b64be", "32": "#0e3d7e"}   # training length is ordered: one hue, light to dark
TARGET = 130.0   # B tokens


def vertex(pts):
    """Lowest point of the parabola in log2(LR) through the best LR and its two neighbours: (lr, ce, bracketed, slope-free curvature)."""
    pts = sorted(pts); i = min(range(len(pts)), key=lambda j: pts[j][1])
    if i in (0, len(pts) - 1): return pts[i][0], pts[i][1], False, None
    (x0, y0), (x1, y1), (x2, y2) = [(math.log2(l), c) for l, c in pts[i - 1:i + 2]]
    d1, d2 = (y1 - y0) / (x1 - x0), (y2 - y1) / (x2 - x1); a = (d2 - d1) / (x2 - x0); x = (x0 + x1) / 2 - d1 / (2 * a)
    return 2 ** x, y1 + a * (x - x1) ** 2 + (d1 + a * (x1 - x0)) * (x - x1), True, a


def line(pts):
    """Least squares log(lr) = c + s log(tokens). Returns (slope, predict)."""
    X = [math.log(t) for t, _ in pts]; Y = [math.log(l) for _, l in pts]; mx, my = sum(X) / len(X), sum(Y) / len(Y)
    s = sum((x - mx) * (y - my) for x, y in zip(X, Y)) / sum((x - mx) ** 2 for x in X)
    return s, lambda t: math.exp(my + s * (math.log(t) - mx))


def floor_fit(pts):
    """Least squares CE = a + b * tokens^-c (a power law with a floor). Returns (a, b, c, predict)."""
    best = None
    for i in range(1, 3000):
        c = i / 1000; X = [t ** -c for t, _ in pts]; Y = [y for _, y in pts]; mx, my = sum(X) / len(X), sum(Y) / len(Y)
        b = sum((x - mx) * (y - my) for x, y in zip(X, Y)) / sum((x - mx) ** 2 for x in X); a = my - b * mx; e = sum((a + b * x - y) ** 2 for x, y in zip(X, Y))
        if best is None or e < best[0]: best = (e, a, b, c)
    _, a, b, c = best
    return a, b, c, lambda t: a + b * t ** -c


def analyse(R, split="val"):
    """Per length: decayed CE by LR and the best LR; over lengths: the trend, its 130B value, and how well the first lengths predict the last."""
    H = R["horizons"]; out = {"len": {}}
    for h, steps in H.items():
        pts = [(float(lr), R["decay"][h][lr]["end"][split]) for lr in R["lrs"] if R["decay"][h].get(lr, {}).get("end")]
        if len(pts) == len(R["decay"][h]): out["len"][h] = {"pts": pts, "best": vertex(pts), "tok": steps * 524288 / 1e9}
    ok = [(v["tok"], v["best"][0]) for v in out["len"].values() if v["best"][2]]
    if len(ok) >= 3:
        s, f = line(ok); out["slope"], out["pred"], out["ok"], out["f"] = s, f(TARGET), ok, f
        out["resid"] = [l / f(t) - 1 for t, l in ok]
        if len(ok) >= 4: s3, f3 = line(ok[:-1]); out["holdout"] = (s3, f3(ok[-1][0]), ok[-1][1], f3(TARGET))
    return out


ORANGE = {"4": "#f9c49f", "8": "#f59a5c", "16": "#d9621c", "32": "#8f3d0c"}   # the same lengths, before the decay
INK, MUTED, GRID = "#1f2933", "#667085", "#e4e7ec"
TIP_JS = ("<style>.pr-tip{display:none;position:fixed;background:#fff;border:1px solid #cbd5e1;border-radius:4px;padding:6px 8px;font-size:12px;max-width:420px;pointer-events:none;"
          "box-shadow:0 2px 6px rgba(0,0,0,.12);z-index:9}.pr-fig{display:inline-block;vertical-align:top;margin:4px 10px 8px 0}.pr-fig svg{max-width:100%;height:auto;font-family:inherit}"
          ".pr-fig [data-tip]{cursor:default}</style><div class='pr-tip' id='pr-tip'></div><script>(function(){const t=document.getElementById('pr-tip');"
          "document.addEventListener('mousemove',e=>{const m=e.target.closest&&e.target.closest('[data-tip]');if(!m){t.style.display='none';return;}t.innerHTML=m.dataset.tip;t.style.display='block';"
          "const w=t.offsetWidth,x=Math.min(e.clientX+14,window.innerWidth-w-8);t.style.left=x+'px';t.style.top=(e.clientY+14)+'px';});})();</script>")
esc = lambda x: str(x).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def hbar(rows, ref, ref_label, title, x_label, W=760, label_w=330):
    """Horizontal lollipops from a reference value: rows of (label, value, colour). Lower is better; the value is printed at the dot."""
    vals = [v for _, v, _ in rows if v is not None] + [ref]; lo, hi = min(vals), max(vals); pad = 0.08 * (hi - lo); lo -= pad; hi += pad
    rh, top = 26, 30; H = top + rh * len(rows) + 40; pw = W - label_w - 130; X = lambda v: label_w + (v - lo) / (hi - lo) * pw
    o = [f'<div class="pr-fig"><svg viewBox="0 0 {W} {H}" width="{W}" role="img" aria-label="{esc(title)}"><text x="{label_w}" y="14" font-size="13" font-weight="600" fill="{INK}">{esc(title)}</text>']
    o.append(f'<line x1="{X(ref):.1f}" y1="{top - 6}" x2="{X(ref):.1f}" y2="{top + rh * len(rows)}" stroke="{MUTED}" stroke-dasharray="4 3"/><text x="{X(ref) + 4:.1f}" y="{top + rh * len(rows) + 14}" font-size="11" fill="{MUTED}">{esc(ref_label)} {ref:.4f}</text>')
    for i, (lab, v, col) in enumerate(rows):
        y = top + rh * i + rh / 2
        o.append(f'<text x="{label_w - 10}" y="{y + 4:.1f}" font-size="12" text-anchor="end" fill="{INK}">{esc(lab)}</text>')
        if v is None: o.append(f'<text x="{label_w + 6}" y="{y + 4:.1f}" font-size="12" fill="{MUTED}">not finished</text>'); continue
        o.append(f'<line x1="{X(ref):.1f}" y1="{y:.1f}" x2="{X(v):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="3" stroke-linecap="round"/><circle cx="{X(v):.1f}" cy="{y:.1f}" r="5" fill="{col}" stroke="#fff" stroke-width="2"/>'
                 f'<text x="{X(v) + (9 if v >= ref else -9):.1f}" y="{y + 4:.1f}" font-size="12" text-anchor="{"start" if v >= ref else "end"}" fill="{INK}">{v:.4f} ({v - ref:+.3f})</text>')
    o.append(f'<text x="{label_w + pw / 2:.1f}" y="{H - 6}" font-size="11" text-anchor="middle" fill="{MUTED}">{esc(x_label)}</text></svg></div>')
    return "".join(o)


def timeline(pts, refs, marks, title, W=1120, H=430, ylo=2.30, yhi=2.40, letters=None):
    """One dot per finished experiment: x = when it finished, y = annealed CE (clipped at yhi). pts: dicts(t=datetime, v, kind, tip); kinds: (key, legend, colour);
    refs: (value, label) horizontal lines; marks: {index in pts: number} for the runs that set a new best."""
    import datetime as dt
    x0, y0, pw, ph = 52, 30, W - 70, H - 96; t0 = min(p["t"] for p in pts); t1 = max(p["t"] for p in pts); span = (t1 - t0).total_seconds()
    X = lambda t: x0 + 8 + (t - t0).total_seconds() / span * (pw - 16); Y = lambda v: y0 + (yhi - min(v, yhi)) / (yhi - ylo) * ph
    o = [f'<div class="pr-fig"><svg viewBox="0 0 {W} {H}" width="{W}" role="img" aria-label="{esc(title)}"><text x="{x0}" y="14" font-size="13" font-weight="600" fill="{INK}">{esc(title)}</text>']
    for k in range(int(round((yhi - ylo) / 0.02)) + 1):
        v = ylo + 0.02 * k; o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + pw}" y2="{Y(v):.1f}" stroke="{GRID}"/><text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{v:.2f}{"+" if k and v >= yhi - 1e-9 else ""}</text>')
    d = dt.datetime(t0.year, t0.month, t0.day, tzinfo=t0.tzinfo) + dt.timedelta(days=1)
    while d <= t1: o.append(f'<line x1="{X(d):.1f}" y1="{y0 + ph}" x2="{X(d):.1f}" y2="{y0 + ph + 5}" stroke="{MUTED}"/><text x="{X(d):.1f}" y="{y0 + ph + 18}" font-size="11" text-anchor="middle" fill="{MUTED}">{d.strftime("%b %d")}</text>'); d += dt.timedelta(days=1)
    for v, lab in refs: o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + pw}" y2="{Y(v):.1f}" stroke="{MUTED}" stroke-dasharray="5 4"/><text x="{x0 + 6}" y="{Y(v) - 4:.1f}" font-size="11" fill="{MUTED}">{esc(lab)} {v:.4f}</text>')
    best = None; path = []
    for i, p in enumerate(pts):   # the running best of the runs that count
        if i in marks:
            if best is not None: path.append(f"L{X(p['t']):.1f},{Y(best):.1f}")
            best = p["v"]; path.append(("L" if path else "M") + f"{X(p['t']):.1f},{Y(best):.1f}")
    if path: o.append(f'<path d="{"".join(path)}L{x0 + pw - 8:.1f},{Y(best):.1f}" fill="none" stroke="#257de0" stroke-width="2"/>')
    for i, p in sorted(enumerate(pts), key=lambda ip: (ip[0] in marks) + (ip[0] in (letters or {}))):
        col = p["kind"][2]; cx, cy = X(p["t"]), Y(p["v"]); tip = esc(f"<b>{p['v']:.4f}</b> {p['name']}<br>{p['tip']}")
        if p["v"] > yhi: o.append(f'<path d="M{cx - 5:.1f},{cy + 8:.1f}L{cx:.1f},{cy:.1f}L{cx + 5:.1f},{cy + 8:.1f}Z" fill="#fff" stroke="{col}" stroke-width="1.5" data-tip="{tip}"/>')
        elif letters and i in letters: o.append(f'<g data-tip="{tip}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="#667085" stroke="#fff" stroke-width="2"/><text x="{cx:.1f}" y="{cy + 3.5:.1f}" font-size="10" font-weight="700" text-anchor="middle" fill="#fff">{letters[i]}</text></g>')
        elif i in marks: o.append(f'<g data-tip="{tip}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="{col}" stroke="#fff" stroke-width="2"/><text x="{cx:.1f}" y="{cy + 3.5:.1f}" font-size="10" font-weight="700" text-anchor="middle" fill="#fff">{marks[i]}</text></g>')
        else: o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{col}" fill-opacity=".55" stroke="#fff" stroke-width="1" data-tip="{tip}"/>')
    lx = x0
    for _, lab, col in dict.fromkeys(p["kind"] for p in pts): o.append(f'<circle cx="{lx + 5}" cy="{H - 30}" r="5" fill="{col}"/><text x="{lx + 15}" y="{H - 26}" font-size="12" fill="{INK}">{esc(lab)}</text>'); lx += 30 + 6.4 * len(lab)
    o.append(f'<line x1="{lx}" y1="{H - 30}" x2="{lx + 22}" y2="{H - 30}" stroke="#257de0" stroke-width="2"/><text x="{lx + 28}" y="{H - 26}" font-size="12" fill="{INK}">best so far (numbered: see table)</text>')
    o.append(f'<text x="{x0 + pw / 2}" y="{H - 6}" font-size="11" text-anchor="middle" fill="{MUTED}">when the experiment finished (2026); hover a dot for the run</text>'
             f'<text transform="translate(12 {y0 + ph / 2}) rotate(-90)" font-size="11" text-anchor="middle" fill="{MUTED}">held-out CE after the anneal (lower is better)</text></svg></div>')
    return "".join(o)


def section(card, table, line_chart, chart_css=""):
    if not RESULTS.exists(): return card("info", "Paper-ready experiments", "<p>No results yet.</p>")
    R = json.loads(RESULTS.read_text()); A = analyse(R); f4 = lambda v: "&ndash;" if v is None else f"{v:.4f}"; lr = lambda v: f"{v:.2e}".replace("e-0", "e-")
    toc = []
    def sec(i, short, html):   # an anchor for the table of contents
        toc.append((i, short)); return f'<div id="pr-{i}" style="scroll-margin-top:56px">{html}</div>'
    out = [card("info", "What this tab is", "<p>Experiments on a baseline rebuilt to be trusted: the scaling ladder's current 275M MoE, with the known bugs of the earlier runs fixed and its "
        "learning rate tuned for models that are <b>decayed</b> at the end of training. Nothing in the Report tab uses this model, and numbers are not comparable across the two tabs.</p>")]
    out.append(sec(0, "The baseline", card("info", "The baseline", table(["", "earlier experiments (Report tab)", "paper-ready"], [
        ["architecture", "August ladder 275M: 10 layers, d_model 640, full attention at layers 4 and 9, KDA elsewhere", "current ladder 275M: 16 layers, d_model 544, full attention at layers 7 and 15, KDA elsewhere"],
        ["experts", "512, top-16, 1 shared", "512, top-16, 1 shared"], ["parameters", "same active budget (about 275M)", "280.0M active, 3.58B total"],
        ["token embeddings", "weight-decayed by mistake", "no weight decay"], ["KDA decay parameters", "rounded to bf16", "FP32"],
        ["load balancing", "per sequence (standard MoE)", "global: 524,288 tokens over all GPUs"], ["end of training", "constant LR, scored undecayed", "last 10% of training decays linearly to 0"],
        ["data, batch, optimizer", "Dolma 3.5 14T, 64 &times; 8,192 tokens, AdamW", "the same, in the same order"]]))))
    n = sum(1 for h in R["horizons"] for l in R["lrs"] if R["decay"][h].get(l, {}).get("end")); tot = sum(len(d) for d in R["decay"].values())
    body = ("<p><b>Goal:</b> with the architecture and the batch size fixed, find the best LR at several training lengths and extrapolate it to 130B.</p>"
            "<p><b>Setup:</b> standard MoE 512e, 5 LRs &times; 4 lengths (4B to 32B tokens; 4.8e-3 only at 4B and 8B). Every run holds its LR constant and decays it linearly to 0 over its last 10%. "
            "All scores are CE on the held-out tuning set.</p>")
    if n < tot: body += f"<p><b>In progress: {n} of {tot} decayed runs are finished.</b></p>"
    if "slope" in A:
        body += ("<ul><li><b>The best LR falls with training length:</b> " + ", ".join(f"{lr(v['best'][0])} at {h}B" for h, v in A["len"].items()) + ".</li>"
                 "<li><b>LR for 130B: 4.5e-4.</b> The extrapolation gives 3.5e-4 to 5.3e-4 depending on which lengths and which fit are used; anywhere in that range costs under 0.002 CE.</li>"
                 "<li><b>The LR must be judged after the decay:</b> before it, lower LRs look best (orange chart).</li>"
                 "<li>One run per setting, so run-to-run variation is not measured.</li></ul>")
    if A["len"]:
        xs = [math.log2(float(l)) for l in R["lrs"]]; S = []; S0 = []
        for h, v in A["len"].items():
            S.append({"name": f"{h}B tokens", "y": [round(1000 * (dict(v["pts"])[float(l)] - v["best"][1]), 2) if float(l) in dict(v["pts"]) else None for l in R["lrs"]], "color": SHADES[h]})
            pre = [(R["decay"][h].get(l, {}).get("start") or {}).get("val") for l in R["lrs"]]; lo = min(x for x in pre if x is not None)
            S0.append({"name": f"{h}B tokens", "y": [None if x is None else round(1000 * (x - lo), 2) for x in pre], "color": ORANGE[h]})
        body += line_chart(xs, S, title="AFTER the decay: cost of missing the best LR (held-out tuning set)", y_label="CE above the best LR (0.001 nats)", x_label="constant LR before the decay (log scale)", xlabels=R["lrs"], W=560, H=340, yfmt="{:.0f}")
        body += line_chart(xs, S0, title="BEFORE the decay, same runs (held-out tuning set)", y_label="CE above the best run (0.001 nats)", x_label="constant LR (log scale)", xlabels=R["lrs"], W=560, H=340, yfmt="{:.0f}")
    if "slope" in A:
        toks = [v["tok"] for v in A["len"].values()] + [TARGET]; best = {t: l for t, l in A["ok"]}
        body += line_chart([math.log(t) for t in toks], [{"name": "best LR, measured", "y": [1e4 * best[t] if t in best else None for t in toks], "color": "#257de0"},
                           {"name": f"fit, LR ~ tokens^{A['slope']:.2f}", "y": [1e4 * A["f"](t) for t in toks], "dashed": True, "color": "#666666"}],
                           title="Best LR against training length (after the decay, held-out tuning set)", y_label="LR (units of 1e-4, log scale)", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=560, H=340, yfmt="{:.0f}", logticks=[3, 4, 6, 8, 12, 16, 24])
    out.append(sec(1, "LR against training length", card("results", "1. Learning rate against training length", chart_css + body)))
    L = R.get("lb")
    if L and any(v[h]["end"] for v in L["weights"].values() for h in v):
        ws = sorted(L["weights"], key=float); g = lambda w, h, k, sp="val": (L["weights"][w][h].get(k) or {}).get(sp)
        base = {h: g("0.01", h, "end") for h in ("8", "16")}; z = g("0", "16", "end")
        body = (f"<p><b>Goal:</b> check the load-balancing weight of 0.01.</p><p><b>Setup:</b> standard MoE 512e at LR {L['lr']}, one run per weight, scored after the decay at 8B and 16B on the held-out tuning set.</p>"
                "<p><b>Result:</b> 0.01 is the best of the four weights at both lengths, and the weight matters little" + (f": no balancing loss at all costs {z - base['16']:.3f} at 16B" if z and base["16"] else "") + ". The recipe keeps 0.01.</p>")
        body += line_chart(list(range(len(ws))), [{"name": f"{h}B tokens", "y": [None if g(w, h, "end") is None else round(1000 * (g(w, h, "end") - base[h]), 2) for w in ws], "color": SHADES[h]} for h in ("8", "16")],
                           title="AFTER the decay: CE relative to weight 0.01 (held-out tuning set)", y_label="CE minus CE at 0.01 (0.001 nats)", x_label="load-balancing weight", xlabels=ws, W=560, H=320, yfmt="{:.0f}")
        out.append(sec(2, "Load-balancing weight", card("results", "2. Load-balancing weight", body)))
    B = R.get("baseline")
    if B and B["ce"]:
        done = str(B["steps"]) in B["ce"]
        body = (f"<p><b>Goal:</b> train the baseline for the full 130B tokens and check that its loss is what the short runs predict.</p><p><b>Setup:</b> standard MoE 512e, LR {B['lr']} (section 1), last 10% decayed to 0. "
                + ("" if done else "<b>In progress.</b> ") + "Held-out tuning set, after the decay.</p>")
        if done:
            A2 = analyse(R, "val"); pts = [(v["tok"], v["best"][1]) for v in A2["len"].values()]; a, b, c, f = floor_fit(pts); got = B["ce"][str(B["steps"])]["val"]; toks = [t for t, _ in pts] + [TARGET]
            body += (f"<p><b>Result: the loss extrapolates.</b> A power law with a floor fitted to the best losses at 4B to 32B predicts {f(TARGET):.3f} at 130B; the run measured <b>{got:.3f}</b>.</p>")
            body += line_chart([math.log(t) for t in toks], [{"name": "CE at the best LR (4B to 32B)", "y": [y for _, y in pts] + [None], "color": "#257de0"},
                               {"name": "fit with a floor, extended to 130B", "y": [f(t) for t in toks], "dashed": True, "color": "#666666"},
                               {"name": "130B baseline, measured", "y": [None] * 4 + [got], "color": "#f47230"}],
                               title="AFTER the decay: loss against training length (held-out tuning set)", y_label="held-out CE", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=560, H=340)
        out.append(sec(3, "130B baseline", card("results", "3. The 130B baseline", body)))
    for i, short, html in ((4, "Split training to 130B", split_card(card, table, line_chart, B)), (5, "Disjoint-training loop", loop_card(card, table, line_chart)), (6, "Group LR and the 130B disjoint run", sweep_card(card, table, line_chart))):
        if html: out.append(sec(i, short, html))
    out.insert(0, TIP_JS)
    nav = ('<nav style="position:sticky;top:0;z-index:6;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:10px 0;display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px">'
           '<b>Contents</b>' + "".join(f"""<a href="#pr-{i}" onclick="document.getElementById('pr-{i}').scrollIntoView({{behavior:'smooth',block:'start'}});return false">{f'{i}. ' if i else ''}{short}</a>""" for i, short in sorted(toc)) + "</nav>")
    return nav + "".join(out)


def split_card(card, table, line_chart, B):
    """Section 4: 4 sub-models trained apart from 10B to 130B (results/split.json, from `split.py --export`)."""
    if not SPLIT.exists(): return ""
    P = json.loads(SPLIT.read_text()); tok = lambda step: int(step) * 524288 / 1e9; v = lambda d: d["val"] if d else None
    joint = {int(k): x for k, x in P["joint"].items()}; jv = v(joint.get(P["end"])); V0 = next(iter(P["variants"].values())); Lg = {r["label"]: r for r in P.get("long", [])}; W = P.get("whole", {})
    best = lambda r: min([x for x in (v(r["dec_sub"]), v(r["dec_joint"])) if x is not None], default=None) if r else None
    lg = lambda key: best(next((r for lab, r in Lg.items() if all(k in lab for k in key)), None))
    body = (f"<p><b>Goal:</b> train the model as {P['k']} sub-models that never see each other from 10B to 130B tokens, merge them, and measure how far the merged model is behind joint training.</p>"
            f"<p><b>Setup:</b> mixed-pool EMO 512e, joint to 10B. Then each sub-model gets a random {512 // P['k']} of the 512 experts in every MoE layer plus a copy of everything else, and trains on its own quarter of the data. "
            "Merging puts the experts back and averages the rest; <b>never synced</b> means the sub-models are merged once, at 117B (their earlier points on the curve are copies merged only to be scored). The LR decays over the last 10% (117B to 130B). Held-out tuning set.</p>")
    if jv:
        body += ("<ul><li><b>Every variant ends 0.05 to 0.07 behind joint EMO.</b> Sub-model LR, re-drawing the partition, and sharing some layers each move the result by about 0.01.</li>"
                 "<li><b>Decay after merging.</b> Decaying the sub-models separately and merging afterwards is far worse.</li>"
                 "<li><b>Best:</b> 8 of 15 layers shared and a merge every 10B.</li></ul>")
        blue, grey = "#257de0", "#98a2b3"
        rows = [("all layers split, never synced; sub-models decay separately", v(V0["split_decay"]), grey), ("all layers split, never synced (decay after merging, as all below)", v(V0["merged_decay"]), blue)]
        rows += [(f"first MoE layer shared, never synced", v(w["merged_decay"]), blue) for w in W.values() if w["layers"] == "1"]
        rows += [("all layers split, never synced, sub-model LR 1e-3 (as all below)", lg(("all layers split", "fixed")), blue), ("all layers split, merged and re-partitioned every 10B", lg(("all layers split", "re-partitioned")), blue),
                 ("5 of 15 layers shared, never synced", lg(("1,4,7,10,13", "never")), blue), ("8 of 15 layers shared, never synced", lg(("1,3,5,7", "never")), blue),
                 ("8 of 15 layers shared, merged every 10B", lg(("1,3,5,7", "re-partitioned")), blue)]
        body += hbar(rows, jv, "joint EMO", "AFTER the decay, at 130B: merged model against joint EMO (held-out tuning set)", "held-out CE (lower is better); in brackets: behind joint EMO", W=900, label_w=360)
        xs = sorted({int(m) for r in Lg.values() for m in r["curve"]} | {P["split_step"], P["end"]}); fx = {int(m): v(c["merged"]) for m, c in V0.get("curve", {}).items()}
        S = [{"name": "joint EMO", "y": [v(joint.get(m)) for m in xs], "color": "#f47230", "gap": True},
             {"name": "all layers split, never synced, LR 4.5e-4", "y": [{**fx, P["split_step"]: v(joint.get(P["split_step"])), P["end"]: v(V0["merged_decay"])}.get(m) for m in xs], "color": "#98a2b3", "gap": True}]
        for key, name, col in ((("all layers split", "fixed"), "all layers split, never synced, LR 1e-3", "#257de0"), (("1,3,5,7", "never"), "8 layers shared, never synced", "#7b61c9"), (("1,3,5,7", "re-partitioned"), "8 layers shared, merged every 10B", "#00b894")):
            r = next((r for lab, r in Lg.items() if all(k in lab for k in key)), None)
            if r: S.append({"name": name, "y": [{**{int(m): v(c) for m, c in r["curve"].items()}, P["split_step"]: v(joint.get(P["split_step"])), P["end"]: best(r)}.get(m) for m in xs], "color": col, "gap": True})
        body += line_chart([tok(m) for m in xs], S, title="Merged model through training: BEFORE the decay up to 117B, AFTER it at 130B (held-out tuning set)", y_label="held-out CE", x_label="tokens trained, all sub-models together (B)",
                           xlabels=[f"{tok(m):.0f}" for m in xs], W=760, H=400)
        body += "<p style='font-size:12px;color:#666'>Before the decay, runs at LR 1e-3 score about 0.03 higher than runs at 4.5e-4 of the same quality, so compare lines at 130B.</p>"
    return card("results", "4. Split training to 130B", body)


def loop_card(card, table, line_chart):
    """Section 5: the disjoint-training research loop (results/disjoint.json, from `disjoint.py --export`; the log is DISJOINT_LOOP.md)."""
    import datetime as dt
    f = RESULTS.parent / "disjoint.json"
    if not f.exists(): return ""
    P = json.loads(f.read_text()); X = {x["tag"]: x for x in P["exps"]}; J = P["joint"]; v = lambda d: d["val"] if d else None; end = lambda t: v(X.get(t, {}).get("end")); jv = v(J["end"]); b256 = end("joint_bs256_lr9e-4")
    L = "lsgd16m0.5o0.5_{}no_emo_lr9e-4"; blue, orange, grey = "#257de0", "#f47230", "#98a2b3"
    body = ("<p><b>Goal:</b> find a way to train the model as 4 groups on partitioned data such that the merged model is as good as joint training.</p>"
            "<p><b>Setup:</b> mixed-pool EMO 512e, joint to 10B tokens. From 10B to 20B, 4 groups each train on their own quarter of the data. At 20B they are merged and the merged model is annealed to 22.2B. "
            "Every number is the held-out tuning-set CE of the merged model <b>after the anneal</b>.</p>"
            f"<ul><li><b>Best disjoint run: {end(L.format('w3_')):.4f}</b>, against {jv:.4f} for the joint baseline. It shares 10 of the 15 MoE layers between the groups and syncs them every 16 steps.</li>"
            "<li><b>The result depends on how many experts are private to one group:</b> level with the baseline at about half, 0.035 behind when all are private.</li>"
            f"<li><b>The baseline is probably under-tuned for this length:</b> its LR (4.5e-4) was chosen for 130B. A joint run at LR 9e-4 (and batch 256) reaches {b256:.4f}; against that, the best disjoint run is {end(L.format('w3_')) - b256:.3f} behind.</li></ul>")
    # the timeline: every finished experiment
    K = {"split": ("split", "disjoint, partitioned data", blue), "more": ("more", "disjoint, more data than joint", orange), "ref": ("ref", "control: joint, synced every step, or nothing private", grey)}
    kind = lambda x: K["ref"] if x["tag"].startswith(("joint_", "probe_joint")) or x["tag"] == "noop" or x.get("docgrp") or (x.get("grp") and not x.get("lsgd")) or x["tag"].startswith("soup") else K["more"] if (x.get("more") or 1) > 1 else K["split"]
    pts = sorted(({"t": dt.datetime.fromisoformat(x["t"].replace("Z", "+00:00")), "v": v(x["end"]), "kind": kind(x), "name": x["tag"], "tip": x["note"]} for x in P["exps"] if x["end"] and x.get("t") and not x.get("b1")), key=lambda p: p["t"])
    # each record run's full recipe: (private experts, routing in the groups, sync, group LR, other)
    cfg = {"m_s2_lr2.25e-4": ("100% (all 15 layers cut)", "EMO pools", "never (one merge at 20B)", "2.25e-4", "at the merge, shared weights move 2x the averaged update (sub-models reused from section 4)"),
           "no_mix": ("100% (all 15 layers cut)", "EMO pools, without the 20% random pools", "never (one merge at 20B)", "4.5e-4", ""),
           "w3_r4_no_emo_lr9e-4": ("33% (5 layers cut)", "standard top-k", "every 2.5B tokens (4 merges)", "9e-4", ""),
           "no_emo": ("100% (all 15 layers cut)", "standard top-k", "never (one merge at 20B)", "4.5e-4", ""), "w2_r4": ("47% (7 layers cut)", "EMO pools", "every 2.5B tokens (4 merges)", "4.5e-4", ""),
           "w2_r4_no_emo": ("47% (7 layers cut)", "standard top-k", "every 2.5B tokens (4 merges)", "4.5e-4", ""), "w3_r4_no_emo": ("33% (5 layers cut)", "standard top-k", "every 2.5B tokens (4 merges)", "4.5e-4", ""),
           "lsgd16_w3_no_emo": ("33% (5 layers cut)", "standard top-k", "every 16 steps", "4.5e-4", ""), "lsgd16_w3_no_emo_lr9e-4": ("33% (5 layers cut)", "standard top-k", "every 16 steps", "9e-4", ""),
           "lsgd16_w3_no_emo_lr1.8e-3": ("33% (5 layers cut)", "standard top-k", "every 16 steps", "1.8e-3", ""), "lsgd16m0.5_w3_no_emo_lr9e-4": ("33% (5 layers cut)", "standard top-k", "every 16 steps", "9e-4", "slow momentum 0.5 across syncs"),
           L.format("w3_"): ("33% (5 layers cut)", "standard top-k", "every 16 steps", "9e-4", "slow momentum 0.5, on shared weights only")}
    marks = {}; bestv = 9
    for i, p in enumerate(pts):
        if p["kind"][0] == "split" and p["v"] < bestv: bestv = p["v"]; marks[i] = len(marks) + 1
    if pts:
        ctl = [("soup", "A", ("0%: nothing cut, 4 full copies", "EMO pools", "never (one merge at 20B)", "4.5e-4", "")), ("soup_r4", "B", ("0%: nothing cut, 4 full copies", "EMO pools", "every 2.5B tokens (4 merges)", "4.5e-4", "")),
               ("soup_r4_no_emo", "C", ("0%: nothing cut, 4 full copies", "standard top-k", "every 2.5B tokens (4 merges)", "4.5e-4", "")),
               ("joint_bs256", "D", ("0%: nothing cut", "EMO pools", "every step (= joint training at batch 256)", "4.5e-4", "")), ("joint_bs256_lr9e-4", "E", ("0%: nothing cut", "EMO pools", "every step (= joint training at batch 256)", "9e-4", ""))]
        letters = {}   # the nothing-cut controls stay plain grey dots (hover names them)
        body += timeline(pts, [(jv, "joint baseline"), (b256, "joint, LR 9e-4, batch 256")], marks, f"All {len(pts)} experiments in the order they finished: CE AFTER the anneal (held-out tuning set)", letters=letters)
        body += "<p style='font-size:12px;color:#666'>Triangles at the top are runs above 2.40. Orange runs give each group more data than its quarter, so they are not counted as a best.</p>"
        rows = []; prev = None
        for i, k in marks.items():
            c = cfg.get(pts[i]["name"]); cells = [pts[i]["name"]] if c is None else [x or "&ndash;" if prev is None or x == prev[j] else f"<b style='background:#dbeafe;padding:1px 4px;border-radius:3px'>{x or 'none (dropped)'}</b>" for j, x in enumerate(c)]
            rows.append([str(k), f"{pts[i]['v']:.4f}"] + cells); prev = c or prev
        body += ("<p><b>The numbered runs: the full recipe of each new best.</b> A highlighted cell is what changed from the best before it; a change is carried forward only if the later rows still show it. "
                 "In the 10B to 20B phase each group takes 4,769 steps, so a sync every 16 steps is about 300 syncs.</p>" + table(["#", "CE after the anneal", "experts private to one group", "routing inside the groups", "groups synced", "LR in the groups", "other"], rows))
    # how much can be private
    lay = [(33.3, L.format("w3_")), (46.7, L.format("w2_")), (50.0, L.format("sh256_")), (66.7, L.format("w3inv_")), (75.0, L.format("sh128_")), (100.0, L.format(""))]; lay = [r for r in lay if end(r[1]) is not None]; xs = [x for x, _ in lay]
    body += line_chart(xs, [{"name": "disjoint, sync every 16 steps", "y": [end(t) for _, t in lay], "color": blue}, {"name": "joint baseline", "y": [jv] * len(xs), "const": True, "dashed": True, "color": "#667085"},
                            {"name": "joint, LR 9e-4, batch 256", "y": [b256] * len(xs), "const": True, "dashed": True, "color": "#98a2b3"}],
                       title="Recipe of #12, only the private share changed (33% is #12): CE AFTER the anneal", y_label="held-out CE", x_label="experts private to one group", yfmt="{:.2f}", xlabels=["" if abs(x - 50) < 1 else f"{x:.0f}%" for x in xs], W=520, H=320)
    sy = [("1", "grp256_w3_no_emo_lr9e-4"), ("16", L.format("w3_")), ("128", "lsgd128m0.5o0.5_w3_no_emo_lr9e-4"), ("1,024", "lsgd1024m0.5o0.5_w3_no_emo_lr9e-4"), ("never", "w3_r4_no_emo")]
    body += line_chart(list(range(len(sy))), [{"name": "disjoint, 10 of 15 layers shared", "y": [end(t) for _, t in sy], "color": blue}, {"name": "joint baseline", "y": [jv] * len(sy), "const": True, "dashed": True, "color": "#667085"}],
                       title="Recipe of #12, only the sync interval changed (16 is #12): CE AFTER the anneal", y_label="held-out CE", x_label="steps between syncs", yfmt="{:.2f}", xlabels=[a for a, _ in sy], W=520, H=320)
    body += ("<p style='font-size:12px;color:#666'>Both charts: held-out tuning set. In the sync chart, 16, 128 and 1,024 are #12's recipe; 1 step is a single batch-256 model with the same private experts (LR 9e-4, no momentum needed); "
             "never is #6 (4 merges, LR 4.5e-4, no momentum).</p>")
    body += ("<p><b>Did not help:</b> a fresh optimizer or a new warm-up after the split, other sub-model batch sizes, freezing the trunk or the experts, scaling the merged update, keeping EMO routing inside the groups (0.020 worse), "
             "letting documents choose their group, building the model as 4 groups from step 0, and re-dealing the private experts during training.</p>")
    return card("results", "5. Disjoint-training research loop", body)


def sweep_card(card, table, line_chart):
    """Section 6: the group-LR sweep of one fixed disjoint recipe at three lengths, and the 130B run at the extrapolated LR (results/disjoint.json, rows with b1)."""
    f = RESULTS.parent / "disjoint.json"
    if not f.exists() or not SPLIT.exists(): return ""
    P = json.loads(f.read_text()); S = json.loads(SPLIT.read_text()); v = lambda d: d["val"] if d else None; tok = lambda step: int(step) * 524288 / 1e9
    sw = sorted((x for x in P["exps"] if x["tag"].startswith("sw477_w2_lr") and x.get("mids")), key=lambda x: float(x["lr"])); big = next((x for x in P["exps"] if x["tag"].startswith("sw477_w2_lr") and not x.get("mids") and x.get("b1")), None)
    if not sw: return ""
    lr = lambda x: f"{x:.1e}".replace("e-0", "e-")
    M = sorted(sw[0]["mids"]) + [sw[0]["b1"]]; ce = lambda x, m: v(x["end"]) if m == x["b1"] else v(x["budgets"].get(str(m), {}).get("end")); JM = sorted(int(k) for k in S["lrs"]["joint"]); jref = {m: v(S["lrs"]["joint"][str(j)]["end"]) for m, j in zip(M, JM)}
    fit = {m: vertex([(float(x["lr"]), ce(x, m)) for x in sw if ce(x, m) is not None]) for m in M}; ok = [(tok(round(m / 0.9)), fit[m][0]) for m in M if fit[m][2]]
    body = ("<p><b>Goal:</b> for one fixed disjoint recipe, find the best LR of the groups at several training lengths, extrapolate it to 130B, and run 130B at that LR.</p>"
            "<p><b>Setup:</b> mixed-pool EMO 512e, joint to 10B. Then 4 groups on partitioned data with 47% of the experts private to one group (7 of 15 MoE layers cut), standard top-k routing inside the groups, "
            "a sync every 1B tokens (477 steps), slow momentum 0.5 on the shared weights. Each run is merged at 20B, 30B and 50B and annealed from LR 4.5e-4 over a further 10% (to 22B, 33B, 56B). "
            "All scores are held-out tuning-set CE of the merged model.</p>")
    if len(ok) == len(M):
        sl, pr = line(ok); gaps = [(tok(round(m / 0.9)), fit[m][1] - jref[m]) for m in M]; jv = v(S["joint"].get(str(S["end"]))); bv = v(big["end"]) if big and big["end"] else None
        body += ("<ul><li><b>The best group LR rises with training length:</b> " + ", ".join(f"{lr(fit[m][0])} at {tok(round(m / 0.9)):.0f}B" for m in M) + f". A line in log-log gives <b>{lr(pr(TARGET))} at 130B</b> (above every LR tested). Joint training goes the other way (section 1).</li>"
                 "<li><b>At the best LR the merged model is " + ", ".join(f"{g:.3f}" for _, g in gaps) + " behind joint training</b> at the three lengths (joint at LR 4.5e-4, annealed at the same length).</li>"
                 + (f"<li><b>130B run at group LR {big['lr']}: {bv:.4f}, {bv - jv:.3f} behind joint EMO ({jv:.4f}).</b> The best split run of section 4 was {_best_long(S):.4f}.</li>" if bv and jv else "<li>The 130B run is in progress.</li>") + "</ul>")
        xs = [math.log2(float(x["lr"])) for x in sw]; sh = ["#84b9f3", "#338ced", "#0e3d7e"]; og = ["#f9c49f", "#f59a5c", "#8f3d0c"]; pre = lambda x, m: v(x["pre"]) if m == x["b1"] else v(x["budgets"].get(str(m), {}).get("pre"))
        body += line_chart(xs, [{"name": f"{tok(round(m / 0.9)):.0f}B tokens", "y": [None if ce(x, m) is None else round(1000 * (ce(x, m) - fit[m][1]), 2) for x in sw], "color": c} for m, c in zip(M, sh)],
                           title="AFTER the anneal: cost of missing the best group LR (held-out tuning set)", y_label="CE above the best LR (0.001 nats)", x_label="LR in the groups (log scale)", xlabels=[x["lr"] for x in sw], W=560, H=340, yfmt="{:.0f}")
        body += line_chart(xs, [{"name": f"merged at {tok(m):.0f}B", "y": [None if pre(x, m) is None else round(1000 * (pre(x, m) - min(pre(y, m) for y in sw if pre(y, m) is not None)), 2) for x in sw], "color": c} for m, c in zip(M, og)],
                           title="BEFORE the anneal, same runs (held-out tuning set)", y_label="CE above the best run (0.001 nats)", x_label="LR in the groups (log scale)", xlabels=[x["lr"] for x in sw], W=560, H=340, yfmt="{:.0f}")
        toks = [t for t, _ in ok] + [TARGET]
        body += line_chart([math.log(t) for t in toks], [{"name": "best group LR, measured", "y": [1e4 * l for _, l in ok] + [None], "color": "#257de0"}, {"name": f"fit, LR ~ tokens^{sl:.2f}", "y": [1e4 * pr(t) for t in toks], "dashed": True, "color": "#666666"}]
                           + ([{"name": "LR used for the 130B run", "y": [None] * len(ok) + [1e4 * float(big["lr"])], "color": "#f47230"}] if big else []),
                           title="Best group LR against training length (after the anneal, held-out tuning set)", y_label="LR (units of 1e-4, log scale)", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=560, H=340, yfmt="{:.0f}", logticks=[6, 8, 12, 16, 24])
        if bv and jv:
            gx = gaps + [(TARGET, bv - jv)]
            body += line_chart([math.log(t) for t, _ in gx], [{"name": "best group LR of the sweep", "y": [round(1000 * g, 1) for _, g in gaps] + [None], "color": "#257de0"}, {"name": f"130B run (group LR {big['lr']})", "y": [None] * len(gaps) + [round(1000 * (bv - jv), 1)], "color": "#f47230"}],
                               title="AFTER the anneal: merged model behind joint training (held-out tuning set)", y_label="CE behind joint (0.001 nats)", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t, _ in gx], W=560, H=340, yfmt="{:.0f}")
            jx = sorted(int(k) for k in S["joint"]); jy = {m: v(S["joint"][str(m)]) for m in jx}; dy = dict(zip(jx, [jy[jx[0]]] + [BIG_CURVE.get(i) for i in range(1, len(jx) - 2)] + [v(big["pre"]), bv]))
            body += line_chart([tok(m) for m in jx], [{"name": "joint EMO, LR 4.5e-4", "y": [jy[m] for m in jx], "color": "#f47230", "gap": True}, {"name": f"disjoint (merged model), group LR {big['lr']}", "y": [dy[m] for m in jx], "color": "#257de0", "gap": True}],
                               title="The 130B run: BEFORE the anneal up to 117B, AFTER it at 130B (held-out tuning set)", y_label="held-out CE", x_label="tokens trained (B)", xlabels=[f"{tok(m):.0f}" for m in jx], W=760, H=380)
            body += "<p style='font-size:12px;color:#666'>Before the anneal a higher LR scores worse than it will after it, and the groups run at almost 4 times the joint LR: compare the two lines at 130B. One run per setting.</p>"
    return card("results", "6. Group LR against training length, and the 130B disjoint run", body)


BIG_CURVE = {1: 2.4446, 2: 2.4055, 3: 2.3627, 4: 2.3386, 5: 2.3168}   # the 130B run's merged model before the anneal at 20B, 30B, 50B, 70B, 100B (its in-run scores; the export keeps only 117B and 130B)


def _best_long(S):
    v = lambda d: d["val"] if d else None
    return min(x for r in S.get("long", []) for x in (v(r["dec_sub"]), v(r["dec_joint"])) if x is not None)


if __name__ == "__main__":
    R = json.loads(RESULTS.read_text())
    for sp in ("val", "report"):
        A = analyse(R, sp); print("==", sp)
        for h, v in A["len"].items(): print(f"{h:>3}B", " ".join(f"{l:g}:{c:.4f}" for l, c in v["pts"]), "| best LR %.3g CE %.4f bracketed=%s curvature=%s" % v["best"])
        if "slope" in A:
            print(f"LR ~ tokens^{A['slope']:.3f}; 130B: {A['pred']:.3g}; residuals {['%+.1f%%' % (100 * r) for r in A['resid']]}")
            if "holdout" in A: print("first three lengths: slope %.3f predicts %.3g at the last length, measured %.3g; 130B: %.3g" % A["holdout"])
