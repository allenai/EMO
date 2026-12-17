#!/usr/bin/env python3
"""The "Paper-ready" tab of the Disjoint Training Report (built by scripts/olmoe3_routing/build_report.py) and the LR-sweep analysis behind it.

Reads scripts/paper_ready/results/lr_sweep.json (written by `lr_sweep.py --export`), so it needs neither weka nor Beaker.
  python3 scripts/paper_ready/report_section.py      # print the analysis
"""
import json, math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results/lr_sweep.json"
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


def section(card, table, line_chart, chart_css=""):
    if not RESULTS.exists(): return card("info", "Paper-ready experiments", "<p>No results yet.</p>")
    R = json.loads(RESULTS.read_text()); A = analyse(R); f4 = lambda v: "&ndash;" if v is None else f"{v:.4f}"; lr = lambda v: f"{v:.2e}".replace("e-0", "e-")
    out = [card("info", "What this tab is", "<p>Experiments on a baseline rebuilt to be trusted: the scaling ladder's current 275M MoE, with the known bugs of the earlier runs fixed and its "
        "learning rate tuned for models that are <b>decayed</b> at the end of training. Nothing in the Report tab uses this model, and numbers are not comparable across the two tabs.</p>")]
    out.append(card("info", "The baseline", table(["", "earlier experiments (Report tab)", "paper-ready"], [
        ["architecture", "August ladder 275M: 10 layers, d_model 640, full attention at layers 4 and 9, KDA elsewhere", "current ladder 275M: 16 layers, d_model 544, full attention at layers 7 and 15, KDA elsewhere"],
        ["experts", "512, top-16, 1 shared", "512, top-16, 1 shared"], ["parameters", "same active budget (about 275M)", "280.0M active, 3.58B total"],
        ["token embeddings", "weight-decayed by mistake", "no weight decay"], ["KDA decay parameters", "rounded to bf16", "FP32"],
        ["load balancing", "per sequence (standard MoE)", "global: 524,288 tokens over all GPUs"], ["end of training", "constant LR, scored undecayed", "last 10% of training decays linearly to 0"],
        ["data, batch, optimizer", "Dolma 3.5 14T, 64 &times; 8,192 tokens, AdamW", "the same, in the same order"]])))
    n = sum(1 for h in R["horizons"] for l in R["lrs"] if R["decay"][h].get(l, {}).get("end")); tot = sum(len(d) for d in R["decay"].values())
    body = ("<p><b>Question:</b> which constant LR gives the best model after its decay, how does that LR move with training length, and is the trend clean enough to read off the LR of a 130B run "
            "without sweeping at 130B?</p><p>Standard MoE 512e. One constant-LR trunk per LR; from each, a 10% linear decay to 0 ending at 4B, 8B, 16B and 32B tokens (4.8e-3: 4B and 8B only). Every length is a complete run of its own: "
            "the decay is the last 10% of that length. Scored by mean CE on 8,000 held-out 8,192-token instances used only for tuning; a disjoint set of the same size is kept for reporting.</p>")
    if n < tot: body += f"<p><b>In progress: {n} of {tot} decayed runs are finished.</b></p>"
    for p in R.get("takes", []): body += f"<p>{p}</p>"
    if A["len"]:
        xs = [math.log2(float(l)) for l in R["lrs"]]; S = []
        for h, v in A["len"].items(): S.append({"name": f"{h}B tokens", "y": [round(1000 * (dict(v["pts"])[float(l)] - v["best"][1]), 2) if float(l) in dict(v["pts"]) else None for l in R["lrs"]], "color": SHADES[h]})
        body += line_chart(xs, S, title="Cost of missing the best LR, after decay", y_label="CE above the best LR (0.001 nats)", x_label="constant LR before the decay (log scale)", xlabels=R["lrs"], W=620, H=340, yfmt="{:.0f}")
    if "slope" in A:
        toks = [v["tok"] for v in A["len"].values()] + [TARGET]; best = {t: l for t, l in A["ok"]}
        body += line_chart([math.log(t) for t in toks], [{"name": "best decayed LR", "y": [1e4 * best[t] if t in best else None for t in toks], "color": "#257de0"},
                           {"name": f"fit, LR ~ tokens^{A['slope']:.2f}", "y": [1e4 * A["f"](t) for t in toks], "dashed": True, "color": "#666666"}],
                           title="Best LR against training length", y_label="LR (units of 1e-4, log scale)", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=620, H=340, yfmt="{:.0f}", logticks=[3, 4, 6, 8, 12, 16, 24])
    rows = []
    for h in R["horizons"]:
        v = A["len"].get(h); b = v["best"] if v else None
        rows.append([f"{h}B", *[f4((R["decay"][h].get(l, {}).get("end") or {}).get("val")) for l in R["lrs"]], "&ndash;" if not b else lr(b[0]) if b[2] else f"at the edge ({lr(b[0])})", f4(b[1]) if b else "&ndash;"])
    body += "<h4>After the decay (held-out CE, tuning set)</h4>" + table(["length", *[f"LR {l}" for l in R["lrs"]], "best LR (quadratic)", "CE there"], rows)
    body += "<h4>Just before the decay, same runs</h4>" + table(["length", *[f"LR {l}" for l in R["lrs"]]], [[f"{h}B", *[f4((R["decay"][h].get(l, {}).get("start") or {}).get("val")) for l in R["lrs"]]] for h in R["horizons"]])
    body += "<h4>After the decay, reporting set</h4>" + table(["length", *[f"LR {l}" for l in R["lrs"]]], [[f"{h}B", *[f4((R["decay"][h].get(l, {}).get("end") or {}).get("report")) for l in R["lrs"]]] for h in R["horizons"]])
    out.append(card("results", "1. Learning rate against training length", chart_css + body))
    return "".join(out)


if __name__ == "__main__":
    R = json.loads(RESULTS.read_text())
    for sp in ("val", "report"):
        A = analyse(R, sp); print("==", sp)
        for h, v in A["len"].items(): print(f"{h:>3}B", " ".join(f"{l:g}:{c:.4f}" for l, c in v["pts"]), "| best LR %.3g CE %.4f bracketed=%s curvature=%s" % v["best"])
        if "slope" in A:
            print(f"LR ~ tokens^{A['slope']:.3f}; 130B: {A['pred']:.3g}; residuals {['%+.1f%%' % (100 * r) for r in A['resid']]}")
            if "holdout" in A: print("first three lengths: slope %.3f predicts %.3g at the last length, measured %.3g; 130B: %.3g" % A["holdout"])
