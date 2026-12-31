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
            "All scores are CE on held-out data: the <b>tuning set</b> decides, the <b>reporting set</b> is a second held-out set with a different source mix (scores about 0.05 lower, so compare within one set only).</p>")
    if n < tot: body += f"<p><b>In progress: {n} of {tot} decayed runs are finished.</b></p>"
    if "slope" in A:
        body += ("<ul><li><b>The best LR falls with training length:</b> " + ", ".join(f"{lr(v['best'][0])} at {h}B" for h, v in A["len"].items()) + ".</li>"
                 f"<li><b>LR for 130B: 4.5e-4.</b> The extrapolation gives 3.5e-4 to 5.3e-4 depending on which lengths and which fit are used; anywhere in that range costs under 0.002 CE.</li>"
                 "<li><b>The LR must be judged after the decay:</b> before it, low LRs look best (panels below); after it, the ranking changes.</li>"
                 "<li>One run per setting, so run-to-run variation is not measured.</li></ul>")
    if A["len"]:
        xs = [math.log2(float(l)) for l in R["lrs"]]; S = []
        for h, v in A["len"].items(): S.append({"name": f"{h}B tokens", "y": [round(1000 * (dict(v["pts"])[float(l)] - v["best"][1]), 2) if float(l) in dict(v["pts"]) else None for l in R["lrs"]], "color": SHADES[h]})
        body += line_chart(xs, S, title="Cost of missing the best LR (after decay, held-out tuning set)", y_label="CE above the best LR (0.001 nats)", x_label="constant LR before the decay (log scale)", xlabels=R["lrs"], W=620, H=340, yfmt="{:.0f}")
    if "slope" in A:
        toks = [v["tok"] for v in A["len"].values()] + [TARGET]; best = {t: l for t, l in A["ok"]}
        body += line_chart([math.log(t) for t in toks], [{"name": "best LR, measured", "y": [1e4 * best[t] if t in best else None for t in toks], "color": "#257de0"},
                           {"name": f"fit, LR ~ tokens^{A['slope']:.2f}", "y": [1e4 * A["f"](t) for t in toks], "dashed": True, "color": "#666666"}],
                           title="Best LR against training length (after decay, held-out tuning set)", y_label="LR (units of 1e-4, log scale)", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=620, H=340, yfmt="{:.0f}", logticks=[3, 4, 6, 8, 12, 16, 24])
    body += "<h4>Every run, before and after its decay (held-out CE; hover for the numbers)</h4>"
    for h in R["horizons"]:
        g = lambda k, sp: [(R["decay"][h].get(l, {}).get(k) or {}).get(sp) for l in R["lrs"]]
        body += line_chart(xs, [{"name": "before decay, tuning set", "y": g("start", "val"), "dashed": True, "color": "#84b9f3"}, {"name": "after decay, tuning set", "y": g("end", "val"), "color": "#1b64be"},
                                {"name": "after decay, reporting set", "y": g("end", "report"), "color": "#f47230"}],
                           title=f"{h}B tokens", y_label="held-out CE", x_label="constant LR before the decay (log scale)", xlabels=R["lrs"], W=330, H=300, yfmt="{:.2f}")
    out.append(sec(1, "LR against training length", card("results", "1. Learning rate against training length", chart_css + body)))
    L = R.get("lb")
    if L and any(v[h]["end"] for v in L["weights"].values() for h in v):
        ws = sorted(L["weights"], key=float); g = lambda w, h, k, sp="val": (L["weights"][w][h].get(k) or {}).get(sp)
        body = (f"<p><b>Question:</b> is the load-balancing weight of 0.01 right for this model, and what does balancing buy?</p><p>Standard MoE 512e at LR {L['lr']}, trained from scratch with each weight "
                "(global balancing throughout; weight 0 = no balancing loss), decayed and scored at 8B and 16B exactly as in section 1.</p>")
        for p in R.get("lb_takes", []): body += f"<p>{p}</p>"
        base = {h: g("0.01", h, "end") for h in ("8", "16")}
        body += line_chart(list(range(len(ws))), [{"name": f"{h}B tokens", "y": [None if g(w, h, "end") is None else round(1000 * (g(w, h, "end") - base[h]), 2) for w in ws], "color": SHADES[h]} for h in ("8", "16")],
                           title="Held-out CE after decay, relative to weight 0.01", y_label="CE minus CE at 0.01 (0.001 nats)", x_label="load-balancing weight", xlabels=ws, W=620, H=320, yfmt="{:.0f}")
        body += table(["weight", "8B, after decay", "16B, after decay", "8B, before decay", "16B, before decay", "16B after decay, reporting set"],
                      [[w + (" (recipe)" if w == "0.01" else ""), f4(g(w, "8", "end")), f4(g(w, "16", "end")), f4(g(w, "8", "start")), f4(g(w, "16", "start")), f4(g(w, "16", "end", "report"))] for w in ws])
        out.append(sec(2, "Load-balancing weight", card("results", "2. Load-balancing weight", body)))
    B = R.get("baseline")
    if B and B["ce"]:
        done = str(B["steps"]) in B["ce"]
        body = (f"<p>Standard MoE 512e, LR {B['lr']} (section 1), 130B tokens, last 10% decayed to 0. " + ("Finished." if done else "<b>In progress</b>: every score so far is before the decay, which starts at 117B.") + "</p>"
                + table(["tokens", "held-out CE, tuning set", "reporting set"], [[f"{int(k) * 524288 / 1e9:.0f}B" + (" (end, decayed)" if int(k) == B["steps"] else ""), f4(v["val"]), f4(v["report"])] for k, v in B["ce"].items()]))
        if done:
            F = {}
            for sp in ("val", "report"):
                A2 = analyse(R, sp); pts = [(v["tok"], v["best"][1]) for v in A2["len"].values()]; a, b, c, f = floor_fit(pts); a3, b3, c3, f3 = floor_fit(pts[:3])
                F[sp] = dict(pts=pts, a=a, c=c, f=f, f3=f3, got=B["ce"][str(B["steps"])][sp], line=line([(t, math.exp(y)) for t, y in pts[-2:]])[1])
            v = F["val"]; toks = [t for t, _ in v["pts"]] + [TARGET]
            body += ("<h4>Does the 130B loss match what the short runs predict?</h4><p>The loss at the best LR of each length (the minimum of the parabola in section 1) falls by 0.118, 0.098 and 0.077 per doubling of the "
                     f"training length: the gain per doubling shrinks, so a straight line in log tokens overshoots. A power law with a floor, CE = a + b &middot; tokens<sup>&minus;c</sup>, fits the four lengths (floor a = {v['a']:.2f}, "
                     f"c = {v['c']:.2f}; three parameters for four points, so the fit itself proves little) and predicts <b>{v['f'](TARGET):.3f}</b> at 130B on the tuning set. The run measured <b>{v['got']:.3f}</b>, "
                     f"{abs(v['got'] - v['f'](TARGET)):.3f} {'better' if v['got'] < v['f'](TARGET) else 'worse'} than predicted; on the reporting set {F['report']['f'](TARGET):.3f} predicted, {F['report']['got']:.3f} measured. "
                     f"As a check of the method, the same fit on the first three lengths predicts {v['f3'](v['pts'][3][0]):.3f} at 32B against {v['pts'][3][1]:.3f} measured. So the loss extrapolates to within about 0.01 over a 4x "
                     "longer run, with errors in both directions; the 130B run used an extrapolated LR, so its loss is an upper bound on the loss at the best 130B LR.</p>")
            body += line_chart([math.log(t) for t in toks], [{"name": "CE at the best LR (4B to 32B)", "y": [y for _, y in v["pts"]] + [None], "color": "#257de0"},
                               {"name": "fit with a floor, extended to 130B", "y": [v["f"](t) for t in toks], "dashed": True, "color": "#666666"},
                               {"name": "130B baseline, measured", "y": [None] * 4 + [v["got"]], "color": "#f47230"}],
                               title="Loss at the best LR against training length (tuning set)", y_label="held-out CE after decay", x_label="tokens trained (log scale)", xlabels=[f"{t:.0f}B" for t in toks], W=620, H=340)
            rows = [[f"{t:.0f}B", f4(y), f4(v["f"](t)), f4(yr), f4(F["report"]["f"](t))] for (t, y), (_, yr) in zip(v["pts"], F["report"]["pts"])]
            rows.append(["130B (LR 4.5e-4)", f4(v["got"]), f4(v["f"](TARGET)), f4(F["report"]["got"]), f4(F["report"]["f"](TARGET))])
            rows.append(["130B, straight line through 16B and 32B", "", f4(math.log(v["line"](TARGET))), "", f4(math.log(F["report"]["line"](TARGET)))])
            body += table(["length", "tuning set: CE at the best LR", "fit", "reporting set: CE at the best LR", "fit"], rows)
        out.append(sec(3, "130B baseline", card("results", "3. The 130B baseline", body)))
    for i, short, html in ((4, "Split training at 130B", split_card(card, table, line_chart, B)), (5, "Disjoint-training loop", loop_card(card, table, line_chart))):
        if html: out.append(sec(i, short, html))
    nav = ('<nav style="position:sticky;top:0;z-index:6;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:10px 0;display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px">'
           '<b>Contents</b>' + "".join(f"""<a href="#pr-{i}" onclick="document.getElementById('pr-{i}').scrollIntoView({{behavior:'smooth',block:'start'}});return false">{f'{i}. ' if i else ''}{short}</a>""" for i, short in sorted(toc)) + "</nav>")
    return nav + "".join(out)


def split_card(card, table, line_chart, B):
    """Section 4: the 4-way split of mixed-pool EMO and its two decay variants (results/split.json, from `split.py --export`)."""
    if not SPLIT.exists(): return ""
    P = json.loads(SPLIT.read_text()); tok = lambda step: int(step) * 524288 / 1e9; f4 = lambda d, k="val": "&ndash;" if not d else f"{d[k]:.4f}"
    steps = sorted({int(k) for k in (B or {}).get("ce", {})} | {int(k) for k in P["joint"]} | {P["split_step"], P["pre_end"], P["end"]}); col = lambda d: [d.get(st) for st in steps]
    mean = lambda L, k="val": sum(x[k] for x in L) / len(L) if L and all(L) else None
    std = {int(k): v for k, v in (B or {}).get("ce", {}).items()}; joint = {int(k): v for k, v in P["joint"].items()}; body = ""
    body += ("<p><b>Question:</b> if the model is split into sub-models that train separately, how much is lost against joint training, and how should the final LR decay be done?</p>"
             f"<p>Mixed-pool EMO 512e (20% of training documents get a random expert pool), same recipe and LR 4.5e-4 as the baseline. Joint until 10B tokens. Then the 512 experts of every MoE layer are "
             f"partitioned at random into {P['k']} groups of {512 // P['k']}, and each sub-model (one group plus a copy of everything else) trains alone on its own quarter of the stream, so the four together consume the same "
             "tokens as one joint run. Two ways to decay over the last 10% (117B to 130B): <b>split decay</b>, each sub-model decays on its own quarter of those tokens and the four are merged at the end; "
             "<b>merged decay</b>, the four are merged at 117B and the merged model decays. Merging puts each expert back in its place and averages everything else. "
             "All scores use every expert the scored model has, on the tuning set.</p>")
    for p in P.get("takes", []): body += f"<p>{p}</p>"
    for lr, V in P["variants"].items():
        pre, dec = mean([x["pre"] for x in V["sub"]]), mean([x["decayed"] for x in V["sub"]]); v = lambda d: d["val"] if d else None
        C = {int(m): c for m, c in V.get("curve", {}).items()}; cm = {m: v(c["merged"]) for m, c in C.items() if m != P["pre_end"]}; cs = {m: mean(c["sub"]) for m, c in C.items() if m != P["pre_end"]}
        S = [{"name": "standard MoE, joint", "y": [v(x) for x in col(std)], "color": "#257de0"}, {"name": "EMO mix20, joint", "y": [v(x) for x in col(joint)], "color": "#f47230"},
             {"name": f"one sub-model alone (mean of {P['k']})", "y": [{**cs, P["split_step"]: mean([x["start"] for x in V["sub"]]), P["pre_end"]: pre, P["end"]: dec}.get(st) for st in steps], "color": "#00b894", "gap": True},
             {"name": "merged, then merged decay", "y": [{**cm, P["split_step"]: v(joint.get(P["split_step"])), P["pre_end"]: v(V["merged_pre"]), P["end"]: v(V["merged_decay"])}.get(st) for st in steps], "color": "#f2a600", "gap": True},
             {"name": "split decay, then merged", "y": [{P["pre_end"]: v(V["merged_pre"]) if V["split_decay"] else None, P["end"]: v(V["split_decay"])}.get(st) for st in steps], "color": "#ee7fac", "gap": True}]
        for tag, Wv in P.get("whole", {}).items():
            if Wv["lr"] != lr: continue
            wc = {int(m): v(c["merged"]) for m, c in Wv["curve"].items()}
            S.append({"name": f"MoE layer {Wv['layers']} kept whole: merged, then merged decay", "y": [{**wc, P["split_step"]: v(joint.get(P["split_step"])), P["end"]: v(Wv["merged_decay"])}.get(st) for st in steps], "color": "#7b61c9", "gap": True})
        body += line_chart([tok(st) for st in steps], S, title=f"Held-out CE through training, sub-model LR {lr} (tuning set)", y_label="held-out CE", x_label="tokens trained, all sub-models together (B)",
                           xlabels=[f"{tok(st):.0f}" for st in steps], W=760, H=400)
        body += ("<p style='font-size:12px;color:#666'>The split models' points between 10B and 117B come from a second set of sub-models, trained again from the same cut with checkpoints kept; "
                 "the 117B and 130B points are the first set. A line joins the points that exist; a missing point or line is a run that has not finished.</p>")
        if C:
            def at(t):   # the joint EMO run at t B tokens, interpolated in log tokens between its two nearest scores
                J = sorted((tok(k), x["val"]) for k, x in joint.items()); lo = [p for p in J if p[0] <= t + 1e-6]; hi = [p for p in J if p[0] >= t - 1e-6]
                if not lo or not hi: return None
                (a, ya), (b, yb) = lo[-1], hi[0]; return ya if b == a else ya + (yb - ya) * math.log(t / a) / math.log(b / a)
            g4 = lambda x: "&ndash;" if x is None else f"{x:.4f}"; t0 = tok(P["split_step"]); rows = []
            for m in sorted(C):
                mg = v(C[m]["merged"]); sb = mean(C[m]["sub"]); jt = v(joint.get(m)); eq = t0 + (tok(m) - t0) / P["k"]; je = at(eq)
                rows.append([f"{tok(m):.0f}B", g4(sb), g4(mg), g4(jt), "&ndash;" if None in (mg, jt) else f"{mg - jt:+.3f}", f"{eq:.1f}B", g4(je), "&ndash;" if None in (mg, je) else f"{mg - je:+.3f}"])
            body += "<h4>The merged model through training</h4>" + table(["tokens, all sub-models together", "one sub-model alone (mean)", "merged", "joint EMO, same tokens", "merged minus joint",
                    "tokens one sub-model has seen", "joint EMO at that many tokens (interpolated)", "merged minus that"], rows)
            body += (f"<p style='font-size:12px;color:#666'>Second set of sub-models throughout (its 117B merge is the check against the first set's {f4(V['merged_pre'])}). "
                     "Tokens one sub-model has seen = 10B joint plus a quarter of the tokens since. The joint run is scored at 10B, 20B, 30B, 50B, ...; other token counts are interpolated linearly in log tokens.</p>")
        for tag, Wv in P.get("whole", {}).items():
            if Wv["lr"] != lr or not C: continue
            g4 = lambda x: "&ndash;" if x is None else f"{x:.4f}"; d3 = lambda a, b: "&ndash;" if None in (a, b) else f"{a - b:+.3f}"; rows = []
            for m in sorted(C) + [P["end"]]:
                a = v(V["merged_decay"]) if m == P["end"] else v(C[m]["merged"]); w = v(Wv["merged_decay"]) if m == P["end"] else v(Wv["curve"].get(str(m), {}).get("merged")); jt = v(joint.get(m))
                sa = None if m == P["end"] else mean(C[m]["sub"]); sw = None if m == P["end"] else mean(Wv["curve"].get(str(m), {}).get("sub"))
                rows.append([f"{tok(m):.0f}B" + (" (decayed)" if m == P["end"] else ""), g4(sa), g4(sw), g4(a), g4(w), d3(w, a), g4(jt), d3(w, jt)])
            body += (f"<h4>Keeping MoE layer {Wv['layers']} whole in every sub-model</h4><p>Same split, except that layer {Wv['layers']} (the first MoE layer; layer 0 is dense and was never split) keeps all 512 experts in every "
                     "sub-model and is averaged at the merge like the other shared weights. Layers 2 to 15 use the same random groups as above. Merged decay only.</p>")
            body += table(["tokens, all sub-models together", "one sub-model alone: all layers split", "one sub-model alone: layer whole", "merged: all layers split", "merged: layer whole", "whole minus all-split", "joint EMO", "whole minus joint"], rows)
        rows = [["standard MoE, joint", "512", f4(std.get(P["split_step"])), f4(std.get(P["pre_end"])), f4(std.get(P["end"])), f4(std.get(P["end"]), "report")],
                ["EMO mix20, joint", "512", f4(joint.get(P["split_step"])), f4(joint.get(P["pre_end"])), f4(joint.get(P["end"])), f4(joint.get(P["end"]), "report")]]
        rows += [[f"sub-model {g} alone", str(512 // P["k"]), f4(x["start"]), f4(x["pre"]), f4(x["decayed"]), f4(x["decayed"], "report")] for g, x in enumerate(V["sub"])]
        rows += [["merged, merged decay", "512", f4(joint.get(P["split_step"])), f4(V["merged_pre"]), f4(V["merged_decay"]), f4(V["merged_decay"], "report")],
                 ["merged, split decay", "512", f4(joint.get(P["split_step"])), f4(V["merged_pre"]), f4(V["split_decay"]), f4(V["split_decay"], "report")]]
        body += table(["model", "experts", "10B (the split)", "117B, before decay", "130B, after decay", "130B, reporting set"], rows)
        body += ("<p style='font-size:12px;color:#666'>Sub-model rows: 10B is the sub-model right after the cut; each then trains on 26.75B tokens of its own before decay and 3.25B during it. "
                 "The merged rows at 10B are the joint model, which is what the four sub-models are cut from.</p>")
    G = P.get("lrs")
    if G and any(r[str(m)]["sub"]["end"] for r in G["runs"].values() for m in G["mid"]):
        v = lambda d: d["val"] if d else None; g4 = lambda x: "&ndash;" if x is None else f"{x:.4f}"; d3 = lambda a, b: "&ndash;" if None in (a, b) else f"{a - b:+.3f}"
        B_ = {m: f"{tok(G['end'][str(m)]):.0f}B" for m in G["mid"]}; jd = {m: v(G["joint"][str(m)]["end"]) for m in G["mid"]}; sh = ["#84b9f3", "#338ced", "#0e3d7e"]
        body += (f"<h4>Sub-model learning rate</h4><p><b>Question:</b> each sub-model is smaller than the joint model; should it train at a different LR after the split, and should the final decay start from that LR or from the "
                 f"LR before the split ({G['joint_lr']})?</p><p>Same cut and stream quarters as above (all layers split, {P['k']} sub-models); only the sub-models' constant LR changes. As in the joint LR sweep, every length is a "
                 f"complete run: the four are merged at {', '.join(f'{tok(m):.0f}B' for m in G['mid'])} and the merged model decays to 0 over a further ninth of the tokens, so the decay is the last 10% of a "
                 f"{', '.join(B_.values())} budget. The joint EMO run is decayed the same way from its own checkpoints as the reference. Tuning set.</p>")
        for p in P.get("lrs_takes", []): body += f"<p>{p}</p>"
        S = [{"name": f"{B_[m]} budget", "y": [None if None in (v(G["runs"][lr][str(m)]["sub"]["end"]), jd[m]) else round(v(G["runs"][lr][str(m)]["sub"]["end"]) - jd[m], 4) for lr in G["lrs"]], "color": c} for m, c in zip(G["mid"], sh)]
        body += line_chart([math.log2(float(l)) for l in G["lrs"]], S, title="Merged model after decay, behind the joint model decayed at the same budget", y_label="CE behind joint EMO", x_label="sub-model LR after the split (log scale); decay from that LR",
                           xlabels=G["lrs"], W=620, H=340, yfmt="{:.3f}")
        rows = []
        for lr in G["lrs"]:
            r = G["runs"][lr]; row = [lr + (" (the LR before the split)" if lr == G["joint_lr"] else "")]
            for m in G["mid"]:
                a, b = v(r[str(m)]["sub"]["end"]), v(r[str(m)]["joint"]["end"]); best = min([x for x in (a, b) if x is not None], default=None)
                row += [g4(v(r[str(m)]["sub"]["pre"])), g4(a), g4(b) if lr != G["joint_lr"] else "same", d3(best, jd[m])]
            rows.append(row)
        rows.append(["joint EMO, " + G["joint_lr"]] + [x for m in G["mid"] for x in (g4(v(G["joint"][str(m)]["pre"])), g4(jd[m]), "", "")])
        body += table(["sub-model LR"] + [f"{B_[m]}: {c}" for m in G["mid"] for c in ("merged, before decay", "decay from sub-model LR", f"decay from {G['joint_lr']}", "best minus joint")], rows)
    Lg = P.get("long")
    if Lg:
        v = lambda d: d["val"] if d else None; g4 = lambda x: "&ndash;" if x is None else f"{x:.4f}"; lr = Lg[0]["lr"]; V0 = next(iter(P["variants"].values())); JL = (P.get("lrs") or {}).get("joint_lr", "4.5e-4")
        xs = sorted({int(m) for r in Lg for m in r["curve"]} | {P["split_step"], P["end"]}); jv = v(joint.get(P["end"])); cols = ["#257de0", "#00b894", "#ee7fac", "#7b61c9", "#0e3d7e"]
        best = lambda r: min([x for x in (v(r["dec_sub"]), v(r["dec_joint"])) if x is not None], default=None)
        body += (f"<h4>Sub-model LR {lr} to 130B: re-partitioning, whole layers, syncing</h4><p><b>Question:</b> at the sub-model LR the ablation above extrapolates to for 130B, does the split close the gap to joint EMO, and does it "
                 "help to redraw the partition, to keep some MoE layers whole in every sub-model, or to sync the sub-models during training?</p>"
                 f"<p>Same joint EMO checkpoint at 10B, {P['k']} sub-models, sub-model LR {lr}, constant until 117B. The four are merged at 117B and the merged model decays to 130B, once from {lr} and once from {JL}. "
                 "<b>Fixed partition</b>: one random partition for the whole run. <b>Merged and re-partitioned every 10B</b>: every 10B tokens the four are merged (experts put back, everything else averaged) and cut again along a "
                 "new random partition. <b>Whole layers</b>: those MoE layers keep all 512 experts in every sub-model and are averaged at a merge like the other shared weights, so without intermediate merges the four copies "
                 "never see each other until 117B. Tuning set.</p>")
        for p in P.get("long_takes", []): body += f"<p>{p}</p>"
        fx = {int(m): v(c["merged"]) for m, c in V0.get("curve", {}).items()}
        S = [{"name": f"EMO mix20, joint ({JL})", "y": [v(joint.get(m)) for m in xs], "color": "#f47230", "gap": True},
             {"name": f"all layers split, fixed partition, sub-model LR {JL}", "y": [{**fx, P["split_step"]: v(joint.get(P["split_step"])), P["end"]: v(V0["merged_decay"])}.get(m) for m in xs], "color": "#f2a600", "gap": True}]
        S += [{"name": r["label"], "y": [{**{int(m): v(c) for m, c in r["curve"].items()}, P["split_step"]: v(joint.get(P["split_step"])), P["end"]: best(r)}.get(m) for m in xs], "color": c, "gap": True} for r, c in zip(Lg, cols)]
        body += line_chart([tok(m) for m in xs], S, title=f"Merged model through training, sub-model LR {lr} (tuning set)", y_label="held-out CE", x_label="tokens trained, all sub-models together (B)",
                           xlabels=[f"{tok(m):.0f}" for m in xs], W=760, H=420)
        body += (f"<p style='font-size:12px;color:#666'>10B to 117B: the merged model at constant LR, before any decay. 130B: after the merged decay (the better of the two starting LRs). Scores at {lr} before decay sit about 0.03 above "
                 f"scores at {JL} for the same model quality, so compare runs at the same LR before 117B, and all runs at 130B. A missing point is a merge that was not scored or a run that has not finished.</p>")
        show = [m for m in (38147, 57220, 95367, 133514, 190735, P["pre_end"]) if m in xs]; d3 = lambda a: "&ndash;" if None in (a, jv) else f"{a - jv:+.3f}"; rows = []
        for r in Lg:
            b = best(r); br = None if b is None else (r["dec_sub"] if v(r["dec_sub"]) == b else r["dec_joint"])
            rows.append([r["label"]] + [g4(v(r["curve"].get(str(m)))) for m in show] + [g4(v(r["dec_sub"])), g4(v(r["dec_joint"])), d3(b), f4(br, "report")])
        rows.append([f"all layers split, fixed partition, sub-model LR {JL}"] + [g4(fx.get(m)) for m in show] + ["", g4(v(V0["merged_decay"])), d3(v(V0["merged_decay"])), f4(V0["merged_decay"], "report")])
        rows.append([f"EMO mix20, joint ({JL})"] + [g4(v(joint.get(m))) for m in show] + ["", g4(jv), "", f4(joint.get(P["end"]), "report")])
        rows.append(["standard MoE, joint"] + [g4(v(std.get(m))) for m in show] + ["", g4(v(std.get(P["end"]))), "", f4(std.get(P["end"]), "report")])
        body += table(["run"] + [f"{tok(m):.0f}B, before decay" for m in show] + [f"130B, decay from {lr}", f"130B, decay from {JL}", "best minus joint EMO", "130B best, reporting set"], rows)
    return card("results", "4. Split training of mixed-pool EMO (in progress)" if not all(V["merged_decay"] and V["split_decay"] for V in P["variants"].values()) or str(P["end"]) not in P["joint"] else "4. Split training of mixed-pool EMO", body)


def loop_card(card, table, line_chart):
    """Section 5: the disjoint-training research loop (results/disjoint.json, from `disjoint.py --export`; the log is DISJOINT_LOOP.md)."""
    f = RESULTS.parent / "disjoint.json"
    if not f.exists(): return ""
    P = json.loads(f.read_text()); X = {x["tag"]: x for x in P["exps"]}; J = P["joint"]; v = lambda d: d["val"] if d else None; f4 = lambda x: "&ndash;" if x is None else f"{x:.4f}"
    d4 = lambda x: "&ndash;" if x is None else f"{x - J['end']['val']:+.4f}"; pre = lambda t: v(X.get(t, {}).get("pre")); end = lambda t: v(X.get(t, {}).get("end"))
    row = lambda label, t: [label, f4(pre(t)), f4(end(t)), d4(end(t))]; L = "lsgd16m0.5o0.5_{}no_emo_lr9e-4"; done = sum(1 for x in P["exps"] if x["end"])
    body = ("<p><b>Question:</b> is there a way to train the model as 4 sub-models between 10B and 20B tokens, on partitioned data, such that the merged model after its anneal is as good as the "
            "jointly trained one?</p><p><b>Setting.</b> Mixed-pool EMO 512e (20% random pools), joint to 10B tokens. From 10B to 20B the model is 4 groups, each seeing its own quarter of every batch "
            "(so the four together use the data of one joint run). At 20B the groups are merged and the merged model is annealed to 22.2B (LR 4.5e-4 to 0) as plain EMO. "
            "The only score that counts is the tuning-set CE of the annealed merged model. Two references: the joint model at batch 64 (the target), and the joint model at batch 256 with its better LR 9e-4, "
            f"which is the fairer bound for runs whose four groups together form a 256-sequence batch. {done} experiments have finished; the log with every decision is "
            "<code>scripts/paper_ready/DISJOINT_LOOP.md</code>.</p>")
    body += ("<p><b>Where it stands.</b> Disjoint training reaches the joint baseline when about half of the experts stay shared. The recipe that does it: the 4 groups are separate models inside one job "
             "and are synchronised every 16 optimizer steps (weights and Adam moments averaged; an expert owned by one group is copied from its owner), with a slow momentum of 0.5 over the syncs for the averaged weights, "
             "LR 9e-4, and standard top-k routing inside each group instead of EMO pools. What remains open: with all experts owned (every layer cut 4 ways) the merged model is 0.035 behind, and "
             "keeping EMO routing inside the groups costs 0.020.</p>")
    body += "<p><b>How much of the model can be private to a group?</b> Same recipe, sync every 16 steps; only the share of experts owned by a single group changes, and how they are laid out.</p>"
    lay = [("5 of 15 MoE layers cut 4 ways", 33.3, L.format("w3_"), 0), ("7 of 15 layers cut", 46.7, L.format("w2_"), 0), ("every layer: 256 experts shared, 64 owned per group", 50.0, L.format("sh256_"), 1),
           ("10 of 15 layers cut", 66.7, L.format("w3inv_"), 0), ("every layer: 128 shared, 96 owned per group", 75.0, L.format("sh128_"), 1), ("all 15 layers cut", 100.0, L.format(""), 0)]
    body += table(["experts owned by one group", "layout", "merged, 20B", "annealed, 22.2B", "minus joint"], [[f"{x:.0f}%", lab, f4(pre(t)), f4(end(t)), d4(end(t))] for lab, x, t, _ in lay]
                  + [["0%", "joint, batch 64 (target)", f4(v(J["pre"])), f4(v(J["end"])), ""], ["0%", "joint, batch 256, LR 9e-4 (bound)"] + row("", "joint_bs256_lr9e-4")[1:]])
    lay = [r for r in lay if end(r[2]) is not None]; xs = [x for _, x, _, _ in lay]   # the chart shows finished runs only
    body += line_chart(xs, [{"name": "disjoint, sync every 16 steps", "y": [end(t) for _, _, t, _ in lay], "color": "#257de0"},
                            {"name": "joint, batch 64", "y": [v(J["end"])] * len(xs), "const": True, "dashed": True, "color": "#667085"},
                            {"name": "joint, batch 256", "y": [end("joint_bs256_lr9e-4")] * len(xs), "const": True, "dashed": True, "color": "#98a2b3"}],
                       title="Annealed CE against the share of experts owned by one group", y_label="tuning CE after the anneal", x_label="experts owned by one group", yfmt="{:.2f}", xlabels=["" if abs(x - 50) < 1 else f"{x:.0f}%" for x in xs])
    body += ("<p>The cost follows the share of owned experts, not where they sit: 256 shared plus 64 owned in every layer scores the same as cutting 7 whole layers. "
             "Dealing the owned experts out again at random during training does not help (below), so the cost is not that the four groups become four redundant models.</p>")
    body += "<p><b>How often must the groups synchronise?</b> 5 of 15 layers cut, standard routing, best LR and momentum found for each interval.</p>"
    body += table(["sync every", "setting", "merged, 20B", "annealed, 22.2B", "minus joint"], [
        ["1 step", "one batch-256 model with group masks, LR 9e-4"] + row("", "grp256_w3_no_emo_lr9e-4")[1:], ["16 steps", "LR 9e-4, momentum 0.5"] + row("", L.format("w3_"))[1:],
        ["128 steps", "LR 9e-4, momentum 0.5"] + row("", "lsgd128m0.5o0.5_w3_no_emo_lr9e-4")[1:], ["1,024 steps", "LR 9e-4, momentum 0.5"] + row("", "lsgd1024m0.5o0.5_w3_no_emo_lr9e-4")[1:],
        ["never (merge at 20B only)", "separate jobs, LR 4.5e-4"] + row("", "w3_r4_no_emo")[1:]])
    body += "<p><b>What each ingredient is worth</b> (annealed CE; lower is better).</p>"
    body += table(["comparison", "without", "with", "run names"], [
        ["plain split: all layers cut, EMO routing, never synced", "", f4(end("base")), "base"],
        ["standard routing instead of EMO pools in the sub-models (all cut, never synced)", f4(end("base")), f4(end("no_emo")), "base, no_emo"],
        ["5 of 15 layers cut instead of all (standard routing, merged 4 times)", f4(end("r4_no_emo")), f4(end("w3_r4_no_emo")), "r4_no_emo, w3_r4_no_emo"],
        ["sync every 16 steps instead of 4 merges (LR 4.5e-4)", f4(end("w3_r4_no_emo")), f4(end("lsgd16_w3_no_emo")), "w3_r4_no_emo, lsgd16_w3_no_emo"],
        ["LR 9e-4 instead of 4.5e-4 (sync every 16)", f4(end("lsgd16_w3_no_emo")), f4(end("lsgd16_w3_no_emo_lr9e-4")), "lsgd16_w3_no_emo(_lr9e-4)"],
        ["slow momentum 0.5 over the syncs", f4(end("lsgd16_w3_no_emo_lr9e-4")), f4(end("lsgd16m0.5_w3_no_emo_lr9e-4")), "lsgd16m0.5_w3_no_emo_lr9e-4"],
        ["no momentum on the experts owned by one group", f4(end("lsgd16m0.5_w3_no_emo_lr9e-4")), f4(end(L.format("w3_"))), L.format("w3_")],
        ["EMO routing kept inside the groups (same recipe)", f4(end(L.format("w3_"))), f4(end("lsgd16m0.5o0.5_w3_lr9e-4")), "lsgd16m0.5o0.5_w3_lr9e-4"],
        ["all cut: owned experts dealt out again at random every 16 / 1,024 steps", f4(end(L.format(""))), f"{f4(end('lsgd16m0.5o0.5r1_no_emo_lr9e-4'))} / {f4(end('lsgd16m0.5o0.5r64_no_emo_lr9e-4'))}", "lsgd16m0.5o0.5r1_no_emo_lr9e-4, ...r64..."],
        ["all cut, synced every step, LR 9e-4 (the ceiling for all layers cut)", "", f4(end("grp256_no_emo_lr9e-4")), "grp256_no_emo_lr9e-4"],
        ["more data: each sub-model sees 2x / 3x its share (5 cut, 4 merges, LR 4.5e-4)", f4(end("w3_r4_no_emo")), f"{f4(end('w3_r4_no_emo_x2'))} / {f4(end('w3_r4_no_emo_x3'))}", "w3_r4_no_emo_x2, _x3"]])
    body += ("<p>Also tried without success: freezing the trunk or the experts in the sub-models, a fresh optimizer or a new warm-up after the split, smaller or larger sub-model batches, "
             "scaling the merged update, letting each document choose its group, and building the model as 4 document-level groups from step 0. "
             "A measurement on the joint 10B model shows why content-based groups cannot help here: with documents and experts grouped to fit each other as well as possible, only 31% of a document's router probability "
             "lies inside its group (a random cut gives 25%).</p>")
    rows = sorted((x for x in P["exps"] if x["end"]), key=lambda x: x["end"]["val"])
    body += ("<details><summary>All " + str(len(rows)) + " finished experiments, best first</summary>" + table(["run", "merged, 20B", "annealed, 22.2B", "minus joint", "reporting set", "what"],
             [[x["tag"], f4(v(x["pre"])), f4(v(x["end"])), d4(v(x["end"])), f"{x['end']['report']:.4f}", x["note"]] for x in rows]) + "</details>")
    return card("results", "5. Disjoint-training research loop (in progress)", body)


if __name__ == "__main__":
    R = json.loads(RESULTS.read_text())
    for sp in ("val", "report"):
        A = analyse(R, sp); print("==", sp)
        for h, v in A["len"].items(): print(f"{h:>3}B", " ".join(f"{l:g}:{c:.4f}" for l, c in v["pts"]), "| best LR %.3g CE %.4f bracketed=%s curvature=%s" % v["best"])
        if "slope" in A:
            print(f"LR ~ tokens^{A['slope']:.3f}; 130B: {A['pred']:.3g}; residuals {['%+.1f%%' % (100 * r) for r in A['resid']]}")
            if "holdout" in A: print("first three lengths: slope %.3f predicts %.3g at the last length, measured %.3g; 130B: %.3g" % A["holdout"])
