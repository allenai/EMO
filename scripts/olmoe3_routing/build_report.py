# PARENT: "scripts/sparse_experts/build_report.py" (visual framework: CSS/JS/tab structure, card/table/figure helpers)
# DESCRIPTION:
#     Builds claude_outputs/olmoe3_routing/report.html: router statistics of the OLMoE3-ladder 275M
#     models trained in this repo (scripts/sparse_experts/olmoe3_275m.py; 512 experts, standard vs EMO
#     routing, 10B tokens) on 8,000 unseen training-stream instances (65.5M tokens, steps 19,076-38,146
#     of the same data order), under PREFIX-RESTRICTED document pools: layers 1-3 / 1-6 / all 9 forced
#     to a per-document pool of 32/64/128/256 experts while the remaining layers route freely. Tables
#     and figures come from claude_outputs/olmoe3_routing/runs/{metrics.json,figs/} produced by
#     scripts/sparse_experts/olmoe3_routing/analyze_routing.py (rerun that first).
#
#   python scripts/olmoe3_routing/build_report.py
##############################################################
import html
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "claude_outputs/olmoe3_routing"
RUNS = OUT / "runs"
RUNS1000 = OUT / "runs_1000"
_spec = importlib.util.spec_from_file_location("ml_report", ROOT / "scripts/meta_learning/build_report.py")
_ml = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ml)
card, table, img_tag, fig_row, CSS, JS = _ml.card, _ml.table, _ml.img_tag, _ml.fig_row, _ml.CSS, _ml.JS

LAYERS = [str(l) for l in range(1, 10)]
MODEL_LABEL = {"std": "standard MoE (512e)", "emo": "EMO (512e)", "std1000": "standard MoE (1000e)", "emo1000": "EMO (1000e)", "std128": "standard MoE (128e)", "emo128": "EMO (128e)", "emo2000": "EMO (2000e)", "std2000": "standard MoE (2000e)", "emo_pool64or512": "EMO (512e, pools {64, 512})", "emo_learnedd": "EMO (512e, learned pools)"}


def cond_sort(c):
    return (c != "none", c.split(":")[0], int(c.split(":")[1]) if ":" in c else 0)


def fig(name, caption, d=RUNS):
    p = d / "figs" / name
    return img_tag(p if p.exists() else d / name, caption)


def f(x, nd=3):
    return "&mdash;" if x is None else f"{x:.{nd}f}"


QUESTIONS = [
    ("q1", "Q1 · Joint expert / document partition",
     "Can one layer's experts be split into k blocks such that documents split the same way, and does the choice of k matter?"),
    ("q2", "Q2 · Block agreement across layers",
     "Do documents that sit cleanly in one layer-8 expert block also sit together in a single layer-9 block, i.e. are the document-level blocks the same groups of documents from layer to layer?"),
    ("q3", "Q3 · Train the squares separately, then merge",
     "Can EMO 512e be split into four block-group sub-models (k = 4, layers 2&ndash;9), each trained on its own documents for the next 10B tokens, and merged back into a model that matches simply continuing the full model?"),
    ("q4", "Q4 · Learn the pool size per document",
     "Instead of sampling each document's expert-pool size d at random, can the model learn d?"),
    ("q5", "Q5 · Random partition of experts and documents",
     "Split the experts into random groups and the documents at random (no routing structure at all), train the pieces separately and merge them: "
     "how far is the merged model from joint training, for which start models, and for how long?"),
]


def build_overview():
    setup = (
        "<p>Two 512-expert MoE models at <b>276.7M active / 2.61B total</b> parameters, trained here for 10B tokens with a WSD schedule "
        "(constant LR after warmup, no decay). The architecture follows the 275M rung of the scaling-ladders repo unchanged. "
        "We also trained <b>1000-</b> and <b>2000-expert</b> versions by raising only the expert count with everything else fixed, so the total size grows "
        "to 4.90B (279.5M active) and 9.61B (285.2M active), and a <b>128-expert</b> version the same way (0.80B total, 274.5M active). "
        "For each expert count we trained an <b>EMO</b> version and a <b>standard MoE</b> version.</p>"
        "<p>All routing statistics in this report come from forward passes of these checkpoints on 65.5M unseen training-stream tokens "
        "(8,000 instances from the 10B&ndash;20B token window of the same data order). Layer 0 of this family is dense; layers 1&ndash;9 are MoE.</p>"
    )
    rq = "<ol>" + "".join(f"<li><b>{name}</b> &mdash; {q}</li>" for _, name, q in QUESTIONS) + "</ol>"
    return card("info", "Setup", setup) + card("info", "Research questions (one tab each)", rq)


def half_size_experts_card():
    """Half-size-expert EMO arms (user request 2026-10-14): the 512e recipe with 1024 routed experts of hidden size 272 (half of 544; latent dim,
    shared expert and everything else unchanged), top-16 and top-32 of 1024, pools uniform in [top-k, 1024], EP=2. Routed-expert parameters equal
    the 512e model's; top-32 x 272 is the 512e model's active FFN width. Scored like the ladder arms: the 65.5M-token sample (runs/<tag>/none),
    the 300B-stream sample of Q5 (runs_heldout300b_*), and the v3-small ppl sets."""
    R = ROOT / "sparse_experts/olmoe3_routing"; P = ROOT / "claude_outputs/debug_validation/ppl_validation"; f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    rows = [("EMO 512e: top-16 of 512, hidden 544 (the main model)", "276.7M", "2.61B", R / "runs/emo/none", R / "runs_heldout300b_emo/emo_step19074/none", P / "olmoe3_275m_emo_10b/step19074.json"),
            ("EMO 1024e half-size: top-32 of 1024, hidden 272 (same active FFN width)", "279.6M", "2.61B", R / "runs/emo1024h272k32/none", R / "runs_heldout300b_h272/emo1024h272k32_step19074/none", P / "olmoe3_275m_1024e_h272_k32_emo_10b/step19074.json"),
            ("EMO 1024e half-size: top-16 of 1024, hidden 272 (half the active FFN width)", "242.0M", "2.61B", R / "runs/emo1024h272k16/none", R / "runs_heldout300b_h272/emo1024h272k16_step19074/none", P / "olmoe3_275m_1024e_h272_k16_emo_10b/step19074.json"),
            ("EMO 1000e: top-16 of 1000, hidden 544 (twice the total)", "279.5M", "4.90B", R / "runs/emo1000/none", R / "runs_heldout300b_emo1000/emo1000_step19074/none", P / "olmoe3_275m_1000e_emo_10b/step19074.json"),
            ("standard MoE 512e", "276.7M", "2.61B", R / "runs/std/none", R / "runs_heldout300b_std/std_step19074/none", P / "olmoe3_275m_10b/step19074.json")]
    if not any(_ce(a) is not None for _, _, _, a, _, _ in rows[1:3]): return ""
    tbl = table(["model (10B tokens)", "active", "total", "held-out CE, 65.5M-token sample", "held-out CE, 300B sample", "v3-small ppl sets, mean CE"],
                [[n, act, tot, f3(_ce(a)), f3(_ce(b)), f3(_ppl(c))] for n, act, tot, a, b, c in rows])
    what = ("<p>The 512e EMO recipe with <b>1024 routed experts of half the width</b> (hidden 272 instead of 544; latent dim 320, the shared expert, "
            "dense layer 0 and attention unchanged), trained for the same 10B tokens with the same schedule. Routed-expert parameters are exactly the "
            "512e model's (the total is 2.611B vs 2.608B because the router has twice as many rows). Two arms: <b>top-32</b> of 1024, whose 32 x 272 "
            "hidden units equal the 512e model's 16 x 544 active FFN width, and <b>top-16</b> of 1024, half that width. Per-document pools are uniform "
            "in [top-k, 1024]. 1024 local experts exceed the grouped-GEMM cap, so both run at expert parallelism 2.</p>")
    take = ("At fixed total parameters, twice as many half-width experts change nothing: the top-32 arm reproduces the 512e model to within 0.001 on all "
            "three measures. Halving the active expert width (top-16 of the half-width experts, 242M active instead of 277M) costs only 0.005. The "
            "0.02 advantage of the 1000-expert arm therefore comes from its doubled total parameters, not from the larger expert count.")
    return card("results", "Expert count vs expert size at fixed total parameters (half-size experts, 2026-10-15)", what + tbl + f"<p><b>Takeaway.</b> {take}</p>")


def question_card(qid):
    name, q = next((n, q) for i, n, q in QUESTIONS if i == qid)
    return card("ok", "Question", f"<p>{q}</p>")


def section(title, what, result, takeaway):
    """One digestible result block: metric definition -> table/figure -> one-paragraph conclusion."""
    return card("info", title, f'<p class="what">{what}</p>{result}<p><b>Takeaway.</b> {takeaway}</p>')


KS = OUT / "ksweep"


KS_MODELS = (("emo2000_full", "emo2000"), ("emo1000_full", "emo1000"), ("emo512_full", "emo"), ("emo_pool64or512_full", "emo_pool64or512"), ("emo_learnedd_full", "emo_learnedd"), ("emo128_full", "emo128"), ("std2000_full", "std2000"), ("std1000_full", "std1000"))
KS_LAYERS = (1, 5, 9)


def purity_grid():
    """Document-purity histograms as a model x layer grid, one grid per k, with a k toggle."""
    css = ("<style>.pgrid table{border-collapse:separate;border-spacing:4px}.pgrid th{font-size:12px;font-weight:600}"
           ".pgrid td.h{font-size:12px;white-space:nowrap;text-align:right;padding-right:6px}.pgrid img{width:100%;max-width:420px;display:block}"
           ".pgrid .pg{display:none}.pgrid .pg.on{display:block}.pgrid .ctl{margin:8px 0;font-size:0.95em}</style>")
    html_ = [css, '<div class="pgrid"><div class="ctl"><b>k:</b> ' + " ".join(f'<label><input type="radio" name="pgk" value="{k}"{" checked" if k == 4 else ""}> {k}</label>' for k in (4, 8, 16, 32, 64)) + "</div>"]
    for k in (4, 8, 16, 32, 64):
        html_.append(f'<div class="pg{" on" if k == 4 else ""}" data-k="{k}"><table><tr><th></th>' + "".join(f"<th>layer {l}</th>" for l in KS_LAYERS) + "</tr>")
        for tag, m in KS_MODELS:
            if not all((KS / f"{tag}_L{l}_k{k}_docpartition.png").exists() for l in KS_LAYERS): continue
            html_.append(f'<tr><td class="h">{MODEL_LABEL[m]}</td>' + "".join(f"<td>{img_tag(KS / f'{tag}_L{l}_k{k}_docpartition.png', '')}</td>" for l in KS_LAYERS) + "</tr>")
        html_.append("</table></div>")
    html_.append("</div><script>document.querySelectorAll('.pgrid input[name=pgk]').forEach(r=>r.addEventListener('change',e=>{document.querySelectorAll('.pgrid .pg').forEach(d=>d.classList.toggle('on',d.dataset.k===e.target.value));}));</script>")
    return ("<p><b>Document purity, model &times; layer</b>: histogram of each document's purity under the layer's expert blocks (blue) vs a "
            "random partition of the same block sizes (orange); pick k with the buttons.</p>" + "".join(html_))


def build_q5():
    body = question_card("q1")
    body += card("ok", "Short answer",
                 "<p><b>Yes in EMO's later layers, no in EMO's layer 1, and never in the standard model; k does not change the answer.</b> "
                 "Experts form co-firing blocks at every k from 4 to 64 in every model. Splitting a layer's experts into k blocks splits the "
                 "documents only for EMO at layers 5 and 9: there the average document puts about half of its routing in one block at k = 4 "
                 "(random partition: a third), with identical numbers at 512 and 1000 experts. For EMO layer 1 and for every layer of the "
                 "standard 1000-expert model, a document's routing is spread over the blocks exactly as under a random partition.</p>")
    body += section("Does k matter for the expert clustering?",
        "The k = 8 used elsewhere was inherited from the sparse_experts analysis. Here the spectral clustering of the token lift graph is "
        "re-run with k = 4 / 8 / 16 / 32 / 64 on the EMO 1000-expert unrestricted pass, and Q is reported per layer, against a "
        "shuffled-label null.",
        fig("emo1000_full_Q_vs_k.png", "Spectral Q vs k per layer (EMO 1000, full routing); null shown for layer 1.", KS)
        + "<p><b>EMO 1000, lift grids ordered by the k clusters</b></p>" + "".join(fig(f"emo1000_full_k{k}_lift_tok_grid.png", f"k = {k}", KS) for k in (4, 8, 16, 32, 64)),
        "Q is far above the null at every k and declines slowly as k grows, as expected when a fixed amount of block structure is cut "
        "into more pieces. The grids show the same diagonal blocks subdivided: k changes the granularity, not the picture.")
    body += section("Does an expert partition partition the documents?",
        "For one layer, split its experts into k spectral clusters and assign each document to the cluster that receives most of its routing "
        "in that layer. <b>Purity</b> = the share of the document's routing that lands in its own cluster, compared with a random expert "
        "partition of the same sizes. <b>Lift within / across</b> = mean log2 lift among the experts the document actually uses, inside vs "
        "outside its cluster. Shown for three models at layers 1, 5 and 9.",
        purity_grid(),
        "Standard 1000, every layer: purity equals the random-partition value at every k (layer 9: 0.32 vs 0.31 at k = 4), no document "
        "puts more than half its routing in one block, and experts from different blocks anti-correlate (lift across &lt; 0). Its blocks "
        "are groups of experts that fire on the same <em>tokens</em>, and every document contains tokens of every kind. EMO layer 1 looks "
        "the same. EMO layers 5 and 9: purity is well above random at every k (layer 9: 0.54&ndash;0.55 / 0.41&ndash;0.43 / 0.27&ndash;0.30 vs "
        "0.32 / 0.18 / 0.12 at k = 4 / 8 / 16, for 512 and 1000 experts alike), about 60% of documents put more than half their routing in "
        "one block at k = 4, and experts from different blocks still co-fire (lift across &gt; 0), i.e. the blocks are document-level groups "
        "that tokens cross freely. A document-level expert partition exists only where EMO's per-document pooling acts (layers 2&ndash;9), "
        "not as a consequence of depth alone.")
    return body


LP = OUT / "layerpair"


def build_q6():
    body = question_card("q2")
    body += card("ok", "Short answer",
                 "<p><b>Yes.</b> In the EMO models, documents that route cleanly into one expert block at any layer from 2 onward land "
                 "together in a single layer-9 block: the heatmaps below are near-permutation matrices. Layer 1 does not, and the standard "
                 "model's agreement is much weaker. The document-level blocks are one partition of the documents that persists across the "
                 "later layers.</p>")
    body += interactive_grid()
    return body


GRID_MODELS = (("emo2000_full", "EMO (2000e)"), ("emo1000_full", "EMO (1000e)"), ("emo512_full", "EMO (512e)"), ("emo_pool64or512_full", "EMO (512e, pools {64, 512})"), ("emo_learnedd_full", "EMO (512e, learned pools)"), ("emo128_full", "EMO (128e)"), ("std2000_full", "standard MoE (2000e)"), ("std1000_full", "standard MoE (1000e)"))
GRID_JS = r"""
(function(){
  const Blues = v => { const t=Math.max(0,Math.min(1,v)); const r=Math.round(247-200*t), g=Math.round(251-170*t), b=Math.round(255-100*t); return `rgb(${r},${g},${b})`; };
  document.querySelectorAll('.lpgrid').forEach(root => {
    const data = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
    const k = data.k, grid = data.n_grid, slider = root.querySelector('input[type=range]'), label = root.querySelector('.lp-label');
    const modeInputs = root.querySelectorAll('input[type=radio]');
    const cells = {};
    root.querySelectorAll('.lp-cell').forEach(c => { cells[c.dataset.model + '|' + c.dataset.layer] = c; });
    function render(){
      const ni = +slider.value, n = grid[ni]; const pct = [...modeInputs].find(r => r.checked).value === 'pct';
      label.textContent = (n >= 100000 ? 'all documents' : 'top ' + n.toLocaleString() + ' documents per layer-i block');
      for (const [tag, m] of Object.entries(data.models)) for (const [l, L] of Object.entries(m.layers)) {
        const cell = cells[tag + '|' + l]; if (!cell) continue;
        const T = L.tables[ni]; const tbl = cell.querySelector('table');
        for (let i=0;i<k;i++){ const row=T[i], tot=Math.max(row.reduce((a,b)=>a+b,0),1);
          for (let j=0;j<k;j++){ const td=tbl.rows[i].cells[j]; const f=row[j]/tot; td.style.background=Blues(f); td.style.color = f>0.6?'#fff':'#111';
            td.textContent = pct ? (f>=0.995 ? '100' : Math.round(100*f).toString()) : row[j].toLocaleString();
            td.title = `${row[j].toLocaleString()} docs (${(100*f).toFixed(1)}%)`; } }
        cell.querySelector('.lp-stat').textContent = `${L.stats[ni].n.toLocaleString()} docs`;
      }
    }
    slider.addEventListener('input', render); modeInputs.forEach(r => r.addEventListener('change', render)); render();
  });
})();
"""
GRID_CSS = """
.lpgrid{overflow-x:auto}.lpgrid .lp-controls{display:flex;gap:14px;align-items:center;margin:6px 0 10px;font-size:0.95em}
.lpgrid input[type=range]{width:360px}.lpgrid .lp-table{border-collapse:separate;border-spacing:6px}
.lpgrid .lp-cell{vertical-align:top;text-align:center;padding:0}.lpgrid .lp-cell table{border-collapse:collapse;margin:0 auto}
.lpgrid .lp-cell td{border:1px solid #fff;text-align:center;font-family:ui-monospace,Menlo,monospace;padding:0}
.lpgrid .lp-k4 td{width:34px;height:24px;font-size:10px}.lpgrid .lp-k8 td{width:19px;height:16px;font-size:8px}
.lpgrid .lp-stat{font-size:9.5px;color:#64748b;margin-top:3px}
.lpgrid th{font-weight:600;font-size:12px}.lpgrid .lp-rowhead{text-align:right;padding-right:8px;font-size:12px;white-space:nowrap}
"""


def interactive_grid():
    out = ("<style>" + GRID_CSS + "</style>"
           "<p>Each heatmap is the contingency table of <em>layer-i block</em> (rows: the block that receives most of a document's layer-i "
           "routing) against <em>layer-9 block</em> (columns) for the top-N purity documents per layer-i block; colour is the row share. "
           "Rows are ordered once so the diagonal is the best match; layer 9 &rarr; layer 9 is the identity check. The slider admits more "
           "documents per block (from the cleanest down to all); the toggle switches the cell values between document counts and row "
           "percentages.</p>")
    for k in (4, 8):
        models = {}
        for tag, _ in GRID_MODELS:
            f = LP / f"{tag}_k{k}_grid.json"
            if f.exists(): models[tag] = json.load(open(f))
        if not models: continue
        any_ = next(iter(models.values()))
        payload = dict(k=k, n_grid=any_["n_grid"], target=any_["target"], models={tag: dict(layers={l: dict(tables=v["tables"], stats=v["stats"]) for l, v in m["layers"].items()}) for tag, m in models.items()})
        default = any_["n_grid"].index(1000)
        html_ = [f'<div class="lpgrid" id="lpgrid-k{k}"><div class="lp-controls"><b>k = {k} blocks</b> &nbsp; N: <input type="range" min="0" max="{len(any_["n_grid"])-1}" value="{default}" step="1"> <span class="lp-label"></span>'
                 f' &nbsp;|&nbsp; <label><input type="radio" name="lpmode{k}" value="abs" checked> counts</label> <label><input type="radio" name="lpmode{k}" value="pct"> % of row</label></div>']
        html_.append('<table class="lp-table"><tr><th></th>' + "".join(f"<th>layer {l} &rarr; layer 9</th>" for l in range(1, 10)) + "</tr>")
        for tag, label in GRID_MODELS:
            if tag not in models: continue
            html_.append(f'<tr><td class="lp-rowhead">{label}</td>')
            for l in range(1, 10):
                cell_tbl = "<table>" + "".join("<tr>" + "".join("<td></td>" for _ in range(k)) + "</tr>" for _ in range(k)) + "</table>"
                html_.append(f'<td class="lp-cell lp-k{k}" data-model="{tag}" data-layer="{l}">{cell_tbl}<div class="lp-stat"></div></td>')
            html_.append("</tr>")
        html_.append("</table>")
        html_.append('<script type="application/json">' + json.dumps(payload, separators=(",", ":")) + "</script></div>")
        out += card("info", f"Layer i &rarr; layer 9 block agreement, k = {k}, all layers, slider over N", "".join(html_))
    out += "<script>" + GRID_JS + "</script>"
    return out


SQ = ROOT / "sparse_experts/olmoe3_squares"; SQO = OUT / "squares"


VARIANT_CSS = ("<style>.variant{margin:34px 0 10px;padding:0 0 4px 16px;border-left:6px solid var(--vc)}.variant>h2{margin:0 0 4px;font-size:20px;color:var(--vc)}"
               ".variant>h2 .vb{display:inline-block;min-width:28px;padding:0 5px;height:28px;line-height:28px;border-radius:6px;background:var(--vc);color:#fff;text-align:center;margin-right:10px;font-size:15px}"
               ".variant>p.lead{margin:0 0 12px;color:#475569}.q3index li{margin:3px 0}</style>")
VARIANTS = [("A", "EMO 512e, 4 sub-models", "#2563eb", "the main experiment"),
            ("B", "Standard MoE 512e, 4 sub-models", "#dc2626", "same pipeline on the standard-routing model, as a second baseline"),
            ("C", "EMO 512e, 4 sub-models trained without the EMO loss", "#7c3aed", "same partition and start checkpoints as A; the sub-models use plain top-16 routing"),
            ("D", "EMO 512e, 8 sub-models", "#059669", "same as A with k = 8 blocks per layer"),
            ("E", "EMO 512e with pools {64, 512}, 4 sub-models", "#d97706", "same pipeline as A on the arm whose training pools were a random choice of 64 or 512 experts per document"),
            ("5A", "Random split and merge: routing structure of the start model (512e)", "#2563eb", "the same random expert groups and random document packs applied to every 512-expert start model: the EMO model, the standard-routing model and the two random-pool EMO models, 4 and 8 sub-models, 10B &rarr; 30B / 130B"),
            ("5B", "Hyperparameter tuning: pretraining LR, load-balancing weight, sub-model LR", "#0891b2", "the start models' recipe checked from scratch at every scale: the pretraining LR (standard 128e, EMO 1000e and 2000e; the recipe's 8e-4 stands) and the load-balancing loss weight (EMO 2000e; the recipe's 1e-2 stands), and one learning rate shared by all sub-models swept for the EMO 512e controls (4 and 8 sub-models); the winner, 4e-4, is the sub-model LR of every later experiment"),
            ("5C", "Random split and merge: expert count and expert width", "#b45309", "the same split at sub-model LR 4e-4 for the expert-count ladder (EMO 512e, 1000e and 2000e) and for the half-size-expert EMO 1024e models (top-16 and top-32): does the merge cost change with the number or the width of the experts"),
            ("5E", "Re-merge and re-partition", "#be123c", "merging and re-splitting into fresh random groups during training: every 10B for the EMO 512e 4-square control at LR 4e-4, and once at 61B for the standard 512e control"),
            ("5F", "Freezing parameters in the squares", "#7c3aed", "which parameters the squares need to train: routers, attention and everything-but-the-experts frozen in the 8-square EMO 512e control at LR 4e-4, and the router weights of the squares against the joint baseline"),
            ("5G", "Routing of the merged model", "#0f766e", "how the merged standard 512e control routes compared with the continued baseline and with its own squares, checkpoint by checkpoint"),
            ("5H", "Load balancing (512e / 1000e / 2000e)", "#475569", "expert-load CV of the joint baselines and of their merged four-square models, and the in-loop load-balancing loss of joint training against the combined four- and eight-square sub-model training (all squares at sub-model LR 4e-4)"),
            ("5I", "Sparser squares", "#16a34a", "an eight-way split leaves each square with 64 experts per layer but still 16 active, far denser than the 16 of 512 it is merged back into: the same 8 squares at LR 4e-4 with only 4 of 64 active"),
            ("5J", "Router weights and logits after disjoint training", "#9333ea", "do the squares' routers drift apart in scale or offset while they train separately: router rows and router logits of the squares, the merged models and the joint baselines, layer by layer"),
            ("5K", "The first steps of disjoint training", "#b91c1c", "is the merge degradation immediate: the random squares of EMO 512e at LR 4e-4 trained from the 10B checkpoint for a handful of steps, merged after every step and evaluated"),
            ("5L", "Overlapping sub-models", "#0e7490", "does letting the sub-models share experts help the merge: EMO 512e at LR 4e-4 split into 16 random groups of 64 experts in which every expert belongs to two groups, the documents split 16 ways, each expert merged as the mean of its two copies"),
            ("5M", "Disjoint training from scratch", "#be185d", "can the split start at the random init instead of a 10B joint checkpoint: standard MoE 512e cut into 4 or 8 random sub-models before any training, first 100 steps and the first 10B tokens, with sub-model LR and load-balancing ablations"),
            ("5N", "K-means expert groups", "#be185d", "does grouping similar experts help: EMO 512e cut into 8 sub-models by k-means on the experts' router rows instead of at random, 10B to 20B"),
            ("5O", "Frequent re-partitioning", "#be123c", "does re-drawing the expert groups often keep the merge close to joint training: mixed-pool EMO 512e, 8 sub-models re-partitioned every ~100M tokens and 4 sub-models every 5B, 10B to 61B"),
            ("5P", "More shared experts", "#0f766e", "does a larger always-active shared part make the split cheaper: EMO 512e with 4 shared experts instead of 1, trained from scratch, 4 and 8 sub-models at LR 4e-4, 10B to 30B"),
            ("5Q", "The mixed-pool model (20% random pools)", "#b45309", "how the EMO 512e model trained with 20% random document pools splits, next to EMO 512e: joint training, 4, 8 and 12 sub-models with only layer 1 whole, fixed, re-partitioned and synced"),
            ("5R", "Which layers to split", "#db2777", "which expert layers must stay whole for the merge to match joint training: layer 1, layers 1 and 5, layers 1 to 4, or layers 1, 3, 5, 9; 8 and 12 sub-models, mixed-pool EMO 512e and EMO 512e, 10B to 30B")]


def variant(letter, inner, tab="q3"):
    _, title, color, blurb = next(v for v in VARIANTS if v[0] == letter)
    return (f'<div class="variant" id="{tab}-{letter}" style="--vc:{color}"><h2><span class="vb">{letter}</span>{title}</h2>'
            f'<p class="lead">{blurb}.</p>{inner}</div>')


def _assign_table(st, k):
    return table(["group", "documents", "tokens", "token share", "mean in-group share", "full-model CE"],
                 [[f"group {g}", f"{st['docs_per_group'][g]:,}", f"{st['tokens_per_group'][g]/1e9:.2f}B", f"{100*st['token_share'][g]:.1f}%", f(st['in_group_share_by_group'][str(g)], 2), f(st['ce_by_group'][str(g)], 3)] for g in range(k)])


def _groups_table(G, k):
    return table(["layer", *[f"group {g}" for g in range(k)], "agreement with layer 9"],
                 [[f"layer {l}", *[str(x) for x in G["sizes"][str(l)]], f(G["layer9_agreement"].get(str(l)), 2) if str(l) in G["layer9_agreement"] else "&mdash; (whole)"] for l in range(1, 10)])


def squares_block(tag, full_run, start_ppl_run, base_run, take_main="", take_pw="", stage0_take="", stage1_take=""):
    """Stage 0/1 tables + stages 2-4 charts + piecewise for an extra k=4 run (dirs olmoe3_squares_<tag>, runs_heldout20b_<tag>)."""
    SQd = ROOT / f"sparse_experts/olmoe3_squares_{tag}"; HRd = ROOT / f"sparse_experts/olmoe3_routing/runs_heldout20b_{tag}"
    inner = ""
    if (SQd / "groups.json").exists():
        G = json.load(open(SQd / "groups.json"))
        inner += section("Stage 0: the four block-groups", "Same spectral blocks and layer-9 alignment as in A, on this model's own routing pass.",
                         _groups_table(G, 4), stage0_take or "Experts per group in each layer; layer 1 keeps all 512 experts in every group.")
    if (SQd / "pack/stats.json").exists():
        st = json.load(open(SQd / "pack/stats.json"))
        inner += section("Stage 1: assigning the next 10B tokens", "Raw-count assignment as in A (each document goes to the group receiving most of its layer 2&ndash;9 selections).",
                         _assign_table(st, 4), stage1_take or f"Token-weighted, {100*st['in_group_share_token_weighted']:.0f}% of the selections a sub-model's documents make are inside its own expert group.")
    else:
        inner += card("info", "Stage 1", "<p>Assignment pass running.</p>")
    (OUT / f"olmoe3_squares_{tag}").mkdir(parents=True, exist_ok=True)
    inner += squares_results(HELD=HRd, PPL=SQd / "ppl_validation", SQO=OUT / f"olmoe3_squares_{tag}", start=f"{tag}_step19074", start_ppl=start_ppl_run,
                             base_runs=(base_run,), label="", take_main=take_main, take_pw=take_pw)
    return inner


WINDOW2_FT_TAKE = ("Joint finetuning (dotted, shaded) recovers about 40% of the merge loss after 0.5B tokens at either window end and adds little in the "
                   "next 0.5B; the merged model stays behind the baseline.")
STDRAND_TAKE = ("Random splitting merges better than routing-based splitting (2.430 vs 2.462 at 20B), but the merge stalls at 2.37 from 87B while "
                "the baseline reaches 2.28 and the squares keep improving, so by 130B the merge is no better than the best single square. Eight squares cost "
                "about three times as much as four (gap 0.18 vs 0.10 at 130B).")


def std_window2():
    """Block B continued to 30B tokens: separate training of the squares on the next 10B (window 2) vs the baseline continued,
    both windows re-evaluated on one held-out sample taken 300B tokens into the stream; x-axis = tokens trained. The joint
    finetunes from both window ends sit in a shaded region at the right; the random-partition control follows."""
    HR = ROOT / "sparse_experts/olmoe3_routing/runs_heldout300b_std"; PPL = ROOT / "sparse_experts/olmoe3_squares_std/ppl_validation"; PW = OUT / "olmoe3_squares_std_w2"
    if not HR.exists(): return ""
    W1 = [19074, 20000, 25000, 30000, 35000, 38148]; W2 = [39073, 44073, 49073, 54073, 57221]; steps = W1 + W2  # 19074 = start model / untrained slices merged
    toks = [round(st * 524288 / 1e9, 1) for st in steps]  # tokens trained (B) at each matched point
    hv = lambda tag: _ce(HR / f"{tag}/none"); pv = lambda f: _ppl(PPL / f)
    start = hv("std_step19074")
    b_h = [hv(f"baseline_step{st}") for st in steps]; m_h = [hv(f"merged_match{st}") for st in steps]
    ref_ppl = _ppl(ROOT / "claude_outputs/debug_validation/ppl_validation/olmoe3_275m_10b/step19074.json")
    def bppl(st):
        if st == 19074: return ref_ppl
        for run in ("olmoe3_275m_20b_1node", "olmoe3_275m_30b_1node", "olmoe3_275m_130b"):
            for s_ in (st, st - 1):
                if (PPL / run / f"step{s_}.json").exists(): return _ppl(PPL / run / f"step{s_}.json")
        return None
    b_p = [bppl(st) for st in steps]; m_p = [_ppl(PPL / "merged" / f"match{st}.json") for st in steps]
    if not any(v is not None for v in b_h + m_h): return card("info", "Window 2 (20B &rarr; 30B)", "<p>Evaluations on the 300B-token held-out sample running.</p>")
    # joint finetuning from both window ends: dotted branches right after the 20B and the 30B point (+0.5B, +1B of tokens)
    ft = {t: hv(t) for t in ("merged30_ft", "merged30_ft2", "baseline30_ft", "baseline30_ft2", "merged_ft", "merged_ft2", "baseline_ft", "baseline_ft2")}
    ftp = {"merged30_ft": pv("olmoe3_275m_merged30_ft/step58175.json"), "merged30_ft2": pv("olmoe3_275m_merged30_ft2/step59129.json"),
           "baseline30_ft": pv("olmoe3_275m_baseline30_ft/step58175.json"), "baseline30_ft2": pv("olmoe3_275m_baseline30_ft2/step59129.json"),
           "merged_ft": pv("olmoe3_275m_merged_ft/step39502.json"), "merged_ft2": pv("olmoe3_275m_merged_ft2/step40456.json"),
           "baseline_ft": pv("olmoe3_275m_baseline_ft/step39502.json"), "baseline_ft2": pv("olmoe3_275m_baseline_ft2/step40456.json")}
    has_ft = any(v is not None for v in ft.values())
    toks = [st * 524288 / 1e9 for st in steps]  # exact token counts, so the finetune x positions (20.5 / 21.0 / 30.5 / 31.0) stay distinct
    i20, i30 = steps.index(38148), steps.index(57221)
    ftx = [toks[i20] + 0.5, toks[i20] + 1.0, toks[i30] + 0.5, toks[i30] + 1.0] if has_ft else []
    xs_all = sorted(toks + ftx); pos = {x: i for i, x in enumerate(xs_all)}
    labels = [f"{x:.3g}B" if x in toks else "" for x in xs_all]
    def ser(b, m, F):
        col = lambda vals: [vals.get(x) for x in xs_all]
        out = [{"name": "baseline (full model, continued)", "y": col(dict(zip(toks, b)))}, {"name": "merged squares", "y": col(dict(zip(toks, m)))}]
        if has_ft:
            out += [{"name": "merged, joint finetuning (+0.5B, +1B)", "color": "#dc2626", "dotted": True,
                     "y": col({toks[i20]: m[i20], ftx[0]: F["merged_ft"], ftx[1]: F["merged_ft2"], toks[i30]: m[i30], ftx[2]: F["merged30_ft"], ftx[3]: F["merged30_ft2"]})},
                    {"name": "baseline, joint finetuning (+0.5B, +1B)", "color": "#2563eb", "dotted": True,
                     "y": col({toks[i20]: b[i20], ftx[0]: F["baseline_ft"], ftx[1]: F["baseline_ft2"], toks[i30]: b[i30], ftx[2]: F["baseline30_ft"], ftx[3]: F["baseline30_ft2"]})}]
        return out
    bands = [(toks[i20], ftx[1], "joint finetuning"), (toks[i30], ftx[3], "joint finetuning")] if has_ft else None
    charts = CHART_CSS + line_chart(xs_all, ser(b_h, m_h, ft) + [{"name": "start model (10B)", "y": [start] * len(xs_all), "const": True, "dashed": True, "color": "#64748b"}],
                                   title="Held-out CE (sample from 300B tokens into the stream)", xlabels=labels, x_label="tokens trained", shade=bands)
    if any(v is not None for v in b_p + m_p):
        charts += line_chart(xs_all, ser(b_p, m_p, ftp) + [{"name": "start model (10B)", "y": [ref_ppl] * len(xs_all), "const": True, "dashed": True, "color": "#64748b"}],
                             title="v3-small ppl sets, mean CE", xlabels=labels, x_label="tokens trained", shade=bands)
    out = section("Stages 2&ndash;4: merged squares vs continued baseline, 10B &rarr; 30B tokens, with joint finetuning",
        "The squares train separately on their own documents for 20B tokens in two 10B windows (stream steps 19,074&ndash;38,147, then "
        "38,147&ndash;57,221; the second window's documents assigned with the same rule and the same 10B start model, each square continuing from "
        "its own checkpoint), with checkpoints at five progress fractions per window; the baseline is the full model continued to 30B. "
        "<b>Held-out CE</b>: 7,993 instances taken 300B tokens into the stream (steps 572,205&ndash;572,605), unseen by every model. x-axis: tokens "
        "trained. <b>Dotted, shaded</b>: joint finetuning of the merged model (Adam moments merged like the weights) and of the baseline on the stream right "
        "after each window end, +0.5B = 954 steps and +1B = 1,908 steps at the same constant LR (from 20B: steps 38,548&ndash;40,456, the other "
        "blocks' finetuning tokens; from 30B: steps 57,221&ndash;59,129, seen by no square).",
        charts,
        "The merged model never beats the baseline and is flat at 2.46 from 15.7B to 30B (2.464 &rarr; 2.460) while the baseline keeps improving "
        "(2.399 &rarr; 2.351), so the gap widens only through the baseline's progress, from 0.065 at 15.7B to 0.11 at 30B: longer separate "
        "training does not make the merge worse in absolute terms. On the v3-small sets the merged model still improves slowly (2.970 &rarr; "
        "2.944) and the gap grows from 0.045 to 0.069. " + WINDOW2_FT_TAKE)
    pw = {st: d for st in steps if (d := _jload(PW / f"piecewise_match{st}.json")) and d.get("piecewise")}
    if pw:
        pxs = [st * 524288 / 1e9 for st in pw]; D = list(pw.values())
        avg = line_chart(pxs, [{"name": "piecewise (own square, no merge)", "y": [d["piecewise"] for d in D]},
                               {"name": "merged, free routing", "y": [d.get(f"merged_{d['name']}") for d in D]},
                               {"name": "baseline", "y": [d.get("baseline") for d in D], "dashed": True, "color": "#059669"},
                               {"name": "start model", "y": [D[0]["start_full"]] * len(D), "const": True, "dashed": True, "color": "#64748b"}],
                         title="All held-out documents (300B sample)", xlabels=[f"{t:.3g}B" for t in pxs], x_label="tokens trained")
        grp = ""
        for g in range(4):
            grp += line_chart(pxs, [{"name": "own square", "y": [d["sub_on_group"][str(g)][str(g)] for d in D]},
                                    {"name": "merged, free routing", "y": [(d.get(f"merged_{d['name']}_by_group") or {}).get(str(g)) for d in D]},
                                    {"name": "baseline", "y": [(d.get("baseline_by_group") or {}).get(str(g)) for d in D], "dashed": True, "color": "#059669"},
                                    {"name": "start model", "y": [D[0]["start_full_by_group"][str(g)]] * len(D), "const": True, "dashed": True, "color": "#64748b"}],
                              title=f"Group {g} documents ({D[0]['docs_per_group'][g]:,} held-out docs)", W=400, H=250, xlabels=[f"{t:.3g}B" for t in pxs], x_label="tokens trained")
        out += section("Where the merge loses: each square alone vs the merged model",
            "Piecewise CE (each held-out document scored by its own square, group = the start model's routing) vs the merged model on the same "
            "documents, over 10B &rarr; 30B tokens, on the 300B-token held-out sample.",
            CHART_CSS + avg + "<p><b>By document group</b>:</p>" + grp,
            "The standard squares on their own keep improving through window 2 (2.448 at 20B &rarr; 2.411 at 30B) but never reach the baseline "
            "(2.351 at 30B); the merged model sits above them at 2.46. So for the standard model both parts cost: each square is weaker than the "
            "full model on its own documents, and merging adds another 0.05 on top, both roughly constant over the second window.")
    return out


RANDOM_CONTROL = {  # random expert groups + random document split; arms = (sub-model count, dirs, colour), one entry per start model
    "std": dict(hrb="runs_heldout300b_std", start="std_step19074", ppl_dirs=("olmoe3_squares_std/ppl_validation",),
                base_runs=("olmoe3_275m_20b_1node", "olmoe3_275m_30b_1node", "olmoe3_275m_130b"), start_ppl="olmoe3_275m_10b", model="standard-routing 512e", E=512,
                arms=[dict(k=4, sqn="olmoe3_squares_stdrand", hr="runs_heldout300b_stdrand", color="#2563eb"), dict(k=8, sqn="olmoe3_squares_stdrand8", hr="runs_heldout300b_stdrand8", color="#ea580c")],
                remerge=True, take=lambda: STDRAND_TAKE),
    "emo": dict(hrb="runs_heldout300b_emo", start="emo_step19074", ppl_dirs=("olmoe3_squares/ppl_validation", "olmoe3_squares_emorand/ppl_validation"),
                base_runs=("olmoe3_275m_emo_20b_1node", "olmoe3_275m_emo_20b", "olmoe3_275m_emo_30b_1node", "olmoe3_275m_emo_130b"), start_ppl="olmoe3_275m_emo_10b", model="EMO 512e", E=512,
                arms=[dict(k=4, sqn="olmoe3_squares_emorand", hr="runs_heldout300b_emorand", color="#2563eb"), dict(k=8, sqn="olmoe3_squares_emorand8", hr="runs_heldout300b_emorand8", color="#ea580c")], remerge=False, take=lambda: EMORAND_TAKE),
    "s128": dict(hrb="runs_heldout300b_s128", start="s128_step19074", ppl_dirs=("olmoe3_squares_s128rand4/ppl_validation",),
                 base_runs=("olmoe3_275m_128e_130b",), start_ppl="olmoe3_275m_128e_10b", model="standard-routing 128e", E=128,
                 arms=[dict(k=4, sqn="olmoe3_squares_s128rand4", hr="runs_heldout300b_s128rand4", color="#2563eb"), dict(k=8, sqn="olmoe3_squares_s128rand8", hr="runs_heldout300b_s128rand8", color="#ea580c")],
                 remerge=False, take=lambda: S128_TAKE),
    "mix20": dict(hrb="runs_heldout300b_mix20", start="baseline_step19074", ppl_dirs=("olmoe3_squares_mix20rand8/ppl_validation", "olmoe3_squares_mix20rand4/ppl_validation"),
                  base_runs=("olmoe3_275m_mix20_30b", "olmoe3_275m_mix20_61b", "olmoe3_275m_mix20_130b"), start_ppl="olmoe3_275m_emo_mix20_10b", model="mixed-pool EMO 512e (20% random pools)", E=512,
                  arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_mix20rand4", hr="runs_heldout300b_mix20rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_mix20rand8", hr="runs_heldout300b_mix20rand8", color="#ea580c")],
                  remerge=False, take=lambda: ""),
    "emosh4": dict(hrb="runs_heldout300b_emosh4", start="baseline_step19074", ppl_dirs=("olmoe3_squares_emosh4rand8/ppl_validation", "olmoe3_squares_emosh4rand4/ppl_validation"),   # 2026-11-19: 4 shared experts (squares_shared4.sh)
                   base_runs=("olmoe3_275m_emo_sh4_30b",), start_ppl="olmoe3_275m_emo_sh4_10b", model="EMO 512e with 4 shared experts", E=512,
                   arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_emosh4rand4", hr="runs_heldout300b_emosh4rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_emosh4rand8", hr="runs_heldout300b_emosh4rand8", color="#ea580c")],
                   remerge=False, take=lambda: ""),
    "randsel": dict(hrb="runs_heldout300b_randsel", start="baseline_step19074", ppl_dirs=("olmoe3_squares_randsel4/ppl_validation",),
                    base_runs=("olmoe3_275m_randsel_30b", "olmoe3_275m_randsel_130b"), start_ppl="olmoe3_275m_emo_randsel_10b", model="random-pool EMO 512e", E=512,
                    arms=[dict(k=4, sqn="olmoe3_squares_randsel4", hr="runs_heldout300b_randsel4", color="#2563eb"), dict(k=8, sqn="olmoe3_squares_randsel8", hr="runs_heldout300b_randsel8", color="#ea580c")],
                    remerge=False, take=lambda: RANDSEL_TAKE),
    "randsel64": dict(hrb="runs_heldout300b_randsel64", start="baseline_step19074", ppl_dirs=("olmoe3_squares_randsel64k4/ppl_validation",),
                      base_runs=("olmoe3_275m_randsel64_30b", "olmoe3_275m_randsel64_130b"), start_ppl="olmoe3_275m_emo_randsel64_10b", model="random-pool EMO 512e, pools of at least 64", E=512,
                      arms=[dict(k=4, sqn="olmoe3_squares_randsel64k4", hr="runs_heldout300b_randsel64k4", color="#2563eb"), dict(k=8, sqn="olmoe3_squares_randsel64k8", hr="runs_heldout300b_randsel64k8", color="#ea580c")],
                      remerge=False, take=lambda: RANDSEL64_TAKE),
    "emo1024h272k32": dict(hrb="runs_heldout300b_h272k32", start="emo1024h272k32_step19074", ppl_dirs=("olmoe3_squares_h272k32rand8/ppl_validation", "olmoe3_squares_h272k32rand4/ppl_validation"),
                       base_runs=("olmoe3_275m_1024e_h272_k32_emo_30b",), start_ppl="olmoe3_275m_1024e_h272_k32_emo_10b", model="EMO 1024e half-size experts, top-32", E=1024,
                       arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_h272k32rand4", hr="runs_heldout300b_h272k32rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_h272k32rand8", hr="runs_heldout300b_h272k32rand8", color="#ea580c")], remerge=False, take=lambda: H272_TAKE, sparse=True, standalone=True,
                       setup_note=" The document packs are the 512e controls' (same random split of the same documents); the expert groups are a fresh random shuffle of the 1024 experts into 8 groups of 128 "
                                  "(seed 2); the squares train at LR 4e-4 with the model's own shape (hidden 272, top-32) at expert parallelism 2 (layer 1 keeps all 1024 experts)."),
    "emo1024h272k16": dict(hrb="runs_heldout300b_h272k16", start="emo1024h272k16_step19074", ppl_dirs=("olmoe3_squares_h272k16rand8/ppl_validation", "olmoe3_squares_h272k16rand4/ppl_validation"),
                       base_runs=("olmoe3_275m_1024e_h272_k16_emo_30b",), start_ppl="olmoe3_275m_1024e_h272_k16_emo_10b", model="EMO 1024e half-size experts, top-16", E=1024,
                       arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_h272k16rand4", hr="runs_heldout300b_h272k16rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_h272k16rand8", hr="runs_heldout300b_h272k16rand8", color="#ea580c")], remerge=False, take=lambda: H272_TAKE, sparse=True, standalone=True,
                       setup_note=" The document packs are the 512e controls' (same random split of the same documents); the expert groups are a fresh random shuffle of the 1024 experts into 8 groups of 128 "
                                  "(seed 2); the squares train at LR 4e-4 with the model's own shape (hidden 272, top-16) at expert parallelism 2 (layer 1 keeps all 1024 experts)."),
    "emo2000": dict(hrb="runs_heldout300b_emo2000", start="emo2000_step19074", ppl_dirs=("olmoe3_squares_emo2000rand8/ppl_validation", "olmoe3_squares_emo2000rand4/ppl_validation"),
                    base_runs=("olmoe3_275m_2000e_emo_30b", "olmoe3_275m_2000e_emo_61b", "olmoe3_275m_2000e_emo_130b"), start_ppl="olmoe3_275m_2000e_emo_10b", model="EMO 2000e", E=2000,
                    arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_emo2000rand4", hr="runs_heldout300b_emo2000rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_emo2000rand8", hr="runs_heldout300b_emo2000rand8", color="#ea580c")],
                    remerge=False, take=lambda: EMO2000_TAKE, sparse=True, standalone=True,   # squares_big.sh emo2000 (2026-10-17): sub-model LR 4e-4, merges at 30000 / 38148 / 57221
                    setup_note=" The document packs are the 512e controls' (same random split of the same documents); the expert groups are a fresh random shuffle of the 2000 experts "
                               "into 4 groups of 500 / 8 groups of 250 (seed 2); the squares train at LR 4e-4 at expert parallelism 2 (layer 1 keeps all 2000 experts)."),
    "emo1000": dict(hrb="runs_heldout300b_emo1000", start="emo1000_step19074", ppl_dirs=("olmoe3_squares_emo1000rand8/ppl_validation", "olmoe3_squares_emo1000rand4/ppl_validation"),
                    base_runs=("olmoe3_275m_1000e_emo_30b", "olmoe3_275m_1000e_emo_61b", "olmoe3_275m_1000e_emo_130b"), start_ppl="olmoe3_275m_1000e_emo_10b", model="EMO 1000e", E=1000,
                    arms=[dict(k=4, lr="4e-4", sqn="olmoe3_squares_emo1000rand4", hr="runs_heldout300b_emo1000rand4", color="#2563eb"), dict(k=8, lr="4e-4", sqn="olmoe3_squares_emo1000rand8", hr="runs_heldout300b_emo1000rand8", color="#ea580c")],
                    remerge=False, take=lambda: EMO1000_TAKE, sparse=True,   # squares_emo1000.sh: sub-model LR 4e-4, merges at 30000 / 38148 / 57221 only
                    setup_note=" The document packs are the 512e controls' (same random split of the same documents); the expert groups are a fresh random "
                               "shuffle of the 1000 experts into 8 groups of 125 (seed 2), and the squares train at LR 4e-4, the winner of the 512e sub-model LR sweep."),
}
W3_STEPS = (66481, 116479, 166478, 216477, 247956)
RP5B_STEPS = (28611, 38148, 47685, 57221, 66757, 76293, 85833, 95369, 104905, 114441, 116479,
              123977, 133513, 143053, 152589, 162125, 171661, 181197, 190737, 200273, 209809, 219345, 228881, 238421, 247956)   # 65B ... 130B: the 130B extension (2026-11-20)
SYNC130_STEPS = (76295, 95368, 114442, 133513, 152589, 171661, 190737, 209809, 228881, 247956)   # 40B, 50B, ..., 130B: every fifth sync of the layers-1,3,5,9 runs continued to 130B (2026-11-30)
MIX20_JOINT_STEPS = (66481, 116479, 133513, 152589, 166478, 171661, 190737, 209809, 216477, 228881, 247956)   # joint points beyond 30B: 34.9B / 61B, then 87B / 113B / 130B and the 5B arm's cycle ends at 70 / 80 / ... / 120B   # cycle ends of the 4-square re-partition-every-5B arm (mixed-pool EMO 512e), in joint-equivalent steps
EMORAND_TAKE = ("Same picture as the standard model with a smaller gap: 0.03 at 20B, 0.08 at 130B (2.373 vs 2.295). Eight squares cost about "
                "twice as much (gap 0.10 at 20B, 0.15 at 130B: 2.442 vs 2.295) and, unlike the standard model's, the eight-square merge stays ahead of "
                "its best single square (2.473) at 130B.")
RANDSEL_TAKE = ("A model trained with random pools merges cheaply: four squares stay ahead of joint training until 16B and end 0.043 behind at 130B "
                "(2.397 vs 2.354; standard model 0.10, EMO 0.08); eight squares cost 0.072 (standard 0.18, EMO 0.15). Both merges stay well ahead of "
                "their best single square (2.461 / 2.513 at 130B).")
RANDSEL64_TAKE = ("With pools of at least 64 experts the four-square merge beats joint training up to 35B (2.398 vs 2.397), the only control where "
                  "that happens, and ends just 0.028 behind at 130B (2.364 vs 2.336). Eight squares cost 0.107. The smallest merge gaps of every control.")
H272_TAKE = ("Half-width experts make the random split more expensive, not cheaper, at either K. <b>Eight squares</b>: with the same total parameters as the 512e model, the "
             "merges trail their joint baselines by 0.09 / 0.11 / 0.12 (top-16: 2.501 vs 2.378 at 30B) and 0.11 / 0.12 / 0.14 (top-32: 2.508 vs 2.373) at 15.7B / 20B / 30B, "
             "against 0.08 / 0.09 / 0.10 for both the 512e model and the 1000e model. Neither merge gets back to its own 10B start model after 20B more tokens (2.501 vs "
             "2.470, 2.508 vs 2.466), whereas the full-width models end within 0.01 of theirs; the top-32 merge ends level with its best single square (2.508 vs 2.507), "
             "the top-16 merge only 0.01 ahead. <b>Four squares</b> (blue): the same ordering with smaller numbers: top-16 trails by 0.007 / 0.009 / 0.021 (2.399 vs 2.378 "
             "at 30B), top-32 by 0.020 / 0.029 / 0.036 (2.409 vs 2.373), while the 512e model's four squares at this LR trail by 0.009 at 30B and the 1000e model's are level. "
             "The ppl sets agree throughout (eight squares at 30B: 3.024 vs 2.914 and 3.043 vs 2.912; four squares: 2.925 vs 2.914 and 2.947 vs 2.912). Expert count is "
             "not what sets the merge cost, expert width is: a square of 128 (or 256) half-width experts has the capacity of 64 (128) full-width ones, and the narrower experts "
             "leave less room for the shared parameters of separately trained copies to be averaged; and the top-32 model, whose active width matches the 512e model's, "
             "is the costlier of the two at both K.")
EMO2000_TAKE = ("The 2000-expert model is the easiest of all start models to split. <b>Four squares</b> (sub-model LR 4e-4): the merge is <i>ahead</i> of joint training at every "
                "point, by 0.009 at 15.7B (2.367 vs 2.376), 0.012 at 20B (2.350 vs 2.362) and 0.012 at 30B (2.324 vs 2.336; ppl sets 2.864), where the 1000e model's "
                "four-square merge was level and the 512e model's 0.009 behind. <b>Eight squares</b>: the gap is 0.08 / 0.08 / 0.09 (2.422 vs 2.336 at 30B), the smallest "
                "eight-square gap of the full-width models (512e and 1000e: 0.10 at 30B), and the merge stays 0.03 ahead of its squares alone (2.422 vs a mean of 2.454). "
                "Across the ladder the picture is monotone in the number of full-width experts: with 512, 1000 and 2000 experts the four-square merge goes from 0.009 behind to "
                "level to 0.012 ahead, and the eight-square gap from 0.10 to 0.10 to 0.09, while halving the expert width at fixed total size moves both the other way. Every "
                "square keeps a quarter (eighth) of the experts, so the squares of a bigger model are themselves bigger models (500 or 250 experts here), and more of the "
                "start model's capacity survives the split. The 2000e merges also stay well below their 10B start model (2.429) from the first point on. "
                "Continued to 61B (window 3 on contiguous quarters of the stream, 14,815 steps per square) the four-square merge's lead over joint training grows to "
                "0.018 (2.280 vs 2.298; ppl sets 2.816 vs 2.841), while its squares alone sit at 2.342.")
EMO1000_TAKE = ("Eight squares: more experts do not make the random split cheaper. The eight-square merge of the 1000e model trails its joint baseline by 0.08 at 15.7B, "
                "0.09 at 20B and 0.10 at 30B (2.452 vs 2.350), the same gaps as the 512e model's eight squares at the same sub-model LR (0.08 / 0.09 / 0.10; "
                "2.477 vs 2.376 at 30B). The 1000e start model is 0.02 better than the 512e one (2.444 vs 2.465) and its merges keep that 0.02 lead at every "
                "point, so the merge cost is a property of the eight-way split, not of the expert count. The merge stays ahead of its squares (2.452 vs a mean "
                "of 2.476 and a best of 2.475 at 30B; 512e: 2.477 vs 2.504), and after 20B more tokens it still has not caught up with the 10B start model "
                "(2.452 vs 2.444), exactly as for 512e (2.477 vs 2.465). The ppl sets agree (merged 2.979 vs baseline 2.893 at 30B). At 10B, before any training, the "
                "untrained slices alone score 3.06 (mean of 8, best 3.056; every square has the same 0.62 handicap from losing 7/8 of the experts) and merging them "
                "back reproduces the start model exactly (2.444); the first 1.25B tokens per square recover most of that (2.547 at 15.7B). "
                "<b>Four squares</b> (blue, LR 4e-4): the merge is <i>ahead</i> of joint training at 15.7B and 20B (2.391 vs 2.397, 2.373 vs 2.379) and level at 30B "
                "(2.351 vs 2.350; ppl sets 2.874 vs 2.893, also ahead), the best result of any full-width four-square control (512e at the same LR: level at 20B, 0.009 "
                "behind at 30B). Each square sees a quarter of the tokens and keeps 250 experts; the merge is 0.05 ahead of the squares alone (2.351 vs 2.401). "
                "Continued to 61B on contiguous quarters of the stream (window 3, 14,815 steps per square) the four-square merge is still level with joint training "
                "(2.315 vs 2.313; ppl sets 2.837 vs 2.853, ahead) and 0.05 ahead of its squares alone (2.369).")
S128_TAKE = ("Fewer experts change nothing: the cost is set by the number of squares, not the number of experts. Four squares: gap 0.055 at 20B, "
             "0.13 at 130B; eight: 0.13 and 0.19. Both merges end level with their best single square.")
def random_control(which, with_charts=True, routing=True, take=None):
    """Control for a squares block: K random expert groups of equal size and documents split uniformly at random, same 300B-token
    held-out sample. Squares are scored on ALL held-out documents (a random partition gives a held-out document no 'own' square),
    so the square line is the mean of the K (plus the best one). Several arms (K = 4, 8) share the charts."""
    C = RANDOM_CONTROL[which]; R = ROOT / "sparse_experts/olmoe3_routing"; HRB = R / C["hrb"]
    arms = [dict(a, HR=R / a["hr"], SQ=ROOT / "sparse_experts" / a["sqn"]) for a in C["arms"] if (ROOT / "sparse_experts" / a["sqn"] / "groups.json").exists()]
    if not arms: return ""
    hb = lambda tag: _ce(HRB / f"{tag}/none")
    W1 = [19074, 20000, 25000, 30000, 35000, 38148]; W2 = [39073, 44073, 49073, 54073, 57221]  # 19074 = start model / untrained slices merged
    def has(a, st): return _ce(a["HR"] / f"merged_match{st}/none") is not None or any(_ce(a["HR"] / f"sub{g}_match{st}/none") is not None for g in range(a["k"]))
    steps = [19074] + [st for st in W1[1:] if not C.get("sparse") or any(has(a, st) for a in arms)] + [st for st in W2 if any(has(a, st) for a in arms)] + [st for st in W3_STEPS if any(has(a, st) for a in arms)]
    w2 = any(st in W2 for st in steps); w3 = any(st in W3_STEPS for st in steps)
    start = hb(C["start"]); ref_ppl = _ppl(ROOT / f"claude_outputs/debug_validation/ppl_validation/{C['start_ppl']}/step19074.json")
    def bppl(st):
        if st == 19074: return ref_ppl
        for d in C["ppl_dirs"]:
            for run in C["base_runs"]:
                for s_ in (st, st - 1):
                    if (ROOT / "sparse_experts" / d / run / f"step{s_}.json").exists(): return _ppl(ROOT / "sparse_experts" / d / run / f"step{s_}.json")
        return None
    b_h = [hb(f"baseline_step{st}") for st in steps]; b_p = [bppl(st) for st in steps]
    for a in arms:  # per-arm series
        hv = lambda tag, a=a: _ce(a["HR"] / f"{tag}/none")
        a["mr"] = [hv(f"merged_match{st}") for st in steps]; sq = [[hv(f"sub{g}_match{st}") for g in range(a["k"])] for st in steps]
        a["sqm"] = [sum(v) / a["k"] if all(x is not None for x in v) else None for v in sq]
        a["sqb"] = [min(x for x in v if x is not None) if any(x is not None for x in v) else None for v in sq]
        a["mp"] = [_ppl(a["SQ"] / "ppl_validation" / "merged" / f"match{st}.json") for st in steps]
        a["lab"] = (f", {a['k']} sub-models" if len(arms) > 1 else "") + (" (sub-model LR 4e-4)" if a.get("lr") == "4e-4" else ""); a["stt"] = _jload(a["SQ"] / "pack/stats.json")
        if a.get("lr") == "4e-4": a["color"] = "#0891b2" if a["k"] == 4 else "#d97706"   # the explorer's 4e-4 colours
    arms = [a for i, a in enumerate(arms) if i == 0 or any(v is not None for v in a["mr"] + a["sqm"])]  # arms without any result yet stay out of the charts
    toks = [st * 524288 / 1e9 for st in steps]; labels = [f"{t:.3g}B" for t in toks]
    end = f"{steps[-1] * 524288 / 1e9:.3g}B"; E = C["E"]; ks = " and ".join(str(a["k"]) for a in arms)   # last point with a result
    groups_txt = " / ".join(f"{a['k']} groups of {E // a['k']}" for a in arms)
    lr = next((a.get("lr") for a in arms if a.get("lr")), None)
    setup = (f"{C['model']} start model (10B) &rarr; {end}: K = {ks} random sub-models ({groups_txt} experts per layer 2&ndash;9, layer 1 whole), "
             f"sub-model LR {lr or '8e-4 (the pretraining LR)'}.")
    title = f"{C['model']}: {ks} random sub-models, 10B &rarr; {end}"
    tk = lambda: take if take is not None else C["take"]()
    if not any(v is not None for a in arms for v in a["mr"] + a["sqm"]):
        return section(title, setup, "", tk())
    if not with_charts:
        return section(title, setup, "", tk()) + (routing_similarity_section(arms[0]["SQ"], C["model"], arms[0]["k"]) if which == "std" and routing else "")
    # re-merge + re-partition at 61.1B (standard control only): the 116,479 merge re-split into new random groups, trained on to 130B
    rm_h = rm_p = rm_sq = None; a0 = arms[0]
    RM = R / "runs_heldout300b_stdremerge"; RMP = ROOT / "sparse_experts/olmoe3_squares_stdremerge/ppl_validation"
    if C.get("remerge") and RM.exists() and 116479 in steps:
        rv = lambda tag: _ce(RM / f"{tag}/none"); i0 = steps.index(116479)
        rm_h = [None] * i0 + [a0["mr"][i0]] + [rv(f"merged_match{st}") for st in steps[i0 + 1:]]
        rm_p = [None] * i0 + [a0["mp"][i0]] + [_ppl(RMP / "merged" / f"match{st}.json") for st in steps[i0 + 1:]]
        rsq = [[rv(f"sub{g}_match{st}") for g in range(4)] for st in steps[i0 + 1:]]
        rm_sq = [None] * i0 + [a0["sqm"][i0]] + [sum(v) / 4 if all(x is not None for x in v) else None for v in rsq]
        if not any(v is not None for v in rm_h[i0 + 1:]): rm_h = rm_p = rm_sq = None
    rml = lambda y, name: [{"name": name, "y": y, "color": "#7c3aed"}] if y is not None else []
    ser_m = lambda key: [{"name": "merged squares" + a["lab"], "y": a[key], **({"color": a["color"]} if a["color"] else {})} for a in arms]
    charts = CHART_CSS + line_chart(toks, [{"name": "baseline (full model, continued)", "y": b_h, "color": "#059669"}, *ser_m("mr"), *rml(rm_h, "merged squares, re-merged and re-partitioned at 61B"),
                                          {"name": "start model (10B)", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"}],
                                   title="Held-out CE (300B sample)", xlabels=labels, x_label="tokens trained")
    if any(v is not None for a in arms for v in a["mp"]):
        charts += line_chart(toks, [{"name": "baseline (full model, continued)", "y": b_p, "color": "#059669"}, *ser_m("mp"), *rml(rm_p, "merged squares, re-merged and re-partitioned at 61B"),
                                    {"name": "start model (10B)", "y": [ref_ppl] * len(toks), "const": True, "dashed": True, "color": "#64748b"}],
                             title="v3-small ppl sets, mean CE", xlabels=labels, x_label="tokens trained")
    sq_series = []
    for a in arms:
        c = {"color": a["color"]} if a["color"] else {}
        sq_series += [{"name": f"squares (mean of {a['k']}, no merge)", "y": a["sqm"], "dashed": True, **c},
                      *([{"name": "best square (no merge)", "y": a["sqb"], "color": "#db2777"}] if a is a0 else []),
                      {"name": "merged, free routing" + a["lab"], "y": a["mr"], **c}]
    charts += "<p><b>Where the merge stands against the squares</b> (each square scored on all held-out documents, mean of the K):</p>" + line_chart(toks,
        sq_series + rml(rm_h, "merged, re-partitioned at 61B") + ([{"name": "squares, re-partitioned at 61B (mean of 4)", "y": rm_sq, "color": "#7c3aed", "dashed": True}] if rm_sq is not None else [])
        + [{"name": "baseline", "y": b_h, "dashed": True, "color": "#059669"}, {"name": "start model", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"}],
        title="All held-out documents (300B sample)", xlabels=labels, x_label="tokens trained")
    return section(title, setup, charts, tk()) + (routing_similarity_section(arms[0]["SQ"], C["model"], arms[0]["k"]) if routing else "")


ROUTING_SIM_TAKE = {"olmoe3_squares_stdrand": (
    "The merged model's routing drifts slowly away from the baseline's (KL 0.16 &rarr; 0.26 over 130B) and is not "
    "aligned with its squares at all (26% of a document's routing in its most-used square; uniform would be 25%). The merge loss is not a routing "
    "story: it is the averaged shared parameters diverging.")}


def routing_similarity_section(SQ, model, k):
    """Routing of the merged random-split squares vs the continued baseline on the held-out sample across the matched checkpoints
    (routing_similarity.py): expert-set recall, KL, document-level square coverage, token-level square share. Interactive: a slider picks
    a layer (or the mean over layers) and the four panels redraw from the per-layer values stored at every checkpoint."""
    J = _jload(OUT / SQ.name / "routing_similarity.json")
    if not J or not J.get("points"): return ""
    P = J["points"]; xs = [p["tokens_b"] for p in P]; layers = [str(l) for l in J["layers"]]
    def per(getter):  # {"avg": [...], "2": [...], ...} across checkpoints
        return {lv: [getter(p, lv) for p in P] for lv in ["avg"] + layers}
    pl = lambda key: per(lambda p, lv: p["avg"][key] if lv == "avg" else p["per_layer"][lv][key])
    tok = lambda who: per(lambda p, lv: p["avg"][f"token_{who}_share"] if lv == "avg" else p["token"][who][lv]["share"])
    C0, C1, CG = _LC_COLORS[0], _LC_COLORS[1], "#64748b"
    panels = [
        dict(title="Recall: share of the baseline's expert set that the merged model also uses", ylab="recall",
             series=[dict(lab="all experts the baseline uses (&ge; 1 token)", c=C0, y=pl("recall"))]),
        dict(title="KL(baseline &#8214; merged) of the per-document routing distribution", ylab="KL (nats)",
             series=[dict(lab="KL(baseline &#8214; merged)", c=C0, y=pl("kl"))]),
        dict(title="Document-level share of routing on the document's most-used square", ylab="share",
             series=[dict(lab="merged squares", c=C0, y=pl("coverage_merged")), dict(lab="baseline", c=C1, y=pl("coverage_baseline")),
                     dict(lab=f"uniform over {k} squares", c=CG, dsh=True, const=True, y={lv: [1 / k] * len(xs) for lv in ["avg"] + layers})]),
        dict(title="Token-level share of a token's 16 experts in the document's dominant square", ylab="share",
             series=[dict(lab="merged squares", c=C0, y=tok("merged")), dict(lab="baseline", c=C1, y=tok("baseline")),
                     dict(lab=f"uniform over {k} squares", c=CG, dsh=True, const=True, y={lv: [1 / k] * len(xs) for lv in ["avg"] + layers})])]
    DR = _jload(OUT / SQ.name / "routing_drift.json")
    if DR and DR.get("points"):  # KL from the 10B start model (routing_drift.py), per model, matched to this widget's checkpoints by step
        by_step = {q["step"]: q["kl"] for q in DR["points"]}
        def drift(key):
            return {lv: [(by_step.get(p["step"], {}).get(key) or {}).get(lv) for p in P] for lv in ["avg"] + layers}
        panels.append(dict(title="KL from the 10B start model: KL(start &#8214; model) of the per-document routing distribution", ylab="KL (nats)",
                           series=[dict(lab="merged, 4 squares", c="#2563eb", y=drift("m4")), dict(lab="merged, 8 squares", c="#ea580c", y=drift("m8")),
                                   dict(lab="baseline (joint training)", c="#059669", y=drift("baseline"))]))
    spec = json.dumps({"toks": [round(x, 3) for x in xs], "layers": layers, "panels": panels})
    uid = "rs-" + SQ.name.replace("olmoe3_squares_", "")
    widget = (f'<div class="rs" id="{uid}"><div class="rs-ctl"><b>Layer</b> <input type="range" min="0" max="{len(layers)}" value="0" step="1"> '
              f'<span class="rs-lab"></span> <label style="margin-left:18px"><input type="checkbox" class="rs-fixy" checked> same y-range for every layer</label></div>'
              f'<div class="rs-panels"></div><div class="cx-tip"></div><script type="application/json">{spec}</script></div>')
    last = P[-1]; pll = last["per_layer"]
    rows = [[f"layer {l}", f(pll[str(l)]["recall"], 3), f(pll[str(l)]["kl"], 3), f(pll[str(l)]["coverage_merged"], 3), f(pll[str(l)]["coverage_baseline"], 3),
             f(last["token"]["merged"][str(l)]["share"], 3)] for l in J["layers"]]
    tbl = table(["", "recall", "KL", "coverage merged", "coverage baseline", "token share merged"], rows)
    what = (f"For every held-out document (&ge; {J['min_tokens']} tokens; {last['n_docs']:,} documents) and every partitioned layer (2&ndash;9), the "
            f"routing of the merged squares is compared with the routing of the baseline at the same matched checkpoint; at 10B both are the start model. "
            "Drag the slider to a layer, or to <i>mean</i> for the average over layers 2&ndash;9. "
            "<b>Recall</b>: the fraction of the baseline's expert set for the document (every expert "
            "that receives at least one of the document's tokens; a standard-routing document of ~1,150 tokens touches nearly all 512 experts, so this is weak) "
            "that the merged model also uses. <b>KL</b>: KL(baseline &#8214; merged) of the per-document distribution of "
            "expert selections, the merged distribution smoothed by half a count per expert (so the 10B point reads 0.003 rather than 0). <b>Document level</b>: the share "
            f"of a document's routing that falls on whichever of the {k} squares it uses most (1/{k} = no alignment). <b>Token level</b> (first 200 instances, "
            "~1,400 documents): for each token, the share of its 16 experts that belong to the document's dominant square (mean over tokens). "
            "<b>KL from the start model</b>: KL(start &#8214; model) of the same per-document routing distribution, for the merged 4 squares, the merged "
            "8 squares and the jointly trained baseline, all of which begin at the 10B checkpoint (so the 10B point is the smoothing floor, 0.003).")
    return section("Routing of the merged squares vs the baseline on the held-out sample", what,
                   RS_CSS + widget + RS_JS + "<p><b>Per layer at the last checkpoint</b> (" + f"{last['tokens_b']:.3g}B):</p>" + tbl,
                   ROUTING_SIM_TAKE.get(SQ.name, "Analysis running."))


RS_CSS = ("<style>.rs-ctl{font-size:13px;margin:4px 0 10px}.rs-ctl input[type=range]{width:260px;vertical-align:middle}.rs-ctl .rs-lab{display:inline-block;min-width:70px;font-weight:600}"
          ".rs-panels{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}.rs-panel{flex:1 1 320px;min-width:300px;max-width:520px}"
          ".rs-panel h4{margin:0 0 2px;font-size:13px;color:#334155;font-weight:600}.rs-panel svg{width:100%;height:auto;display:block}"
          ".rs-leg{font-size:12px;color:#475569;margin:0 0 4px}.rs-leg .sw{display:inline-block;width:18px;height:0;border-top:3px solid;vertical-align:middle;margin:0 4px 0 8px}</style>")
RS_JS = """<script>(function(){document.querySelectorAll('.rs').forEach(box=>{if(box.dataset.init)return;box.dataset.init=1;const D=JSON.parse(box.querySelector('script').textContent);
const rng=box.querySelector('input[type=range]'),lab=box.querySelector('.rs-lab'),fixy=box.querySelector('.rs-fixy'),panels=box.querySelector('.rs-panels'),tip=box.querySelector('.cx-tip');
const W=480,H=250,x0=50,y0=14,pw=W-64,ph=H-52;const xs=D.toks,xmn=xs[0],xmx=xs[xs.length-1];const X=v=>x0+(v-xmn)/(xmx-xmn||1)*pw;
function render(){const lv=rng.value==='0'?'avg':D.layers[rng.value-1];lab.textContent=lv==='avg'?'mean of 2\u20139':'layer '+lv;panels.innerHTML='';
D.panels.forEach(pn=>{let ymin=1e9,ymax=-1e9;const lvs=fixy.checked?Object.keys(pn.series[0].y):[lv];pn.series.forEach(s=>lvs.forEach(l=>s.y[l].forEach(v=>{if(v!=null){ymin=Math.min(ymin,v);ymax=Math.max(ymax,v)}})));
const pad=Math.max(0.005,0.08*(ymax-ymin));ymin-=pad;ymax+=pad;const Y=v=>y0+(ymax-v)/(ymax-ymin)*ph;let g='<svg viewBox="0 0 '+W+' '+H+'">';
const step0=(ymax-ymin)/4,mag=Math.pow(10,Math.floor(Math.log10(step0))),st=Math.ceil(step0/mag)*mag;const dec=st<0.01?3:2;
for(let t=Math.ceil(ymin/st)*st;t<=ymax;t+=st)g+='<line x1="'+x0+'" x2="'+(x0+pw)+'" y1="'+Y(t).toFixed(1)+'" y2="'+Y(t).toFixed(1)+'" stroke="#e5e7eb"/><text x="'+(x0-6)+'" y="'+(Y(t)+4).toFixed(1)+'" font-size="11" text-anchor="end" fill="#475569">'+t.toFixed(dec)+'</text>';
xs.forEach(v=>{if(v<15&&v>10.2)return;g+='<text x="'+X(v).toFixed(1)+'" y="'+(y0+ph+16)+'" font-size="10" text-anchor="middle" fill="#475569">'+Math.round(v)+'B</text>'});
g+='<line x1="'+x0+'" x2="'+(x0+pw)+'" y1="'+(y0+ph)+'" y2="'+(y0+ph)+'" stroke="#94a3b8"/><line x1="'+x0+'" x2="'+x0+'" y1="'+y0+'" y2="'+(y0+ph)+'" stroke="#94a3b8"/>';
g+='<text x="'+(x0+pw/2)+'" y="'+(H-4)+'" font-size="11" text-anchor="middle" fill="#475569">tokens trained</text><text transform="translate(12,'+(y0+ph/2)+') rotate(-90)" font-size="11" text-anchor="middle" fill="#475569">'+pn.ylab+'</text>';
pn.series.forEach(s=>{const y=s.y[lv];const pts=xs.map((x,i)=>y[i]==null?null:[X(x),Y(y[i])]);let d='',pen=false;pts.forEach(p=>{if(!p){pen=false;return}d+=(pen?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1);pen=true});
g+='<path d="'+d+'" fill="none" stroke="'+s.c+'" stroke-width="2"'+(s.dsh?' stroke-dasharray="5,4"':'')+'/>';if(!s.const)pts.forEach(p=>{if(p)g+='<circle cx="'+p[0].toFixed(1)+'" cy="'+p[1].toFixed(1)+'" r="2.6" fill="'+s.c+'"/>'})});
g+='<line class="vl" x1="0" x2="0" y1="'+y0+'" y2="'+(y0+ph)+'" stroke="#94a3b8" stroke-dasharray="3,3" style="display:none"/></svg>';
const div=document.createElement('div');div.className='rs-panel';div.innerHTML='<h4>'+pn.title+'</h4><div class="rs-leg">'+pn.series.map(s=>'<span class="sw" style="border-color:'+s.c+';border-style:'+(s.dsh?'dashed':'solid')+'"></span>'+s.lab).join('')+'</div>'+g;panels.appendChild(div);
const svg=div.querySelector('svg'),vl=svg.querySelector('.vl');svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect();const mx=(e.clientX-r.left)*(W/r.width);let best=0,bd=1e9;xs.forEach((x,i)=>{const dd=Math.abs(X(x)-mx);if(dd<bd){bd=dd;best=i}});
vl.setAttribute('x1',X(xs[best]));vl.setAttribute('x2',X(xs[best]));vl.style.display='block';tip.style.display='block';tip.innerHTML='<b>'+(lv==='avg'?'mean of layers 2\u20139':'layer '+lv)+' &middot; '+xs[best]+'B</b><br>'+pn.series.filter(s=>!s.const).map(s=>{const v=s.y[lv][best];return v==null?'':'<span style="color:'+s.c+'">&#9632;</span> '+s.lab+': '+v.toFixed(3)}).filter(Boolean).join('<br>');
tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY-10)+'px'});svg.addEventListener('mouseleave',()=>{tip.style.display='none';vl.style.display='none'})})}
rng.addEventListener('input',render);fixy.addEventListener('change',render);render()})})();</script>"""



def build_q3():
    body = question_card("q3")
    G = json.load(open(SQ / "groups.json")) if (SQ / "groups.json").exists() else None
    stats = json.load(open(SQO / "stats.json")) if (SQO / "stats.json").exists() else None
    body += card("info", "Plan",
        "<ol>"
        "<li><b>Split.</b> For each model, split each layer's experts into 4 spectral blocks and, using the block agreement across layers (Q2), "
        "build 4 sub-models, each owning one block per layer. Layer 1 is kept whole in every sub-model.</li>"
        "<li><b>Assign.</b> Assign the documents we are going to train on to the four sub-models: each document goes to the sub-model whose "
        "experts it routes to most.</li>"
        "<li><b>Train.</b> Train each sub-model on its own documents.</li>"
        "<li><b>Merge.</b> Merge the four sub-models back into one model: experts side by side, shared parameters averaged.</li>"
        "<li><b>Baseline.</b> The original model, continuously trained on all the documents together, without splitting into sub-models. "
        "Both routes see the same 10B tokens; the merged model is compared with the baseline at matching points of that training.</li>"
        "</ol>")
    present = ["A"] + (["B"] if (SQ.parent / "olmoe3_squares_std" / "groups.json").exists() else []) \
              + (["C"] if (ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_noemo").exists() else []) \
              + (["D"] if (ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_k8").exists() else []) \
              + (["E"] if (ROOT / "sparse_experts/olmoe3_squares_pool64or512/groups.json").exists() else [])
    body += VARIANT_CSS + card("info", "Four runs of this plan",
        '<ul class="q3index">' + "".join(f'<li><a href="#q3-{L}"><b>{L}</b> &middot; {t}</a> &mdash; {bl}</li>' for L, t, _, bl in VARIANTS if L in present)
        + "</ul><p>Each run has the same three blocks: the block-groups (stage 0), the document assignment (stage 1), and the merged squares "
        "against the continued baseline (stages 2&ndash;4) with the piecewise diagnostic.</p>")
    # ---- A: EMO 512e, k = 4 ----
    inner = ""
    if G:
        inner += section("Stage 0: the four block-groups",
            "Number of experts per group in each layer. The last column is how often a document's block in that layer agrees with its "
            "layer-9 block (the Q2 alignment used to match blocks across layers).",
            _groups_table(G, 4),
            "Groups are uneven (97&ndash;162 experts per layer), so the four sub-models differ in size; layer 1 keeps all 512 experts in every group.")
    if stats:
        inner += section("Stage 1: assigning the next 10B tokens",
            "Every document of the 10B&ndash;20B training window routed through the full model; in-group share = the fraction of its top-16 selections "
            "(layers 2&ndash;9) that fall on its group's experts.",
            _assign_table(stats, 4) + "<p>In-group share by layer: " + ", ".join(f"L{l} {v:.2f}" for l, v in stats["in_group_share_by_layer"].items()) + "</p>",
            f"{stats['n_docs']:,} documents, {stats['n_tokens']/1e9:.2f}B tokens. Token-weighted, {100*stats['in_group_share_token_weighted']:.0f}% of the "
            f"selections a sub-model's documents make are inside its own expert group.")
    else:
        inner += card("warn", "Stage 1", "<p>Assignment pass running.</p>")
    inner += squares_results()
    body += variant("A", inner)
    # ---- B: standard MoE, k = 4 ----
    Gs = SQ.parent / "olmoe3_squares_std" / "groups.json"; Ss = OUT / "olmoe3_squares_std" / "stats.json"
    std_stats_src = ROOT / "sparse_experts/olmoe3_squares_std/pack/stats.json"
    if std_stats_src.exists():
        (OUT / "olmoe3_squares_std").mkdir(parents=True, exist_ok=True)
        if not Ss.exists() or Ss.stat().st_mtime < std_stats_src.stat().st_mtime: Ss.write_text(std_stats_src.read_text())
    if Gs.exists():
        G2 = json.load(open(Gs))
        inner = section("Stage 0: the four block-groups",
            "Same spectral blocks and layer-9 alignment as in A, on the standard-routing model (olmoe3_275m_10b).",
            _groups_table(G2, 4),
            "The blocks are token-level (Q1): a document spreads its selections over the four groups almost in proportion to their size.")
        if Ss.exists():
            inner += section("Stage 1: assigning the next 10B tokens",
                "Documents were assigned by routing mass <em>per expert</em> of each group (selections on the group divided by its expert count). "
                "The raw count used in A is degenerate here: it sends 99% of the documents to the two biggest blocks, because every document routes to "
                "the groups in proportion to their size. On the EMO model the per-expert rule changes the group shares only slightly (21/35/26/18% vs "
                "23/40/15/22%) and the in-group share not at all (0.50 vs 0.51).",
                _assign_table(json.load(open(Ss)), 4),
                "Even with the per-expert rule only 27% of a document's selections fall inside its own group (52% for EMO): the standard model's "
                "documents are not tied to a block.")
        inner += std_window2()
        body += variant("B", inner)
    # ---- C: EMO squares without the EMO loss ----
    if (ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_noemo").exists():
        inner = card("info", "Setup", "<p>Same EMO 512e partition, document assignment and sliced start checkpoints as A (stages 0 and 1 are identical), but the four "
                     "sub-models and the post-merge 0.5B finetune train with plain top-16 routing (no per-document pool rule, instance-level load "
                     "balancing). Compared against the same EMO baseline as A.</p>")
        inner += squares_results(HELD=ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_noemo", PPL=ROOT / "sparse_experts/olmoe3_squares_noemo/ppl_validation", SQO=OUT / "olmoe3_squares_noemo",
                                 start="emo_step19074", start_ppl="olmoe3_275m_emo_10b", base_runs=("olmoe3_275m_emo_20b_1node",), label="",
                                 take_main="Dropping the EMO loss from the sub-models changes nothing: the merge beats the baseline only at 5% (2.415 vs 2.455), "
                                           "ends 0.15 above it (2.549 vs 2.398; A: 2.557) and finetunes back to 2.422 (A: 2.434).", take_pw="")
        body += variant("C", inner)
    # ---- D: EMO, k = 8 ----
    if (ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_k8").exists():
        G8 = json.load(open(ROOT / "sparse_experts/olmoe3_squares_k8/groups.json")) if (ROOT / "sparse_experts/olmoe3_squares_k8/groups.json").exists() else None
        inner = section("Stage 0: the eight block-groups",
            "Same stages as A on the EMO 512e model, with each layer's experts split into 8 spectral blocks instead of 4 (layer 1 kept whole), so each "
            "sub-model owns about an eighth of the experts and trains on about an eighth of the tokens. Compared against the same EMO baseline as A.",
            _groups_table(G8, 8) if G8 else "",
            "Blocks of 46&ndash;84 experts per layer; the agreement with layer 9 is lower than at k = 4.")
        k8_stats = ROOT / "sparse_experts/olmoe3_squares_k8/pack/stats.json"
        if k8_stats.exists():
            st = json.load(open(k8_stats))
            inner += section("Stage 1: assigning the next 10B tokens", "Raw-count assignment as in A.", _assign_table(st, 8),
                             f"Token-weighted, {100*st['in_group_share_token_weighted']:.0f}% of the selections a sub-model's documents make are inside its own expert group.")
        inner += squares_results(HELD=ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_k8", PPL=ROOT / "sparse_experts/olmoe3_squares_k8/ppl_validation", SQO=OUT / "olmoe3_squares_k8",
                                 start="emo_step19074", start_ppl="olmoe3_275m_emo_10b", base_runs=("olmoe3_275m_emo_20b_1node",), label="",
                                 take_main="With eight sub-models the merge is worse at every point: it never beats the baseline (2.442 vs 2.455 at 5%) and ends "
                                           "0.19 above it (2.587 vs 2.398; A with four: 2.557). Finetuning brings it to 2.445 / 2.444, close to A's 2.434 / 2.433.", take_pw="")
        body += variant("D", inner)
    # ---- E: pool-{64,512} arm, k = 4 ----
    if (ROOT / "sparse_experts/olmoe3_squares_pool64or512/groups.json").exists():
        body += variant("E", squares_block("pool64or512", "olmoe3_275m_emo_pool64or512_10b", "olmoe3_275m_emo_pool64or512_10b", "olmoe3_275m_pool64or512_20b_1node",
            take_main="Same shape as A: the merged model beats the baseline only at 5% (2.425 vs 2.457) and then drifts up while the baseline keeps "
                      "improving, ending 0.14 above it (2.535 vs 2.397), a slightly smaller gap than A's 0.16; finetuning brings it to 2.428 / 2.426.",
            take_pw="As in A, the squares on their own track and then beat the baseline (2.376 vs 2.397 at 100%), so the loss is in averaging the "
                    "diverged shared parameters, not in the partition or the sub-models.",
            stage1_take="46% of the selections a sub-model's documents make fall inside its own group (52% for the uniform-pool model in A)."))
    body += card("info", "Random-partition controls", "<p>The random-expert-group / random-document-split controls of these models (and of the 128-expert and "
                "random-pool models) have moved to <b>Q5</b>.</p>")
    return body


HELD = ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b"; PPL = ROOT / "sparse_experts/olmoe3_squares/ppl_validation"
MATCH = [(19074, "match19074"), (20000, "match20000"), (25000, "match25000"), (30000, "match30000"), (35000, "match35000"), (38148, "match38148")]  # 19074 = the untrained slices merged (0%)


ROBUST_NOTE = []


def _jload(f):
    """json.load that returns None for a missing or partially written file (drivers write results while the report builds)."""
    try: return json.load(open(f))
    except (FileNotFoundError, json.JSONDecodeError): return None


def _ce(d):
    """mean CE of a held-out pass; if non-finite (a few documents blew up), fall back to the token-weighted CE over
    documents with finite CE < 10 and record the note (the std baseline finetune hit this: 31 of 56,547 docs)."""
    f = d / "meta.json"
    if not f.exists(): return None
    ce = json.load(open(f))["mean_ce"]
    if ce == ce and ce < 50: return ce
    import numpy as np
    s = np.load(d / "doc_stats.npz"); dc = s["ce_sum"] / np.maximum(s["ce_len"], 1); ok = np.isfinite(dc) & (dc < 10)
    ROBUST_NOTE.append(f"{d.parent.name}/{d.name}: {int((~ok).sum())} of {len(dc):,} documents non-finite or CE &gt; 10; number shown excludes them ({100*s['ce_len'][ok].sum()/s['ce_len'].sum():.2f}% of tokens kept)")
    return float(s["ce_sum"][ok].sum() / s["ce_len"][ok].sum())


def _ppl(f):
    if not f.exists(): return None
    d = json.load(open(f))["per_set"]; return sum(v["CE loss"] for v in d.values()) / len(d)


CHART_JS = """<script>(function(){function init(w){const d=JSON.parse(w.dataset.chart);const svg=w.querySelector('svg');const tip=w.querySelector('.lc-tip');const vl=w.querySelector('.lc-vline');
const px=i=>d.x0+(d.xs[i]-d.xmin)/(d.xmax-d.xmin)*d.pw;
svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect();const mx=(e.clientX-r.left)*(d.W/r.width);let best=0,bd=1e9;d.xs.forEach((x,i)=>{const dd=Math.abs(px(i)-mx);if(dd<bd){bd=dd;best=i;}});
vl.setAttribute('x1',px(best));vl.setAttribute('x2',px(best));vl.style.display='block';
tip.style.display='block';tip.innerHTML='<b>'+d.xlab[best]+'</b><br>'+d.series.map(s=>{const v=s.y[best];return v==null?'':'<span style="color:'+s.c+'">&#9632;</span> '+s.n+': '+v.toFixed(3);}).filter(t=>t).join('<br>');
const tx=(e.clientX-r.left),ty=(e.clientY-r.top);tip.style.left=(tx+14)+'px';tip.style.top=(ty-10)+'px';});
svg.addEventListener('mouseleave',()=>{tip.style.display='none';vl.style.display='none';});}
document.querySelectorAll('.lc').forEach(init);})();</script>"""
CHART_CSS = "<style>.lc{position:relative;display:inline-block;vertical-align:top;margin:4px 10px 8px 0}.lc svg{max-width:100%;height:auto;font-family:inherit}.lc .lc-tip{display:none;position:absolute;background:#fff;border:1px solid #cbd5e1;border-radius:4px;padding:6px 8px;font-size:12px;pointer-events:none;box-shadow:0 2px 6px rgba(0,0,0,.12);white-space:nowrap;z-index:5}.lc .lc-title{font-size:13px;font-weight:600;margin:0 0 2px 44px}</style>"
SUBNAV_JS = """<script>
// Sub-navigation: only the top level of each tab (direct cards, and the A-D experiment banners of Q3), not every nested card.
buildSubnav = function(id) {
  const sec = document.getElementById(id), sub = document.getElementById('subnav'); sub.innerHTML = ''; if (!sec) return;
  const add = (el, text) => { if (!el.id) el.id = id + '--' + slug(text); const a = document.createElement('a'); a.href = '#' + el.id; a.textContent = text;
    a.addEventListener('click', e => { e.preventDefault(); el.scrollIntoView({behavior:'smooth', block:'start'}); }); sub.appendChild(a); };
  sec.querySelectorAll(':scope > .card > h3, :scope > .variant > h2').forEach(h => {
    if (h.tagName === 'H2') { const b = h.querySelector('.vb'); add(h.parentElement, (b ? b.textContent + ' \u00b7 ' : '') + h.textContent.replace(b ? b.textContent : '', '').trim()); }
    else add(h, h.textContent); });
};
show(location.hash && document.getElementById(location.hash.slice(1)) ? location.hash.slice(1) : 'overview');
</script>"""
_LC_COLORS = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2"]


def line_chart(xs, series, *, title="", y_label="CE", x_label="progress through the 10B tokens", xfmt=lambda v: f"{v:.0f}%", W=480, H=280, xlabels=None, shade=None, yrange=None, fs=1.0, legend_on=True, yfmt="{:.2f}", logticks=None):
    """Interactive line chart (inline SVG; hovering shows every series' value at the nearest x).
    xs: x values; series: dicts(name, y=list with None for missing, dashed=False, const=False (horizontal reference line), color);
    xlabels: explicit tick labels; shade=(x_from, label) tints the plot area from x_from rightwards (e.g. a finetuning stage);
    a list of (x_from, x_to, label) tints bounded bands."""
    import math
    F = lambda v: f"{v * fs:.1f}"   # fs: font / stroke scale (presentation plots use 2x)
    x0, y0, pw, ph = round(46 * fs), round(14 * fs), W - round(72 * fs), H - round(52 * fs)   # 26px right margin so the last x label is not clipped
    ys = [v for s_ in series for v in s_["y"] if v is not None]
    if not ys: return ""
    ymin, ymax = min(ys), max(ys); pad = max(0.02, 0.08 * (ymax - ymin)); ymin -= pad; ymax += pad
    if yrange: ymin, ymax = yrange   # shared axis across panels
    if logticks: ymin, ymax = min(ys) / 1.12, max(ys) * 1.12   # log y axis with these ticks
    xmin, xmax = min(xs), max(xs)
    if xmax == xmin: xmax = xmin + 1
    X = lambda v: x0 + (v - xmin) / (xmax - xmin) * pw
    Y = (lambda v: y0 + math.log(ymax / v) / math.log(ymax / ymin) * ph) if logticks else (lambda v: y0 + (ymax - v) / (ymax - ymin) * ph)
    labels = xlabels or [xfmt(v) for v in xs]
    g = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for band in ([shade] if shade and not isinstance(shade, list) else (shade or [])):
        if len(band) == 3:  # (x_from, x_to, label): a bounded band, padded a little so the end points sit inside it
            xa, xb = X(band[0]) - 5, min(X(band[1]) + 8, x0 + pw)
        else:  # (x_from, label): from x_from (half-way to the previous x) to the right edge
            xa = (X(band[0]) + X(max(v for v in xs if v < band[0]))) / 2 if any(v < band[0] for v in xs) else X(band[0]); xb = x0 + pw
        g.append(f'<rect x="{xa:.1f}" y="{y0}" width="{xb-xa:.1f}" height="{ph}" fill="#f1f5f9"/>'
                 f'<text x="{(xa+xb)/2:.1f}" y="{y0+11}" font-size="{F(10)}" text-anchor="middle" fill="#64748b">{band[-1]}</text>')
    step = (ymax - ymin) / 4
    mag = 10 ** math.floor(math.log10(step)); step = math.ceil(step / mag) * mag
    t = math.ceil(ymin / step) * step
    ticks = [v for v in logticks if ymin <= v <= ymax] if logticks else []
    while not logticks and t <= ymax: ticks.append(t); t += step
    for t in ticks:
        g.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e5e7eb"/><text x="{x0-6*fs:.1f}" y="{Y(t)+4*fs:.1f}" font-size="{F(11)}" text-anchor="end" fill="#475569">{yfmt.format(t)}</text>')
    for v, lab in zip(xs, labels):
        g.append(f'<text x="{X(v):.1f}" y="{y0+ph+16*fs:.1f}" font-size="{F(11)}" text-anchor="middle" fill="#475569">{lab}</text>')
    g.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{y0+ph}" y2="{y0+ph}" stroke="#94a3b8"/><line x1="{x0}" x2="{x0}" y1="{y0}" y2="{y0+ph}" stroke="#94a3b8"/>')
    g.append(f'<text x="{x0+pw/2:.0f}" y="{H-4*fs:.1f}" font-size="{F(11)}" text-anchor="middle" fill="#475569">{x_label}</text>')
    g.append(f'<text transform="translate({12*fs:.0f},{y0+ph/2:.0f}) rotate(-90)" font-size="{F(11)}" text-anchor="middle" fill="#475569">{y_label}</text>')
    data = {"W": W, "x0": x0, "pw": pw, "xmin": xmin, "xmax": xmax, "xs": xs, "xlab": labels, "series": []}
    legend = []
    for i, s_ in enumerate(series):
        c = s_.get("color") or _LC_COLORS[i % len(_LC_COLORS)]; dash = ' stroke-dasharray="2,3"' if s_.get("dotted") else (' stroke-dasharray="5,4"' if s_.get("dashed") else "")
        y = s_["y"]
        if s_.get("const"):
            v = next((v for v in y if v is not None), None)
            if v is None: continue
            g.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{c}" stroke-width="{F(1.6)}"{dash}/>')
            y = [v] * len(xs)
        else:
            pts = [(X(x), Y(v)) for x, v in zip(xs, y) if v is not None]
            segs, cur = [], []  # a None breaks the line (a series may hold several separate branches) unless the series says gap=True
            for x, v in zip(xs, y):
                if v is None and not s_.get("gap"): segs.append(cur); cur = []
                elif v is not None: cur.append((X(x), Y(v)))
            segs.append(cur)
            for seg in segs:
                if len(seg) > 1: g.append(f'<polyline fill="none" stroke="{c}" stroke-width="{F(2)}"{dash} points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in seg) + '"/>')
            for a, b in pts: g.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{F(3.2)}" fill="{c}"/>')
        data["series"].append({"n": s_["name"], "y": y, "c": c})
        legend.append(f'<span style="display:inline-block;margin-right:{10*fs:.0f}px"><span style="display:inline-block;width:{18*fs:.0f}px;border-top:{2*fs:.0f}px {"dotted" if s_.get("dotted") else ("dashed" if s_.get("dashed") else "solid")} {c};vertical-align:middle"></span> {s_["name"]}</span>')
    g.append(f'<line class="lc-vline" x1="0" x2="0" y1="{y0}" y2="{y0+ph}" stroke="#94a3b8" stroke-dasharray="2,3" style="display:none"/></svg>')
    payload = html.escape(json.dumps(data), quote=True)
    return (f'<div class="lc" data-chart="{payload}">{f'<div class="lc-title">{title}</div>' if title else ''}' + "".join(g)
            + (f'<div style="font-size:{12*fs:.0f}px;margin-left:{44*fs:.0f}px">{"".join(legend)}</div>' if legend_on else "") + '<div class="lc-tip"></div></div>')


EMO_TAKE = ("The merged model beats the baseline only at 5% (2.424 vs 2.455) and then falls behind monotonically, ending 0.16 above it "
            "(2.557 vs 2.398) and 0.10 above the start model on the held-out sample; the v3-small sets tell the same story. Finetuning the merge "
            "closes most of the gap (2.434 after 0.5B, 2.433 after 1B, vs the baseline's 2.396 / 2.395); the second 0.5B adds nothing. Retraining "
            "only the routers (orange) recovers about half of it (2.476, then 2.474), so roughly half of the merge loss is router mismatch that the "
            "routers can fix on their own, and the other half sits in the averaged non-router weights and needs the full model to train. "
            "Freezing the routers during square training (purple) changes nothing: the merged curve is identical to three decimals at every point "
            "(2.423 / 2.477 / 2.515 / 2.544 / 2.557 vs 2.424 / 2.478 / 2.513 / 2.543 / 2.557), so the squares' router updates are not what breaks the "
            "merge; with the routers fixed, the whole loss is the averaged non-router weights. Replacing the spectral expert groups by random "
            "equal ones while keeping the same documents (teal) costs a further 0.02 at every point (2.451 &rarr; 2.576 vs 2.424 &rarr; 2.557): the "
            "routing-based grouping helps a little, but most of the merge loss is there with any grouping. The opposite swap settles the question: "
            "keeping the spectral groups but giving every square a random equal quarter of the documents (pink) removes the degradation entirely, "
            "the merge improving through the window (2.449 &rarr; 2.420 at 100%, 0.02 above the baseline's 2.398) where the main run climbs to 2.557. "
            "Block A's merge fails because of the routing-based document assignment, which sends each square a skewed slice of the data and pulls "
            "the averaged shared weights apart, not because of the expert grouping.")
EMO_PW_TAKE = ("The squares on their own track the baseline the whole way and end slightly below it (2.383 vs 2.398 at 100%), while the merged "
            "model drifts up to 2.557. Only at 5% is merging a gain (2.424 vs 2.509 piecewise): the four copies of the shared parameters are still "
            "nearly identical, so averaging is free and routing across groups adds experts. From 31% on, averaging diverged shared parameters is "
            "what costs, and the damage is concentrated on group 0, the code group: its own square improves from 1.56 to 1.45 while the merged "
            "model on the same documents worsens from 1.53 to 1.92. The partition and the sub-models are not the problem; averaging is.")
STD_TAKE = ("The standard merge never beats its baseline: 2.482 vs 2.436 at 5%, then flat around 2.46 while the baseline keeps improving to 2.374, "
            "ending 0.09 behind. Unlike EMO it does not degrade with more separate training.")
STD_PW_TAKE = ("For the standard model the squares themselves are the problem: on their own they start far behind (2.614 at 5% vs the start "
            "model's 2.441) and only get back to the start model by 100% (2.448), never near the baseline (2.374), because a quarter of "
            "token-level experts cannot serve a group's documents. Merging costs almost nothing here (2.463 at 100% vs 2.448 piecewise), the "
            "reverse of the EMO case, and is a gain early on while the squares are still weak.")


ROUTER_LR_TAKE = "<p><b>Takeaway.</b> Sticking to the original learning rate is best: 8e-4 and 2e-3 tie, and every other value is worse.</p>"


def squares_results(HELD=HELD, PPL=PPL, SQO=SQO, start="emo_step19074", start_ppl="olmoe3_275m_emo_10b", base_runs=("olmoe3_275m_emo_20b", "olmoe3_275m_emo_20b_filler", "olmoe3_275m_emo_20b_1node"), label="", take_main=EMO_TAKE, take_pw=EMO_PW_TAKE):
    ref_none = _ce(HELD / f"{start}/none")
    ref_ppl = _ppl(ROOT / f"claude_outputs/debug_validation/ppl_validation/{start_ppl}/step19074.json")
    xs, b_h, m_h, b_p, m_p = [], [], [], [], []
    for step, name in MATCH:
        frac = 100 * (step - 19074) / 19074; xs.append(round(frac))
        b_h.append(_ce(HELD / f"baseline_step{step}/none")); m_h.append(_ce(HELD / f"merged_{name}/none"))
        b_p.append(ref_ppl if step == 19074 else next((_ppl(PPL / run / f"step{s}.json") for run in base_runs for s in (step, step - 1) if (PPL / run / f"step{s}.json").exists()), None))  # final ckpt is step38147
        m_p.append(_ppl(PPL / "merged" / f"{name}.json"))
    have = any(v is not None for v in b_h + m_h)
    # post-merge finetuning: +0.5B tokens (steps 38548-39502) for the 100% merge and, for fairness, for the baseline -> right-most point
    ft = {tag: (_ce(HELD / f"{tag}_rerun/none") if (HELD / f"{tag}_rerun/none/meta.json").exists() else _ce(HELD / f"{tag}/none")) for tag in ("baseline_ft", "merged_ft")}  # a rerun pass supersedes a pass with blown-up documents
    ppl_ft = {}
    for r in PPL.glob("*_ft"):
        if (r / "step39502.json").exists(): ppl_ft["merged_ft" if "merged" in r.name else "baseline_ft"] = _ppl(r / "step39502.json")
    # second finetuning stage (+1B total): steps 39502 -> 40456
    ft2 = {tag: _ce(HELD / f"{tag}2/none") for tag in ("baseline_ft", "merged_ft")}
    for r in PPL.glob("*_ft2"):
        if (r / "step40456.json").exists(): ppl_ft["merged_ft2" if "merged" in r.name else "baseline_ft2"] = _ppl(r / "step40456.json")
    has_ft = any(v is not None for v in ft.values()) or bool(ppl_ft)
    has_ft2 = any(v is not None for v in ft2.values()) or any(k.endswith("_ft2") for k in ppl_ft)
    extra_x = ([125] if has_ft else []) + ([150] if has_ft2 else []); extra_lab = (["+0.5B ft"] if has_ft else []) + (["+1B ft"] if has_ft2 else [])
    xs_all = xs + extra_x; labels = [f"{v}%" for v in xs] + extra_lab
    shade = (125, "finetuned on 0.5B / 1B more tokens" if has_ft2 else "finetuned 0.5B") if has_ft else None
    def ext(y, v1, v2): return y + ([v1] if has_ft else []) + ([v2] if has_ft2 else [])
    # router-only finetune of the 100% merge (block A): a third line that starts at the merged 100% point
    rft = {tag: _ce(HELD / f"merged_{tag}/none") for tag in ("rft", "rft2")}
    rft_ppl = {tag: _ppl(PPL / f"olmoe3_275m_emo_merged_{tag}" / f"step{st}.json") for tag, st in (("rft", 39502), ("rft2", 40456))}
    has_rft = any(v is not None for v in rft.values()) or any(v is not None for v in rft_ppl.values())
    def rline(m, a, b):
        if not has_rft: return []
        y = [None] * (len(xs) - 1) + [m[-1]] + ([a] if has_ft else []) + ([b] if has_ft2 else [])
        return [{"name": "merged squares, router-only finetune", "y": y, "color": "#d97706"}]
    # frozen-router squares (block A only): same partition / assignment / start, routers at LR 0, merged at the same points, no finetuning
    FRZ_H = ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_frz"; FRZ_P = ROOT / "sparse_experts/olmoe3_squares_frz/ppl_validation"
    frz_h = [m_h[0]] + [_ce(FRZ_H / f"merged_{name}/none") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    frz_p = [m_p[0]] + [_ppl(FRZ_P / "merged" / f"{name}.json") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    has_frz = any(v is not None for v in frz_h[1:] + frz_p[1:])
    # random equal-size expert groups with block A's routing-based document assignment (block A only)
    RX_H = ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_rndexp"; RX_P = ROOT / "sparse_experts/olmoe3_squares_rndexp/ppl_validation"
    rx_h = [m_h[0]] + [_ce(RX_H / f"merged_{name}/none") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    rx_p = [m_p[0]] + [_ppl(RX_P / "merged" / f"{name}.json") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    has_rx = any(v is not None for v in rx_h[1:] + rx_p[1:])
    # block A's spectral expert groups with a random equal document split (block A only)
    RD_H = ROOT / "sparse_experts/olmoe3_routing/runs_heldout20b_rnddoc"; RD_P = ROOT / "sparse_experts/olmoe3_squares_rnddoc/ppl_validation"
    rd_h = [m_h[0]] + [_ce(RD_H / f"merged_{name}/none") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    rd_p = [m_p[0]] + [_ppl(RD_P / "merged" / f"{name}.json") for _, name in MATCH[1:]] if HELD.name == "runs_heldout20b" else []
    has_rd = any(v is not None for v in rd_h[1:] + rd_p[1:])
    def fline(y, rx=None, rd=None):
        out = [{"name": "merged squares, routers frozen", "y": y + [None] * (len(xs_all) - len(y)), "color": "#7c3aed"}] if has_frz else []
        if has_rx and rx is not None: out.append({"name": "merged squares, random equal expert groups (same documents)", "y": rx + [None] * (len(xs_all) - len(rx)), "color": "#0891b2"})
        if has_rd and rd is not None: out.append({"name": "merged squares, same expert groups, random equal documents", "y": rd + [None] * (len(xs_all) - len(rd)), "color": "#db2777"})
        return out
    charts = ""
    if have:
        charts = CHART_CSS + line_chart(xs_all, [{"name": "baseline (full model, continued)", "y": ext(b_h, ft["baseline_ft"], ft2["baseline_ft"])}, {"name": "merged squares", "y": ext(m_h, ft["merged_ft"], ft2["merged_ft"])},
                                                *fline(frz_h, rx_h, rd_h), *rline(m_h, rft["rft"], rft["rft2"]),
                                                {"name": "start model (step 19,074)", "y": [ref_none] * len(xs_all), "const": True, "dashed": True, "color": "#64748b"}],
                                       title="Held-out CE (20B window, 65M tokens)", xlabels=labels, shade=shade)
        if any(v is not None for v in b_p + m_p):
            charts += line_chart(xs_all, [{"name": "baseline (full model, continued)", "y": ext(b_p, ppl_ft.get("baseline_ft"), ppl_ft.get("baseline_ft2"))}, {"name": "merged squares", "y": ext(m_p, ppl_ft.get("merged_ft"), ppl_ft.get("merged_ft2"))},
                                          *fline(frz_p, rx_p, rd_p), *rline(m_p, rft_ppl["rft"], rft_ppl["rft2"]),
                                          {"name": "start model (step 19,074)", "y": [ref_ppl] * len(xs_all), "const": True, "dashed": True, "color": "#64748b"}],
                                 title="v3-small ppl sets, mean CE", xlabels=labels, shade=shade)
    ft_html = ""
    if has_frz:
        chk = {st: _jload(ROOT / f"sparse_experts/olmoe3_squares_frz/logs/check_frozen_match{st}.json") for st, _ in MATCH[1:]}
        okc = ["yes" if (c or {}).get("ok") else ("no" if c else "&ndash;") for c in chk.values()]
        ft_html += ("<p><b>Routers frozen</b> (purple): the same four sub-models, same documents and same sliced start checkpoints, but every "
                    "routed-expert router (all nine MoE layers) trains at learning rate 0, so routing is fixed to the start model's throughout; "
                    "everything else trains as in the main run. Merged at the same points; no finetuning stage. Sanity check per merged point "
                    "(merged routers bit-identical to the start model's, experts changed): " + ", ".join(f"{st} {o}" for st, o in zip([s for s, _ in MATCH[1:]], okc)) + ".</p>")
    if has_rx:
        ft_html += ("<p><b>Random equal expert groups</b> (teal): the same documents as the main run (each document still goes to the square that "
                    "block A assigned it to by routing), but the four squares' expert groups are random and equal (128 per layer 2&ndash;9, layer 1 whole) "
                    "instead of the spectral block-groups, with start checkpoints sliced along those random groups. Everything else as the main run; "
                    "merged and evaluated at the same points; no finetuning stage.</p>")
    if has_rd:
        ft_html += ("<p><b>Random equal documents</b> (pink): the same four sub-models as the main run (block A's spectral expert groups and sliced start "
                    "checkpoints), but every document of the window goes to a uniformly random square (the random equal packs of the Q5 controls, about "
                    "2.5B tokens each) instead of the square its routing picked. Everything else as the main run; merged and evaluated at the same points; "
                    "no finetuning stage.</p>")
    if has_ft:
        ft_html += ("<p><b>Finetuning</b> (shaded): the 100% merged model (Adam moments merged like the weights) and the baseline each trained on the same "
                   "0.5B more tokens (steps 38,548&ndash;39,502) at the same constant LR" + (", then on a further 0.5B (steps 39,502&ndash;40,456; 1B in total)" if has_ft2 else "")
                   + ". The held-out sample is steps 38,148&ndash;38,547 of the stream, so no finetuning token is in it."
                   + (" <b>Router-only finetune</b> (orange): the same tokens and LR from the 100% merge, but only the routed-expert routers "
                      "train (every other parameter at LR 0; verified after each stage by comparing the checkpoints tensor by tensor).</p>" if has_rft else "</p>"))
    if has_rft:
        rows = []
        for lr in ("2e-4", "8e-4", "2e-3", "4e-3", "8e-3", "1.6e-2"):
            tag, run, chk = ("merged_rft", "olmoe3_275m_emo_merged_rft", "check_rft.json") if lr == "8e-4" else (f"merged_rft_lr{lr}", f"olmoe3_275m_emo_merged_rft_lr{lr}", f"check_rft_lr{lr}.json")
            h = _ce(HELD / f"{tag}/none"); pp = _ppl(PPL / run / "step39502.json"); c = _jload(ROOT / "sparse_experts/olmoe3_squares/logs" / chk)
            if h is not None or pp is not None: rows.append((lr, h, pp, None if c is None else c.get("ok")))
        if len(rows) > 1:
            f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"; best = min((r[1] for r in rows if r[1] is not None), default=None)
            tr = "".join(f"<tr><td>{lr}</td><td>{('<b>%s</b>' % f3(h)) if h == best else f3(h)}</td><td>{f3(pp)}</td><td>{'yes' if ok else ('no' if ok is False else '&ndash;')}</td></tr>" for lr, h, pp, ok in rows)
            ref = (f"<tr><td colspan=4 style='color:#64748b'>reference: merged 100% without finetuning {f3(m_h[-1] if m_h else None)} / {f3(m_p[-1] if m_p else None)}; "
                   f"full finetune +0.5B {f3(ft['merged_ft'])} / {f3(ppl_ft.get('merged_ft'))}; baseline +0.5B {f3(ft['baseline_ft'])} / {f3(ppl_ft.get('baseline_ft'))}</td></tr>")
            ft_html += ("<p><b>Router-only finetune, learning-rate sweep</b> (+0.5B, same start, same tokens; the pretraining LR is 8e-4). Only 2.95M "
                        "of the 2.6B parameters train, but Adam moves each weight by about the LR per step whatever the gradient, so the question is "
                        "how far the routers may move before routing drifts.</p>"
                        "<table style='border-collapse:collapse;font-size:13px'><tr><th style='text-align:left;padding:2px 10px'>LR</th><th style='padding:2px 10px'>held-out CE</th>"
                        "<th style='padding:2px 10px'>v3-small CE</th><th style='padding:2px 10px'>only routers changed</th></tr>" + tr.replace("<td>", "<td style='padding:2px 10px;text-align:center'>") + ref + "</table>" + ROUTER_LR_TAKE)
    intro = ("<b>Held-out CE</b>: mean token cross-entropy of 7,991 unseen instances (65.5M tokens) from the 20B&ndash;30B window of the training "
             "stream, which neither the baseline nor the sub-models see. <b>v3-small ppl sets</b>: OLMo-core's 11 validation sets, mean CE over sets. "
             "Baseline = the full model continued from step 19,074 on the same 10B tokens; merged = the four sub-models at the same fraction of "
             "progress, experts concatenated and shared parameters averaged with token-share weights. Hover over a plot for the values.")
    take = take_main if have else "Baseline and merged evaluations are pending."
    if ROBUST_NOTE: take += " <b>Caveat:</b> " + "; ".join(ROBUST_NOTE) + "."; ROBUST_NOTE.clear()
    out = section(f"Stages 2&ndash;4: merged squares vs continued baseline{label}", intro, charts + ft_html, take)
    # piecewise diagnostic: each held-out document scored by its own square, no merge
    pw = {name: json.load(open(SQO / f"piecewise_{name}.json")) for _, name in MATCH if (SQO / f"piecewise_{name}.json").exists() and json.load(open(SQO / f"piecewise_{name}.json")).get("piecewise")}
    if pw:
        pxs = [round(100 * (int(n[5:]) - 19074) / 19074) for n in pw]
        D = list(pw.values()); K = len(D[0]["docs_per_group"])
        avg = line_chart(pxs, [{"name": "piecewise (own square, no merge)", "y": [d["piecewise"] for d in D]},
                               {"name": "merged, free routing", "y": [d.get(f"merged_{d['name']}") for d in D]},
                               {"name": "baseline", "y": [d.get("baseline") for d in D], "dashed": True, "color": "#059669"},
                               {"name": "start model", "y": [D[0]["start_full"]] * len(D), "const": True, "dashed": True, "color": "#64748b"}],
                         title="All held-out documents")
        grp = ""
        for g in range(K):
            grp += line_chart(pxs, [{"name": "own square", "y": [d["sub_on_group"][str(g)][str(g)] for d in D]},
                                    {"name": "merged, free routing", "y": [(d.get(f"merged_{d['name']}_by_group") or {}).get(str(g)) for d in D]},
                                    {"name": "baseline", "y": [(d.get("baseline_by_group") or {}).get(str(g)) for d in D], "dashed": True, "color": "#059669"},
                                    {"name": "start model", "y": [D[0]["start_full_by_group"][str(g)]] * len(D), "const": True, "dashed": True, "color": "#64748b"}],
                              title=f"Group {g} documents ({D[0]['docs_per_group'][g]:,} held-out docs)", W=400, H=250)
        out += section(f"Where the merge loses: each square alone vs the merged model{label}",
            "<b>Piecewise CE</b>: every held-out document is scored by the sub-model of its own group (group = the start model's routing), with no "
            "merging at all; the merged model is scored on the same documents. Points where the squares' passes are still running are missing.",
            CHART_CSS + avg + "<p><b>By document group</b> (each group's held-out documents: its own square vs the merged model on the same documents):</p>" + grp,
            take_pw)
    return out


LD = ROOT / "sparse_experts/learnedd_sweep"


def _q4_sweep_rows(T, keys, parse, with_cov):
    rows = []
    for key in keys:
        r = T[key]; h = parse(key)
        dm = r.get("d_soft_mean") or {}; fr = r.get("d_frac_le64") or {}
        ds = [dm.get(str(l)) for l in range(2, 10)]; ds = [d for d in ds if d is not None]; d1 = dm.get("1")
        dtxt = ("16 in every layer" if ds and max(ds) < 16.5 and (d1 or 0) < 16.5 else f"{min(ds):.0f}&ndash;{max(ds):.0f} (L1 {d1:.0f})") if ds else "&mdash;"
        f5 = fr.get("5"); ev = r.get("eval_ce", {}).get("2000"); e2 = sum(ev.values()) / len(ev) if ev else None
        res = [dtxt, f"{100*f5:.0f}%" if f5 is not None else "&mdash;", f(r.get("train_ce_last100"), 3), f(e2, 3), str(r.get("skipped_steps", 0))]
        if h is None:
            hp = ["uniform EMO (control)"] + ["&mdash;"] * (5 if with_cov else 4)
        elif with_cov:
            hp = [f"{h['lambda']:g}", f"{h['cov']:g}", f"{h['lambda']/(h['cov']*496):.3f}", str(h["W"]), f"&times;{h['mult']:g}", f"{h['T']:g}"]
        else:
            hp = [f"{h['lambda']:g}", f"{h['T']:g}", str(h["W"]), f"&times;{h['mult']:g}"]
        rows.append(hp + res)
    return rows


def control_explorer_data():
    """Per start model: matched steps and every line of the control charts (held-out CE 'h' and v3-small ppl mean CE 'p'), for the
    interactive explorer of Q5. Same loaders and same points as random_control()."""
    out = []
    R = ROOT / "sparse_experts/olmoe3_routing"
    order = ["std", "emo", "s128", "randsel", "randsel64", "mix20", "emosh4", "emo1024h272k32", "emo1024h272k16", "emo1000", "emo2000"]   # panel order (user: 1000e before 2000e, 2026-10-20)
    for which in sorted(RANDOM_CONTROL, key=lambda w: order.index(w) if w in order else len(order)):
        C = RANDOM_CONTROL[which]
        HRB = R / C["hrb"]; arms = [dict(a, HR=R / a["hr"], SQ=ROOT / "sparse_experts" / a["sqn"]) for a in C["arms"] if (ROOT / "sparse_experts" / a["sqn"] / "groups.json").exists()]
        hb = lambda tag: _ce(HRB / f"{tag}/none")
        if not arms and not (C.get("standalone") and hb(C["start"]) is not None): continue
        W1 = [19074, 20000, 25000, 30000, 35000, 38148]; W2 = [39073, 44073, 49073, 54073, 57221]
        def has(a, st): return _ce(a["HR"] / f"merged_match{st}/none") is not None or any(_ce(a["HR"] / f"sub{g}_match{st}/none") is not None for g in range(a["k"]))
        if arms: steps = [19074] + [st for st in W1[1:] if not C.get("sparse") or any(has(a, st) for a in arms)] + [st for st in W2 if any(has(a, st) for a in arms)] + [st for st in W3_STEPS if any(has(a, st) for a in arms)]
        else: steps = [19074] + [st for st in W1[1:] + W2 + list(W3_STEPS) if hb(f"baseline_step{st}") is not None]   # start model only (+ a joint continuation once evaluated)
        RPH = R / "runs_heldout300b_emorand_lr4e-4_rp"; RPP = ROOT / "sparse_experts/olmoe3_squares_emorand_lr4e-4_rp/ppl_validation/merged_optim"
        rp_pts = {end: c for c, end in enumerate(RP_ENDS[1:], 1) if which == "emo" and _ce(RPH / f"merged_c{c}/none") is not None}
        steps = sorted(set(steps) | set(rp_pts))
        if which == "mix20":   # 2026-11-17: 61B extensions (squares_repartition_ext.sh): joint 34.9B / 61B, the ~100M arm continued, the 4-square arm re-partitioned every 5B (a point per cycle end)
            steps = sorted(set(steps) | {st for st in MIX20_JOINT_STEPS if hb(f"baseline_step{st}") is not None} | {st for st in SYNC130_STEPS if any(_ce(R / f"runs_heldout300b_mix20sync{k}ws1359_lr4e-4/merged_match{st}/none") is not None for k in (2, 4, 8))} | {st for st in RP5B_STEPS if _ce(R / f"runs_heldout300b_mix20rand4_rp5b/merged_match{st}/none") is not None})
        ref_ppl = _ppl(ROOT / f"claude_outputs/debug_validation/ppl_validation/{C['start_ppl']}/step19074.json")
        def bppl(st):
            if st == 19074: return ref_ppl
            for d in C["ppl_dirs"]:
                for run in C["base_runs"]:
                    for s_ in (st, st - 1):
                        if (ROOT / "sparse_experts" / d / run / f"step{s_}.json").exists(): return _ppl(ROOT / "sparse_experts" / d / run / f"step{s_}.json")
            return None
        ser = {"baseline": {"h": [hb(f"baseline_step{st}") for st in steps], "p": [bppl(st) for st in steps]},
               "start": {"h": [hb(C["start"])] * len(steps), "p": [ref_ppl] * len(steps)}}
        for a in arms:
            hv = lambda tag, a=a: _ce(a["HR"] / f"{tag}/none"); k = a["k"]
            sq = [[hv(f"sub{g}_match{st}") for g in range(k)] for st in steps]
            mkey = f"l{k}" if a.get("lr") == "4e-4" else f"m{k}"   # the merged line of a 4e-4 arm sits on the 'sub-model LR 4e-4' key, like the 512e panel's (user catch 2026-10-17)
            ser[mkey] = {"h": [hv(f"merged_match{st}") for st in steps], "p": [_ppl(a["SQ"] / "ppl_validation" / "merged" / f"match{st}.json") for st in steps]}
            # the 10B point of the square lines would be the untrained slices (CE 2.9-3.6) and would squash the shared y-axis: left out
            ser[f"s{k}"] = {"h": [None] + [sum(v) / k if all(x is not None for x in v) else None for v in sq[1:]]}
            ser[f"b{k}"] = {"h": [None] + [min(x for x in v if x is not None) if any(x is not None for x in v) else None for v in sq[1:]]}
            if a.get("lr") == "4e-4": ser[f"s{k}"]["c"] = "#0891b2" if k == 4 else "#d97706"   # dashed squares-alone line in the colour of its merged (4e-4) line
        RM = R / "runs_heldout300b_stdremerge"; RMP = ROOT / "sparse_experts/olmoe3_squares_stdremerge/ppl_validation"
        if C.get("remerge") and RM.exists() and 116479 in steps:
            rv = lambda tag: _ce(RM / f"{tag}/none"); i0 = steps.index(116479); m4 = ser["m4"]
            ser["rm"] = {"h": [None] * i0 + [m4["h"][i0]] + [rv(f"merged_match{st}") for st in steps[i0 + 1:]],
                         "p": [None] * i0 + [m4["p"][i0]] + [_ppl(RMP / "merged" / f"match{st}.json") for st in steps[i0 + 1:]]}
            rsq = [[rv(f"sub{g}_match{st}") for g in range(4)] for st in steps[i0 + 1:]]
            ser["rs"] = {"h": [None] * i0 + [ser["s4"]["h"][i0]] + [sum(v) / 4 if all(x is not None for x in v) else None for v in rsq]}
        if which == "emo":  # sub-model LR sweep winners (Q5 box 5B): merges at 30000 / 38148 / 57221 only, starting from the 10B start model
            for k, sqn in ((4, "olmoe3_squares_emorand_lr4e-4"), (8, "olmoe3_squares_emorand8_lr4e-4")):
                HL = R / f"runs_heldout300b_{'emorand' if k == 4 else 'emorand8'}_lr4e-4"; PL = ROOT / "sparse_experts" / sqn / "ppl_validation" / "merged"
                if not HL.exists(): continue
                PTS_L = (30000, 38148, 57221, 116479, 166478, 216477, 247956)   # 15.7B / 20B / 30B / 61B and the 130B extension's 87B / 113B / 130B (2026-11-11)
                ser[f"l{k}"] = {"h": [hb(C["start"]) if st == 19074 else (_ce(HL / f"merged_match{st}/none") if st in PTS_L else None) for st in steps],
                                "p": [ref_ppl if st == 19074 else (_ppl(PL / f"match{st}.json") if st in PTS_L else None) for st in steps]}
            for tag, key in (("router", "f8r"), ("router_attn", "f8ra"), ("non_expert", "f8e")):  # freeze ablations of the 8-square 4e-4 arm
                HF = R / f"runs_heldout300b_emorand8_lr4e-4_frz{tag}"; PF = ROOT / f"sparse_experts/olmoe3_squares_emorand8_lr4e-4_frz{tag}/ppl_validation/merged"
                if not HF.exists(): continue
                ser[key] = {"h": [hb(C["start"]) if st == 19074 else (_ce(HF / f"merged_match{st}/none") if st in (30000, 38148, 57221) else None) for st in steps],
                            "p": [ref_ppl if st == 19074 else (_ppl(PF / f"match{st}.json") if st in (30000, 38148, 57221) else None) for st in steps]}
            for tag, key in (("top4", "t8"), ("top4n16", "t8n")):  # sparser squares of the 8-square 4e-4 arm (2026-11-06): top-4 of 64 in layers 2-9
                HT = R / f"runs_heldout300b_emorand8_lr4e-4_{tag}"; PT = ROOT / f"sparse_experts/olmoe3_squares_emorand8_lr4e-4_{tag}/ppl_validation/merged"
                if not HT.exists() or not any(_ce(HT / f"merged_match{st}/none") is not None for st in (30000, 38148, 57221)): continue
                ser[key] = {"h": [hb(C["start"]) if st == 19074 else (_ce(HT / f"merged_match{st}/none") if st in (30000, 38148, 57221) else None) for st in steps],
                            "p": [ref_ppl if st == 19074 else (_ppl(PT / f"match{st}.json") if st in (30000, 38148, 57221) else None) for st in steps]}
            HO = R / "runs_heldout300b_emorand16ov"; PO = ROOT / "sparse_experts/olmoe3_squares_emorand16ov/ppl_validation/merged"   # overlapping sub-models (2026-11-09): 16 groups of 64, every expert in two
            if HO.exists() and any(_ce(HO / f"merged_match{st}/none") is not None for st in (30000, 38148, 57221)):
                ser["o16"] = {"h": [hb(C["start"]) if st == 19074 else (_ce(HO / f"merged_match{st}/none") if st in (30000, 38148, 57221) else None) for st in steps],
                              "p": [ref_ppl if st == 19074 else (_ppl(PO / f"match{st}.json") if st in (30000, 38148, 57221) else None) for st in steps]}
                so = [[_ce(HO / f"sub{g}_match{st}/none") for g in range(16)] if st in (30000, 38148, 57221) else [None] for st in steps]
                ser["so16"] = {"h": [sum(v) / 16 if all(x is not None for x in v) and len(v) == 16 else None for v in so], "c": "#9333ea"}
            if rp_pts and "l4" in ser:  # re-merged + re-partitioned every 10B from the 4e-4 arm's 20B merge
                i20 = steps.index(38148)
                ser["rp4"] = {"h": [ser["l4"]["h"][i20] if st == 38148 else (_ce(RPH / f"merged_c{rp_pts[st]}/none") if st in rp_pts else None) for st in steps],
                              "p": [ser["l4"]["p"][i20] if st == 38148 else (_ppl(RPP / f"c{rp_pts[st]}.json") if st in rp_pts else None) for st in steps]}
        # 2026-11-16: k-means expert groups (EMO 512e, 10B -> 20B; squares_kmeans.sh) and re-partition every ~100M tokens (mixed-pool EMO 512e, 10B -> 30B; squares_repartition100m.sh)
        for model, tag, mk, sk, col, kx, PTS_X in (("emo", "emokm8", "km8", "skm8", "#be185d", 8, (30000, 38148, 57221)), ("mix20", "mix20rand8_rp100m", "rp100", "srp100", "#be123c", 8, (30000, 38148, 57221, 66481, 116479)),
                                                 ("mix20", "mix20rand4_rp5b", "rp5", "srp5", "#7c3aed", 4, RP5B_STEPS),
                                                 ("mix20", "mix20sync12_lr4e-4", "sync12", "ssync12", "#0f766e", 12, (30000, 38148, 57221)),
                                                 # 2026-11-23: expert layers 1-4 whole, only layers 5-9 split (squares_sync12.sh run / nosync)
                                                 ("mix20", "mix20sync8w4_lr4e-4", "w8", "sw8", "#db2777", 8, (30000, 38148, 57221)), ("mix20", "mix20sync12w4_lr4e-4", "w12", "sw12", "#4d7c0f", 12, (30000, 38148, 57221)),
                                                 ("emo", "emofix8w4_lr4e-4", "w8", "sw8", "#db2777", 8, (30000, 38148, 57221)), ("emo", "emofix12w4_lr4e-4", "w12", "sw12", "#4d7c0f", 12, (30000, 38148, 57221)),
                                                 # 2026-11-24: other sets of whole layers ({1,3,5,9} and {1,5}; launch_wholeset.sh)
                                                 ("mix20", "mix20sync4ws1359_lr4e-4", "x4", "sx4", "#059669", 4, (30000, 38148, 57221) + SYNC130_STEPS),
                                                 ("mix20", "mix20sync2ws1359_lr4e-4", "x2", "sx2", "#dc2626", 2, (30000, 38148, 57221) + SYNC130_STEPS),
                                                 *[(mdl, f"{pre}{k}ws{ws}_lr4e-4", f"{key}{k}", f"s{key}{k}", col[k], k, (30000, 38148, 57221) + (SYNC130_STEPS if (mdl, ws, k) == ("mix20", "1359", 8) else ())) for mdl, pre in (("mix20", "mix20sync"), ("emo", "emofix"))
                                                   for ws, key, col in (("1359", "x", {8: "#7c3aed", 12: "#0891b2"}), ("15", "y", {8: "#b45309", 12: "#475569"})) for k in (8, 12)]):   # 2026-11-23: 12 sub-models, sync every 2B (squares_sync12.sh)
            HX = R / f"runs_heldout300b_{tag}"; PX = ROOT / f"sparse_experts/olmoe3_squares_{tag}/ppl_validation/merged"
            if which != model or not any(_ce(HX / f"merged_match{st}/none") is not None for st in PTS_X): continue
            ser[mk] = {"h": [hb(C["start"]) if st == 19074 else (_ce(HX / f"merged_match{st}/none") if st in PTS_X else None) for st in steps],
                       "p": [ref_ppl if st == 19074 else (_ppl(PX / f"match{st}.json") if st in PTS_X else None) for st in steps]}
            sx = [[_ce(HX / f"sub{g}_match{st}/none") for g in range(kx)] if st in PTS_X else [None] for st in steps]
            ser[sk] = {"h": [sum(v) / kx if all(x is not None for x in v) and len(v) == kx else None for v in sx], "c": col}
        HJ4 = R / "runs_heldout300b_mix20lr4e-4"; PJ4 = ROOT / "sparse_experts/olmoe3_squares_mix20rand8/ppl_validation/olmoe3_275m_mix20_lr4e-4_130b"   # 2026-12-01: joint control at the sub-models' LR (joint_lr4e4.sh)
        if which == "mix20" and any(_ce(HJ4 / f"baseline_step{st}/none") is not None for st in steps):
            ser["j4"] = {"h": [hb(C["start"]) if st == 19074 else _ce(HJ4 / f"baseline_step{st}/none") for st in steps], "p": [ref_ppl if st == 19074 else _ppl(PJ4 / f"step{st}.json") for st in steps]}
        name = C["model"] + (" (all squares at sub-model LR 4e-4)" if arms and all(a.get("lr") == "4e-4" for a in arms) else "")
        out.append({"id": which, "name": name, "toks": [round(st * 524288 / 1e9, 3) for st in steps], "series": ser})
    return out


EXPLORER_LINES = [  # key, label, colour, dashed, needs-ppl
    ("baseline", "baseline (joint training)", "#059669", False), ("m4", "merged, 4 squares, sub-model LR 8e-4", "#2563eb", False), ("m8", "merged, 8 squares, sub-model LR 8e-4", "#ea580c", False),
    ("s4", "squares alone, mean of 4", "#2563eb", True), ("s8", "squares alone, mean of 8", "#ea580c", True),
    ("b4", "best single square of 4", "#db2777", False), ("b8", "best single square of 8", "#db2777", True),
    ("l4", "merged, 4 squares, sub-model LR 4e-4 (EMO 512e, 1000e, half-size)", "#0891b2", False), ("l8", "merged, 8 squares, sub-model LR 4e-4 (EMO 512e, 1000e, half-size)", "#d97706", False),
    ("rp4", "merged, 4 squares, LR 4e-4, re-merged + re-partitioned every 10B (EMO only)", "#be123c", False),
    ("f8r", "merged, 8 squares, LR 4e-4, routers frozen (EMO only)", "#7c3aed", True), ("f8ra", "merged, 8 squares, LR 4e-4, routers + attention frozen (EMO only)", "#d97706", True),
    ("f8e", "merged, 8 squares, LR 4e-4, everything frozen except experts (EMO only)", "#0891b2", True),
    ("t8", "merged, 8 squares, LR 4e-4, squares activate 4 of 64 (EMO only)", "#16a34a", False), ("t8n", "merged, 8 squares, LR 4e-4, squares activate 4 of 64 with top-16 weights (EMO only)", "#16a34a", True),
    ("o16", "merged, 16 overlapping sub-models of 64 (every expert in two), LR 4e-4 (EMO 512e only)", "#9333ea", False), ("so16", "overlapping sub-models alone, mean of 16 (EMO 512e only)", "#9333ea", True),
("km8", "merged, 8 squares of k-means expert groups (unequal sizes), LR 4e-4 (EMO 512e only)", "#be185d", False), ("skm8", "k-means squares alone, mean of 8 (EMO 512e only)", "#be185d", True),
    ("rp100", "merged, 8 squares, LR 4e-4, re-merged + re-partitioned every ~100M tokens (mixed-pool EMO only)", "#be123c", False), ("srp100", "squares of the ~100M re-partition arm alone, mean of 8 (mixed-pool EMO only)", "#be123c", True),
    ("rp5", "merged, 4 squares, LR 4e-4, re-merged + re-partitioned every 5B tokens (mixed-pool EMO only)", "#7c3aed", False), ("srp5", "squares of the 5B re-partition arm alone, mean of 4 (mixed-pool EMO only)", "#7c3aed", True),
    ("sync12", "merged, 12 squares, LR 4e-4, synced (merged, same partition) every 2B tokens (mixed-pool EMO only)", "#0f766e", False), ("ssync12", "squares of the 12-square synced arm alone, mean of 12 (mixed-pool EMO only)", "#0f766e", True),
    ("w8", "merged, 8 squares, layers 1-4 whole (only layers 5-9 split), LR 4e-4: synced every 2B (mixed-pool EMO) / never merged (EMO 512e)", "#db2777", False), ("sw8", "squares of the 8-square layers-1-4-whole arm alone, mean of 8", "#db2777", True),
    ("w12", "merged, 12 squares, layers 1-4 whole (only layers 5-9 split), LR 4e-4: synced every 2B (mixed-pool EMO) / never merged (EMO 512e)", "#4d7c0f", False), ("sw12", "squares of the 12-square layers-1-4-whole arm alone, mean of 12", "#4d7c0f", True),
    ("j4", "joint training continued at LR 4e-4 from 10B: the control at the sub-models' learning rate (mixed-pool EMO only)", "#111827", False),
    ("x2", "merged, 2 squares, layers 1,3,5,9 whole, LR 4e-4, synced every 2B (mixed-pool EMO only)", "#dc2626", False), ("sx2", "squares of the 2-square layers-1,3,5,9-whole arm alone, mean of 2 (mixed-pool EMO only)", "#dc2626", True),
    ("x4", "merged, 4 squares, layers 1,3,5,9 whole, LR 4e-4, synced every 2B (mixed-pool EMO only)", "#059669", False), ("sx4", "squares of the 4-square layers-1,3,5,9-whole arm alone, mean of 4 (mixed-pool EMO only)", "#059669", True),
    *[(f"{d}{key}{k}", (f"squares of the {k}-square layers-{lab}-whole arm alone, mean of {k}" if d else f"merged, {k} squares, layers {lab} whole, LR 4e-4: synced every 2B (mixed-pool EMO) / never merged (EMO 512e)"), col[k], bool(d))
      for key, lab, col in (("x", "1,3,5,9", {8: "#7c3aed", 12: "#0891b2"}), ("y", "1,5", {8: "#b45309", 12: "#475569"})) for k in (8, 12) for d in ("", "s")],
    ("rm", "re-merged + re-partitioned at 61B (std only)", "#7c3aed", False), ("rs", "squares after re-partition, mean of 4 (std only)", "#7c3aed", True),
    ("start", "start model (10B)", "#64748b", True)]
assert len({l[0] for l in EXPLORER_LINES}) == len(EXPLORER_LINES), "duplicate explorer line key"
EXPLORER_DEFAULT = ["baseline", "m4", "m8", "l4", "l8", "s4", "s8", "start"]


def control_explorer():
    data = control_explorer_data()
    if not data: return ""
    models = "".join(f'<label><input type="checkbox" data-m="{d["id"]}" checked> {d["name"]}</label>' for d in data)
    lines = "".join(f'<label><input type="checkbox" data-l="{k}"{" checked" if k in EXPLORER_DEFAULT else ""}> <span class="sw" style="border-color:{c};border-style:{"dashed" if dsh else "solid"}"></span>{lab}</label>' for k, lab, c, dsh in EXPLORER_LINES)
    spec = json.dumps({"lines": [dict(k=k, lab=lab, c=c, dsh=dsh, gap=True) for k, lab, c, dsh in EXPLORER_LINES], "models": data})   # every line connects across missing points: the shared token axis also holds the re-partition cycle ends (every 10B), where the other lines have no evaluation (the 61B-130B stretch broke into dots, user report 2026-10-14)
    return card("results", "Explorer: pick the start models and the lines",
        '<div class="cx"><div class="cx-ctl"><div><b>Start models</b> (one panel each, y-axis shared)<br>' + models + '</div>'
        '<div><b>Lines</b><br>' + lines + '</div>'
        '<div><b>Metric</b><br><label><input type="radio" name="cx-metric" value="h" checked> held-out CE (300B sample)</label> '
        '<label><input type="radio" name="cx-metric" value="p"> v3-small ppl sets, mean CE</label><br>'
        '<label><input type="checkbox" id="cx-samex" checked> same token range on every panel</label></div></div>'
        '<div class="cx-panels" id="cx-panels"></div><div class="cx-tip" id="cx-tip"></div></div>'
        f'<script type="application/json" id="cx-data">{spec}</script>' + CX_JS)


CX_CSS = ("<style>.cx-ctl{display:flex;flex-wrap:wrap;gap:18px 34px;margin:4px 0 12px;font-size:13px}.cx-ctl label{display:block;margin:2px 0;cursor:pointer}"
                ".cx-ctl .sw{display:inline-block;width:22px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}"
                ".cx-panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 14px;align-items:start}.cx-panel{min-width:0}"   # three equal columns per row (user 2026-10-20): every panel has the same width, so the shared y range maps to the same pixels everywhere
                ".cx-panel h4{margin:0 0 2px;font-size:13px;line-height:1.25;height:2.5em;overflow:hidden;color:#334155}.cx-panel svg{width:100%;height:auto;display:block}"   # fixed title height: plots start at the same y
                ".cx-panel h4 small{display:block;font-weight:normal;color:#64748b}"
                ".cx-tip{position:fixed;display:none;pointer-events:none;background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);z-index:50}</style>")
CX_JS = """<script>(function(){const D=JSON.parse(document.getElementById('cx-data').textContent);const box=document.querySelector('.cx');const panels=document.getElementById('cx-panels');const tip=document.getElementById('cx-tip');
function fmtTick(v){return v.toFixed(2)}
function render(){const metric=box.querySelector('input[name=cx-metric]:checked').value;const samex=document.getElementById('cx-samex').checked;
const ms=[...box.querySelectorAll('input[data-m]')].filter(i=>i.checked).map(i=>D.models.find(m=>m.id===i.dataset.m));
const ls=[...box.querySelectorAll('input[data-l]')].filter(i=>i.checked).map(i=>D.lines.find(l=>l.k===i.dataset.l));
let ymin=1e9,ymax=-1e9,xmax=0;const draw=ms.map(m=>{const ser=ls.map(l=>{const s=m.series[l.k];if(!s||!s[metric])return null;const y=s[metric];if(!y.some(v=>v!=null))return null;return Object.assign({y:y},l,s.c?{c:s.c}:{})}).filter(Boolean);
ser.forEach(s=>s.y.forEach(v=>{if(v!=null){ymin=Math.min(ymin,v);ymax=Math.max(ymax,v)}}));xmax=Math.max(xmax,m.toks[m.toks.length-1]);return {m:m,ser:ser}});
panels.innerHTML='';if(ymin>ymax){panels.innerHTML='<p style="color:#64748b">Nothing to show for this selection.</p>';return}
const pad=Math.max(0.01,0.06*(ymax-ymin));ymin-=pad;ymax+=pad;const W=480,H=290,x0=46,y0=14,pw=W-60,ph=H-52;
draw.forEach(({m,ser})=>{const xs=m.toks;const xmn=xs[0],xmx=samex?xmax:xs[xs.length-1];const X=v=>x0+(v-xmn)/(xmx-xmn||1)*pw,Y=v=>y0+(ymax-v)/(ymax-ymin)*ph;
let g='<svg viewBox="0 0 '+W+' '+H+'">';const step0=(ymax-ymin)/4,mag=Math.pow(10,Math.floor(Math.log10(step0))),st=Math.ceil(step0/mag)*mag;
for(let t=Math.ceil(ymin/st)*st;t<=ymax;t+=st)g+='<line x1="'+x0+'" x2="'+(x0+pw)+'" y1="'+Y(t).toFixed(1)+'" y2="'+Y(t).toFixed(1)+'" stroke="#e5e7eb"/><text x="'+(x0-6)+'" y="'+(Y(t)+4).toFixed(1)+'" font-size="11" text-anchor="end" fill="#475569">'+fmtTick(t)+'</text>';
const ticks=samex?[10,20,30,61,87,113,130].filter(v=>v<=xmx+0.5):xs.filter((v,i)=>xs.length<=14||i%2==0||i==xs.length-1);ticks.forEach(v=>{g+='<text x="'+X(v).toFixed(1)+'" y="'+(y0+ph+16)+'" font-size="10" text-anchor="middle" fill="#475569">'+(v<15&&!samex?v.toPrecision(3):Math.round(v))+'B</text>'});
g+='<line x1="'+x0+'" x2="'+(x0+pw)+'" y1="'+(y0+ph)+'" y2="'+(y0+ph)+'" stroke="#94a3b8"/><line x1="'+x0+'" x2="'+x0+'" y1="'+y0+'" y2="'+(y0+ph)+'" stroke="#94a3b8"/>';
g+='<text x="'+(x0+pw/2)+'" y="'+(H-4)+'" font-size="11" text-anchor="middle" fill="#475569">tokens trained</text><text transform="translate(12,'+(y0+ph/2)+') rotate(-90)" font-size="11" text-anchor="middle" fill="#475569">CE</text>';
ser.forEach(s=>{const pts=xs.map((x,i)=>s.y[i]==null?null:[X(x),Y(s.y[i])]);let d='',pen=false;pts.forEach(p=>{if(!p){if(!s.gap)pen=false;return}d+=(pen?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1);pen=true});
g+='<path d="'+d+'" fill="none" stroke="'+s.c+'" stroke-width="2"'+(s.dsh?' stroke-dasharray="5,4"':'')+'/>';if(s.k!=='start')pts.forEach(p=>{if(p)g+='<circle cx="'+p[0].toFixed(1)+'" cy="'+p[1].toFixed(1)+'" r="2.6" fill="'+s.c+'"/>'})});
g+='<circle class="hp" r="5.5" fill="none" stroke="#0f172a" stroke-width="1.6" style="display:none"/></svg>';
const div=document.createElement('div');div.className='cx-panel';div.innerHTML='<h4>'+m.name+'</h4>'+g;panels.appendChild(div);
const svg=div.querySelector('svg'),hp=svg.querySelector('.hp');
// hover (user request 2026-11-30): only the single nearest point, and only when the pointer is close to it; no per-x list of every line
svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect();const mx=(e.clientX-r.left)*(W/r.width),my=(e.clientY-r.top)*(H/r.height);let bs=null,bi=0,bd=1e9;
ser.forEach(s=>s.y.forEach((v,i)=>{if(v==null)return;const dx=X(xs[i])-mx,dy=Y(v)-my,dd=dx*dx+dy*dy;if(dd<bd){bd=dd;bs=s;bi=i}}));
if(!bs||bd>18*18){tip.style.display='none';hp.style.display='none';return}
hp.setAttribute('cx',X(xs[bi]));hp.setAttribute('cy',Y(bs.y[bi]));hp.setAttribute('stroke',bs.c);hp.style.display='block';tip.style.display='block';
tip.innerHTML='<b>'+m.name+' &middot; '+xs[bi]+'B</b><br><span style="color:'+bs.c+'">&#9632;</span> '+bs.lab+': '+bs.y[bi].toFixed(3);
tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY-10)+'px'});svg.addEventListener('mouseleave',()=>{tip.style.display='none';hp.style.display='none'})});}
box.querySelectorAll('input').forEach(i=>i.addEventListener('change',render));render();})();</script>"""


LR_SWEEP_LRS = ["1e-4", "2e-4", "4e-4", "8e-4", "1.6e-3", "3.2e-3"]
LR_SWEEP_TAKE = ("The squares want a lower LR than the pretraining one: 4e-4 wins the selection sample for both 4 and 8 squares (2e-4 is second, "
                 "8e-4 fourth, and 1.6e-3 / 3.2e-3 are far worse). On the held-out sample the 4-square merge at 4e-4 lands exactly on the jointly "
                 "trained baseline at 20B (2.403 vs 2.403; the 8e-4 merge was 2.427), so at this LR splitting into 4 random sub-models costs "
                 "nothing up to 20B. At 30B the 4e-4 merge is 0.009 above the baseline (2.385 vs 2.376; at 8e-4 the gap was 0.029) and on the ppl sets "
                 "0.004 (2.910 vs 2.906). Eight squares gain less: 2.490 vs 2.500 at 20B and 2.477 vs 2.489 at 30B (baseline 2.403 / 2.376).")


def lr_sweep_section():
    """Sub-model learning-rate sweep of the EMO 512e controls (k = 4 and 8): one LR shared by all squares, merged at the mid-window
    (30000) and window-final (38148) matched points, selected on a separate 6,808-instance sample of the 300B stream slice
    (disjoint from the reporting sample); window 2 (-> 57221) for the chosen LR. The 8e-4 row is the parent arm itself."""
    R = ROOT / "sparse_experts/olmoe3_routing"; f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    base = {st: _ce(R / f"runs_heldout300b_emo/baseline_step{st}/none") for st in (30000, 38148, 57221)}
    html = ""; rows_all = {}
    for k, parent, sqn_parent in ((4, "emorand", "olmoe3_squares_emorand"), (8, "emorand8", "olmoe3_squares_emorand8")):
        rows = []
        for lr in LR_SWEEP_LRS:
            if lr == "8e-4": hv, hr, sq = f"runs_heldout300b_{parent}_val", f"runs_heldout300b_{parent}", sqn_parent
            else: hv, hr, sq = f"runs_heldout300b_{parent}_lr{lr}_val", f"runs_heldout300b_{parent}_lr{lr}", f"{sqn_parent}_lr{lr}"
            r = {"lr": lr}
            for st in (30000, 38148, 57221):
                r[f"val{st}"] = _ce(R / hv / f"merged_match{st}/none"); r[f"ho{st}"] = _ce(R / hr / f"merged_match{st}/none")
                r[f"ppl{st}"] = _ppl(ROOT / f"sparse_experts/{sq}/ppl_validation/merged/match{st}.json")
            rows.append(r)
        rows_all[k] = rows
        if not any(r["val38148"] is not None or r["ho38148"] is not None for r in rows if r["lr"] != "8e-4"): continue
        best = min((r["val38148"] for r in rows if r["val38148"] is not None), default=None)
        def cell(v, bold): return f"<b>{f3(v)}</b>" if bold and v is not None else f3(v)
        tb = [[r["lr"] + (" (main run)" if r["lr"] == "8e-4" else ""), cell(r["val30000"], False), cell(r["val38148"], r["val38148"] == best), f3(r["ho38148"]), f3(r["ppl38148"]),
               f3(r["val57221"]), f3(r["ho57221"]), f3(r["ppl57221"])] for r in rows]
        tb.append(["baseline (joint)", "&ndash;", "&ndash;", f3(base[38148]), "&ndash;", "&ndash;", f3(base[57221]), "&ndash;"])
        tbl = table(["sub-model LR", "selection CE @16B", "selection CE @20B", "held-out CE @20B", "ppl sets @20B", "selection CE @30B", "held-out CE @30B", "ppl sets @30B"], tb)
        xs = list(range(len(LR_SWEEP_LRS)))
        ch = CHART_CSS + line_chart(xs, [{"name": "merged, 20B, selection sample", "y": [r["val38148"] for r in rows], "color": "#7c3aed"},
                                        {"name": "merged, 20B, held-out (reporting) sample", "y": [r["ho38148"] for r in rows], "color": "#2563eb" if k == 4 else "#ea580c"},
                                        {"name": "baseline, 20B, held-out", "y": [base[38148]] * len(xs), "const": True, "dashed": True, "color": "#059669"}],
                                   title=f"{k} squares: merged CE at 20B vs sub-model LR", y_label="CE", x_label="sub-model LR (all squares)", xlabels=LR_SWEEP_LRS)
        html += f"<h4>{k} squares</h4>" + ch + tbl
    if not html: return ""
    what = ("Every square of an arm trains with the same constant LR (the main runs use 8e-4, the pretraining LR); expert groups, document packs, "
            "sliced start checkpoints, EMO loss and batch are the main run's. Squares checkpoint only at the mid-window (16B) and window-final (20B) "
            "matched points and are merged there. <b>Selection CE</b>: a separate 6,808-instance sample of the 300B stream slice, disjoint from the "
            "reporting sample, used only to pick the LR (at 20B); <b>held-out CE</b> and <b>ppl sets</b> are the report's usual metrics. Window 2 "
            "(20B &rarr; 30B, merged at 30B) is run for the chosen LR only.")
    return section("Sub-model learning rate", what, html, LR_SWEEP_TAKE)


RP_ENDS = [38148, 57221, 76295, 95368, 114442, 133515, 152589, 171662, 190736, 209809, 228883, 247956]   # squares_repartition.sh cycle ends (20B, then every 10B)
RP_TAKE = ("Re-merging and re-partitioning every 10B keeps the merge close to the baseline all the way to 130B: the gap is 0.008 at 30B "
           "(2.384 vs 2.376) and then about 0.02 for the rest of training (2.352 vs 2.331 at 61B, 2.323 vs 2.301 at 113B, 2.315 vs 2.295 at "
           "130B; ppl sets 2.836 vs 2.825), while the 8e-4 merge that never re-partitions drifts to 0.078 at 130B (2.373) and ends behind its "
           "own best single square (2.412 is the best square, the merge 2.373). Re-partitioning does not close the last 0.02, but it stops the divergence. "
           "At 61B the 4e-4 four-square merge that was never re-partitioned (window 3 on contiguous quarters of the stream) reaches the same 2.351 as the "
           "re-partitioned one (2.352; baseline 2.331): up to 61B the lower sub-model LR, not the re-partitioning, is what keeps the merge close.")


def repartition_section():
    """Re-merge + re-partition every 10B (squares_repartition.sh): from the 4e-4 arm's 20B merge, eleven cycles of fresh random expert
    groups (layer 1 whole), four squares on contiguous quarters of the next 10B at LR 4e-4, merged with Adam state carried; compared with
    the joint baseline's existing points, the main 8e-4 merge and the 4e-4 piecewise merge (no re-partition, 20B -> 30B)."""
    R = ROOT / "sparse_experts/olmoe3_routing"; RPH = R / "runs_heldout300b_emorand_lr4e-4_rp"; RPP = ROOT / "sparse_experts/olmoe3_squares_emorand_lr4e-4_rp/ppl_validation/merged_optim"
    if not RPH.exists(): return ""
    tok = lambda st: st * 524288 / 1e9; f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    rp = {38148: _ce(R / "runs_heldout300b_emorand_lr4e-4/merged_match38148/none")}; rpp = {38148: _ppl(ROOT / "sparse_experts/olmoe3_squares_emorand_lr4e-4/ppl_validation/merged/match38148.json")}
    for c, end in enumerate(RP_ENDS[1:], 1): rp[end] = _ce(RPH / f"merged_c{c}/none"); rpp[end] = _ppl(RPP / f"c{c}.json")
    if not any(v is not None for st, v in rp.items() if st != 38148): return ""
    base_steps = [38148, 57221, 66481, 116479, 166478, 216477, 247956]
    base = {st: _ce(R / f"runs_heldout300b_emo/baseline_step{st}/none") for st in base_steps}
    main = {st: _ce(R / f"runs_heldout300b_emorand/merged_match{st}/none") for st in base_steps}
    pw = {38148: rp[38148], 57221: _ce(R / "runs_heldout300b_emorand_lr4e-4/merged_match57221/none"), 116479: _ce(R / "runs_heldout300b_emorand_lr4e-4/merged_match116479/none")}   # 116479: window 3 to 61B (2026-10-18)
    xs = sorted(set(RP_ENDS) | set(base_steps)); X = [round(tok(st), 1) for st in xs]
    ch = CHART_CSS + line_chart(X, [{"name": "baseline (joint training)", "y": [base.get(st) for st in xs], "color": "#059669", "gap": True},
                                    {"name": "merged, 4 squares, LR 8e-4 (main run, no re-partition)", "y": [main.get(st) for st in xs], "color": "#2563eb", "gap": True},
                                    {"name": "merged, 4 squares, LR 4e-4, no re-partition", "y": [pw.get(st) for st in xs], "color": "#0891b2", "gap": True},
                                    {"name": "re-merged + re-partitioned every 10B (LR 4e-4)", "y": [rp.get(st) for st in xs], "color": "#be123c", "gap": True}],
                                title="Held-out CE (300B sample): re-partition every 10B vs the joint baseline", xlabels=[f"{v:.0f}B" for v in X], x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B")
    rows = [[f"{tok(st):.0f}B", f3(rp.get(st)), f3(rpp.get(st)), f3(base.get(st)), f3(main.get(st)), f3(pw.get(st))] for st in xs]
    tbl = table(["tokens", "re-partitioned merge, held-out", "re-partitioned merge, ppl sets", "baseline, held-out", "main 8e-4 merge", "4e-4 merge, no re-partition"], rows)
    what = ("From the 4e-4 arm's 20B merge (its four window-1 squares merged with token-share weights and Adam state carried), every 10B: a fresh "
            "random expert grouping of layers 2&ndash;9 (layer 1 whole, as in every control), the merged model sliced into four squares, each square "
            "trained at LR 4e-4 on a contiguous quarter of the next 10B of the stream (a random quarter of its documents), merged again with "
            "equal weights and Adam state, and evaluated. The baseline is the jointly trained model at its existing checkpoints (no re-run); "
            "the two blue lines are the 4-square merges that never re-partition (8e-4 to 130B, 4e-4 to 30B).")
    return section("Re-merge + re-partition every 10B (4 squares, sub-model LR 4e-4)", what, ch + tbl, RP_TAKE)


S128_LRS = ["1e-4", "2e-4", "4e-4", "8e-4", "1.6e-3", "3.2e-3"]
S128_LR_TAKE = ("The pretraining LR is already right: 8e-4 wins the selection sample at 5.24B (2.664), with 1.6e-3 (2.677) and 4e-4 (2.684) close "
                "behind and the outer LRs clearly worse (2e-4 2.761, 3.2e-3 2.735, 1e-4 2.959). No second 130B baseline is run; the existing 8e-4 "
                "128e baseline stands.")


def s128_lr_sweep_section():
    """Pretraining-LR sweep of the standard-routing 128e model (std128_lr_sweep.sh): from scratch to step 10,000 (5.24B tokens) at six LRs
    (8e-4 = the existing run), selected on the separate validation sample; the chosen LR pretrained from scratch to 130B as a second baseline."""
    R = ROOT / "sparse_experts/olmoe3_routing"; HV = R / "runs_heldout300b_s128lr_val"; H = R / "runs_heldout300b_s128lr"; P = ROOT / "sparse_experts/olmoe3_squares_s128lr/ppl_validation"
    if not HV.exists(): return ""
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    rows = []
    for lr in S128_LRS:
        run = "olmoe3_275m_128e_10b" if lr == "8e-4" else f"olmoe3_275m_128e_lr{lr}_5b"
        rows.append(dict(lr=lr, val=_ce(HV / f"lr{lr}_step10000/none"), ho=_ce(H / f"lr{lr}_step10000/none"), ppl=_ppl(P / run / "step10000.json")))
    if not any(r["val"] is not None for r in rows if r["lr"] != "8e-4"): return ""
    best = min((r["val"] for r in rows if r["val"] is not None), default=None)
    tb = [[r["lr"] + (" (existing run)" if r["lr"] == "8e-4" else ""), f"<b>{f3(r['val'])}</b>" if r["val"] == best and best is not None else f3(r["val"]), f3(r["ho"]), f3(r["ppl"])] for r in rows]
    tbl = table(["pretraining LR", "selection CE @5.24B", "held-out CE @5.24B", "ppl sets @5.24B"], tb)
    xs = list(range(len(S128_LRS)))
    ch = CHART_CSS + line_chart(xs, [{"name": "selection sample", "y": [r["val"] for r in rows], "color": "#7c3aed"}, {"name": "held-out (reporting) sample", "y": [r["ho"] for r in rows], "color": "#2563eb"}],
                                title="Standard 128e from scratch: CE at 5.24B vs pretraining LR", y_label="CE", x_label="pretraining LR", xlabels=S128_LRS)
    # the chosen-LR run to 130B, if launched: its evaluated points next to the 8e-4 baseline
    sel = sorted(H.glob("base_step*/none/meta.json")); extra = ""
    if sel:
        st = sorted(int(p.parent.parent.name[len("base_step"):]) for p in sel); b8 = R / "runs_heldout300b_s128"
        rows2 = [[f"{s_ * 524288 / 1e9:.3g}B", f3(_ce(H / f"base_step{s_}/none")), f3(_ce(b8 / f"baseline_step{s_}/none") if s_ != 19074 else _ce(b8 / "s128_step19074/none"))] for s_ in st]
        extra = "<p><b>Chosen LR pretrained from scratch to 130B</b> (held-out CE, reporting sample) next to the 8e-4 baseline:</p>" + table(["tokens", "chosen LR", "8e-4"], rows2)
    what = ("Six pretraining runs of the standard-routing 128e model from scratch, identical except for the peak LR (2,000-step warmup, then constant: "
            "the WSD trunk used everywhere in this report), stopped at step 10,000 = 5.24B tokens; the 8e-4 row is the existing run at the same "
            "step. <b>Selection CE</b>: the separate 6,808-instance validation sample also used for the sub-model LR sweep of box 5B; "
            "<b>held-out CE</b> and <b>ppl sets</b>: the report's usual metrics. The chosen LR is pretrained from scratch to 130B (4 nodes) with the "
            "same matched checkpoints as the 8e-4 baseline.")
    return section("Pretraining learning rate of the 128e model", what, ch + tbl + extra, S128_LR_TAKE)


FREEZE_ARMS = [("router", "routers frozen", "#7c3aed"), ("router_attn", "routers + attention frozen", "#d97706"), ("non_expert", "everything frozen except the experts", "#0891b2")]
FREEZE_TAKE = ("All nine checks pass: the frozen families are bit-identical to the 10B start model at every merge and every trainable tensor changed. "
               "Freezing the routers is free (2.479 vs 2.477 at 30B, the 4-square result again). Freezing attention as well costs a steady 0.025 "
               "(2.503 at 30B), and training only the experts (routed and shared) costs 0.05 (2.531); the ordering is the same on the selection "
               "sample and the ppl sets, and none of the three narrows the 0.10 gap to the jointly trained baseline (2.376). The squares alone "
               "(dashed) show where the deficit sits: on their own they end within 0.02 of each other whatever is frozen (held-out 2.504 / 2.508 / "
               "2.515 / 2.520 at 30B), but the merge adds less the more is frozen: it beats its squares by 0.03 with nothing or only the routers frozen "
               "(2.477 vs 2.504), by 0.01 with attention frozen too, and with only the experts trainable the merged model is worse than its own "
               "squares (2.531 vs 2.520; ppl sets 3.070 vs 3.048). Scattering independently trained experts behind frozen shared weights does not "
               "compose; the merge loss of the 8-square control lives in those shared weights, not in the routers.")


def freeze_section():
    """Freeze ablations of the 8-square control at sub-model LR 4e-4 (squares_lr_sweep.sh ... w1w2 <freeze>): routers frozen; routers +
    attention (every block's sequence mixer) frozen; everything frozen except the routed and shared experts. Merged at 16B / 20B / 30B
    like the unfrozen 4e-4 arm; check_frozen.py verifies after every merge that the frozen tensors are bit-identical to the start model."""
    R = ROOT / "sparse_experts/olmoe3_routing"; f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    pts = [(30000, "16B"), (38148, "20B"), (57221, "30B")]
    def arm(tag):
        hr = R / f"runs_heldout300b_emorand8_lr4e-4{'_frz' + tag if tag else ''}"; sq = ROOT / f"sparse_experts/olmoe3_squares_emorand8_lr4e-4{'_frz' + tag if tag else ''}"
        rp = f"olmoe3_275m_emorand8_lr4e-4{'_frz' + tag if tag else ''}_square"
        def sq_ppl(st):  # mean ppl-set CE over the 8 squares alone (freeze_square_ppl.sh); window-1 mid point ~1365-1372, finals ~2383, window-2 finals ~2383
            vals = []
            for g in range(8):
                run = f"{rp}{g}" if st != 57221 else f"{rp}{g}_w2"; d = sq / "ppl_validation" / run
                if not d.exists(): return None
                cands = sorted(int(f.stem[4:]) for f in d.glob("step*.json"))
                want = [c for c in cands if (1360 <= c <= 1375)] if st == 30000 else [c for c in cands if c >= 2370]
                if not want: return None
                vals.append(_ppl(d / f"step{want[-1]}.json"))
            return sum(vals) / 8 if all(v is not None for v in vals) else None
        def sq_ho(st):  # mean held-out CE over the 8 squares alone (freeze_square_heldout.sh: sub<g>_match<st> passes)
            vals = [_ce(hr / f"sub{g}_match{st}/none") for g in range(8)]
            return sum(vals) / 8 if all(v is not None for v in vals) else None
        return {st: dict(h=_ce(hr / f"merged_match{st}/none"), p=_ppl(sq / "ppl_validation/merged" / f"match{st}.json"), sp=sq_ppl(st), sh=sq_ho(st),
                         chk=(_jload(sq / "logs" / f"check_frozen_match{st}.json") or {}).get("ok") if tag else None) for st, _ in pts}
    data = {tag: arm(tag) for tag, _, _ in FREEZE_ARMS}; ref = arm(""); base = {st: _ce(R / f"runs_heldout300b_emo/baseline_step{st}/none") for st, _ in pts}
    if not any(v["h"] is not None for d in data.values() for v in d.values()): return ""
    bppl = {st: next((_ppl(ROOT / "sparse_experts" / d / run / f"step{st}.json") for d in RANDOM_CONTROL["emo"]["ppl_dirs"] for run in RANDOM_CONTROL["emo"]["base_runs"]
                      if (ROOT / "sparse_experts" / d / run / f"step{st}.json").exists()), None) for st, _ in pts}
    rows = [["8 squares, LR 4e-4, nothing frozen"] + [f3(ref[st]["h"]) for st, _ in pts] + [f3(ref[st]["sh"]) for st, _ in pts] + [f3(ref[st]["p"]) for st, _ in pts] + [f3(ref[st]["sp"]) for st, _ in pts] + ["&ndash;"]]
    for tag, lab, _ in FREEZE_ARMS:
        d = data[tag]; chk = ", ".join(f"{t} {'yes' if d[st]['chk'] else ('no' if d[st]['chk'] is False else '&ndash;')}" for st, t in pts)
        rows.append([lab] + [f3(d[st]["h"]) for st, _ in pts] + [f3(d[st]["sh"]) for st, _ in pts] + [f3(d[st]["p"]) for st, _ in pts] + [f3(d[st]["sp"]) for st, _ in pts] + [chk])
    rows.append(["baseline (joint training)"] + [f3(base[st]) for st, _ in pts] + ["&ndash;"] * 3 + [f3(bppl[st]) for st, _ in pts] + ["&ndash;"] * 3 + ["&ndash;"])
    tbl = table(["run", "held-out 16B", "20B", "30B", "squares alone held-out 16B", "20B", "30B", "ppl 16B", "20B", "30B", "squares alone ppl 16B", "20B", "30B", "frozen weights unchanged"], rows)
    xs = [15.729, 20.001, 30.0]
    def chart(key, title, ylab):  # merges (solid) and the squares alone, mean of 8 (dashed; key "sh")
        series = [{"name": "baseline (joint training)", "y": [(base if key == "h" else bppl)[st] for st, _ in pts], "color": "#059669", "gap": True},
                  {"name": "8 squares, LR 4e-4, nothing frozen: merged", "y": [ref[st][key] for st, _ in pts], "color": "#ea580c", "gap": True},
                  {"name": "nothing frozen: squares alone, mean of 8", "y": [ref[st]["sh"] for st, _ in pts], "color": "#ea580c", "dashed": True, "gap": True}]
        for tag, lab, c in FREEZE_ARMS:
            series += [{"name": lab + ": merged", "y": [data[tag][st][key] for st, _ in pts], "color": c, "gap": True},
                       {"name": lab + ": squares alone, mean of 8", "y": [data[tag][st]["sh"] for st, _ in pts], "color": c, "dashed": True, "gap": True}]
        return line_chart(xs, series, title=title, y_label=ylab, xlabels=["16B", "20B", "30B"], x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B")
    def chart_p():  # merges (solid) and the squares alone, mean of 8 (dashed), on the ppl sets
        series = [{"name": "baseline (joint training)", "y": [bppl[st] for st, _ in pts], "color": "#059669", "gap": True},
                  {"name": "8 squares, LR 4e-4, nothing frozen: merged", "y": [ref[st]["p"] for st, _ in pts], "color": "#ea580c", "gap": True},
                  {"name": "nothing frozen: squares alone, mean of 8", "y": [ref[st]["sp"] for st, _ in pts], "color": "#ea580c", "dashed": True, "gap": True}]
        for tag, lab, c in FREEZE_ARMS:
            series += [{"name": lab + ": merged", "y": [data[tag][st]["p"] for st, _ in pts], "color": c, "gap": True},
                       {"name": lab + ": squares alone, mean of 8", "y": [data[tag][st]["sp"] for st, _ in pts], "color": c, "dashed": True, "gap": True}]
        return line_chart(xs, series, title="v3-small ppl sets, mean CE: merged (solid) vs the squares alone, mean of 8 (dashed)", y_label="CE", xlabels=["16B", "20B", "30B"], x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B")
    ch = CHART_CSS + chart("h", "Held-out CE (300B sample): merged (solid) vs the squares alone, mean of 8 (dashed)", "CE") + chart_p()
    what = ("Three copies of the 8-square 4e-4 arm (same random expert groups, document packs, sliced start checkpoints, EMO loss and LR) with "
            "part of each square held at learning rate 0 through both windows: <b>routers</b> (the routed-expert routers of all nine MoE layers); "
            "<b>routers + attention</b> (plus every block's sequence mixer, softmax attention in two blocks and delta attention in eight, with their "
            "internal norms; the block norms stay trainable); <b>everything except the experts</b> (only the routed experts and the shared expert of "
            "every block train; embeddings, output head, all norms, attention, latent projections and routers are frozen). Merged at the same three "
            "points as the unfrozen arm; after every merge the merged model is compared with the 10B start model tensor by tensor (frozen families "
            "bit-identical, trainable families changed), the last column. <b>Squares alone</b>: each of the 8 sub-models scored by itself on the ppl sets "
            "(mean of the 8; dashed in the ppl chart); the unfrozen reference arm has these only at 20B and 30B, its 16B square checkpoints were pruned.")
    return section("Freezing parameters in the 8 squares (sub-model LR 4e-4)", what, ch + tbl, FREEZE_TAKE)


ROUTER_NORM_TAKE = ("The router rows of the squares are indistinguishable from each other: mean row norm 1.93&ndash;1.95 in every one of the eight squares (1.85&ndash;1.87 in the "
                    "four), the same row-norm spread (0.15&ndash;0.17) and the same drift from the start model (cosine 0.94, relative change 0.36&ndash;0.37): no square's router is larger "
                    "or has moved further than another's. Relative to the joint baseline the squares' rows are uniformly larger: +9% with eight squares (1.93 vs 1.77 for the same "
                    "experts) and +5% with four (1.86 vs 1.78), in every layer 2&ndash;8; layer 9 is the one layer where the baseline's rows grow more (2.16 vs 2.05&ndash;2.11), and layer 1, "
                    "which every square trains whole, barely moves in the squares (1.72 / 1.67 vs 1.66 at the start; baseline 1.78). The squares also stay much closer to the start model "
                    "than the baseline does (cosine 0.94 vs 0.83, relative change 0.37 vs 0.59), as expected from half the LR and 1/K of the tokens. The groups' mean rows, the shared "
                    "component that would become a per-group logit offset after the merge, grow in the squares (0.73 vs 0.63 in the baseline, 0.56 at the start) but grow together: the "
                    "mean distance between the groups' mean rows is smaller in the squares (0.25 for eight, 0.16 for four) than between the same experts in the baseline (0.29 / 0.21) "
                    "or the start model (0.29 / 0.21), so the merge inherits no group-against-group router offsets. Norm differences across the sub-models are not a cause of the "
                    "merge loss; the uniformly larger rows (sharper routing distributions) are the one systematic difference from joint training.")


def router_norm_section():
    """Router rows of the LR 4e-4 squares at 30B (window-2 finals) vs the same experts' rows in the joint baseline's 30B checkpoint and in the
    10B start model (scripts/sparse_experts/olmoe3_squares/router_norms.py -> claude_outputs/olmoe3_routing/router_norms.json)."""
    J = _jload(OUT / "router_norms.json")
    if not J: return ""
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"; f2 = lambda v: "&ndash;" if v is None else f"{v:.2f}"
    html = ""
    for arm, A in J.items():
        K = A["K"]; L = A["layers"]; part = [str(l) for l in range(2, 10)]
        mean = lambda g, key, layers=part: sum(L[l][str(g)][key] for l in layers) / len(layers)
        rows = []
        for g in range(K):
            rows.append([f"square {g}", f3(mean(g, "norm_sq")), f3(mean(g, "norm_base")), f3(mean(g, "norm_start")), f2(mean(g, "norm_sq") / mean(g, "norm_base")),
                         f3(mean(g, "norm_sq_std")), f3(mean(g, "norm_base_std")), f3(mean(g, "centroid_sq")), f3(mean(g, "centroid_base")), f3(mean(g, "centroid_start")), f3(mean(g, "centroid_shift")),
                         f3(mean(g, "cos_sq_start")), f3(mean(g, "cos_base_start")), f3(mean(g, "rel_sq_start")), f3(mean(g, "rel_base_start")), f3(mean(g, "norm_sq", ["1"])), f3(mean(g, "norm_base", ["1"]))])
        tbl = table(["square", "row norm, square", "baseline (same experts)", "start (10B)", "square / baseline", "row-norm std, square", "baseline", "centroid norm, square", "baseline", "start",
                     "centroid shift (square &minus; baseline)", "cos(square, start)", "cos(baseline, start)", "rel. change square", "baseline", "layer 1 row norm, square", "baseline"], rows)
        PAL = ["#2563eb", "#dc2626", "#7c3aed", "#d97706", "#0891b2", "#db2777", "#65a30d", "#78350f"]
        pdist = lambda key: sum(L[l]["centroid_pdist"][key] for l in part) / len(part) if all("centroid_pdist" in L[l] for l in part) else None
        tbl += f"<p>Mean pairwise distance between the groups' mean rows (layers 2&ndash;9): squares {f3(pdist('sq'))}, the same experts in the baseline {f3(pdist('base'))}, in the start model {f3(pdist('start'))}.</p>"
        xs = list(range(1, 10)); series = [{"name": f"square {g}", "y": [L[str(l)][str(g)]["norm_sq"] for l in xs], "color": PAL[g % len(PAL)]} for g in range(K)]
        series += [{"name": "baseline (all experts)", "y": [L[str(l)]["all_base"]["norm"] for l in xs], "color": "#059669", "dashed": True}, {"name": "start model (all experts)", "y": [L[str(l)]["all_start"]["norm"] for l in xs], "color": "#64748b", "dashed": True}]
        ch = line_chart(xs, series, title=f"{K} squares: mean router row norm per layer (30B)", y_label="mean ||row||", x_label="layer", xlabels=[str(l) for l in xs], xfmt=lambda v: f"{v:.0f}")
        cs = [{"name": f"square {g}", "y": [L[str(l)][str(g)]["centroid_sq"] for l in xs], "color": PAL[g % len(PAL)]} for g in range(K)]
        cs += [{"name": "baseline (same experts, mean over groups)", "y": [sum(L[str(l)][str(g)]["centroid_base"] for g in range(K)) / K for l in xs], "color": "#059669", "dashed": True},
               {"name": "start (same experts, mean over groups)", "y": [sum(L[str(l)][str(g)]["centroid_start"] for g in range(K)) / K for l in xs], "color": "#64748b", "dashed": True}]
        ch += line_chart(xs, cs, title=f"{K} squares: norm of the group's mean router row per layer (a shared direction = one logit offset for the whole group after the merge)", y_label="||mean row||", x_label="layer", xlabels=[str(l) for l in xs], xfmt=lambda v: f"{v:.0f}")
        html += f"<p><b>{K} squares, sub-model LR 4e-4, 30B point</b> (window-2 finals vs the joint baseline's step 57,221 and the 10B start model; table values are means over layers 2&ndash;9, layer 1 is whole in every square).</p>" + tbl + CHART_CSS + ch
    what = ("For each square at its 30B final (the window-2 final of the LR 4e-4 arm) and each MoE layer, the routed-expert router rows (one d_model vector per expert; the router has no bias) are "
            "compared with the rows of the <i>same</i> experts in the jointly trained baseline's 30B checkpoint and in the 10B start model. Columns: mean and std of the per-row L2 norms; the norm "
            "of the group's mean row (the component shared by all of a group's rows: inside the square it shifts every logit equally and cancels in the softmax, but after the merge it is an "
            "offset of that whole group against the other groups); the norm of the difference of the mean rows square &minus; baseline; the mean cosine between a square's rows and the start "
            "model's (and the baseline's); the relative change ||W &minus; W<sub>start</sub>|| / ||W<sub>start</sub>||; and the same norms in layer 1, which every square trains whole.")
    return section("Router weights of the squares vs the joint baseline at 30B", what, html, ROUTER_NORM_TAKE)


BIG_LR_TAKE = {"1000e": ("The recipe's LR is already the optimum: 8e-4 wins the selection sample at 5.24B (2.597), with 4e-4 (2.613) and 1.6e-3 (2.625) "
                         "close behind and the outer LRs clearly worse (2e-4 2.692, 3.2e-3 2.698, 1e-4 2.876); the held-out sample and the ppl sets rank the "
                         "arms the same way (8e-4 2.544 / 3.079). Same optimum as the 128e sweep (this box), so the 1000e baseline and all its controls stand; "
                         "nothing is re-trained. Completed 2026-10-27 (two arms had to be relaunched after Beaker failed to start them)."),
               "2000e": ("Same answer for the 2000e model: 8e-4 wins the selection sample at 5.24B (2.580), 4e-4 (2.589) and 1.6e-3 (2.608) close behind, "
                         "the outer LRs clearly worse (2e-4 2.650, 3.2e-3 2.687, 1e-4 2.798); held-out sample and ppl sets agree (8e-4 2.528 / 3.065). The "
                         "optimum does not move with the expert count (128e, 1000e and 2000e all pick 8e-4), so the 2000e baseline stands and its lead "
                         "over the 1000e model (0.016 at 5.24B at the common LR) is not an LR artefact. Completed 2026-10-27.")}


def big_lr_sweep_section(tag):
    """Pretraining-LR sweep of the EMO 1000e / 2000e model (big_lr_sweep.sh <tag>): six arms from scratch to step 10,000 (5.24B tokens), 8e-4 re-run
    (the 10B run's step-10000 checkpoint was pruned), selected on the separate validation sample; reporting sample and ppl sets alongside."""
    R = ROOT / "sparse_experts/olmoe3_routing"; HV = R / f"runs_heldout300b_emo{tag[:-1]}lr_val"; H = R / f"runs_heldout300b_emo{tag[:-1]}lr"; P = ROOT / f"sparse_experts/olmoe3_squares_emo{tag[:-1]}lr/ppl_validation"
    if not HV.exists(): return ""
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    rows = [dict(lr=lr, val=_ce(HV / f"lr{lr}_step10000/none"), ho=_ce(H / f"lr{lr}_step10000/none"), ppl=_ppl(P / f"olmoe3_275m_{tag}_emo_lr{lr}_5b" / "step10000.json")) for lr in S128_LRS]
    if not any(r["val"] is not None for r in rows): return ""
    best = min((r["val"] for r in rows if r["val"] is not None), default=None)
    tb = [[r["lr"] + (" (the recipe's LR)" if r["lr"] == "8e-4" else ""), f"<b>{f3(r['val'])}</b>" if r["val"] == best and best is not None else f3(r["val"]), f3(r["ho"]), f3(r["ppl"])] for r in rows]
    tbl = table(["pretraining LR", "selection CE @5.24B", "held-out CE @5.24B", "ppl sets @5.24B"], tb)
    xs = list(range(len(S128_LRS)))
    ch = CHART_CSS + line_chart(xs, [{"name": "selection sample", "y": [r["val"] for r in rows], "color": "#7c3aed", "gap": True}, {"name": "held-out (reporting) sample", "y": [r["ho"] for r in rows], "color": "#2563eb", "gap": True}],
                                title=f"EMO {tag} from scratch: CE at 5.24B vs pretraining LR", y_label="CE", x_label="pretraining LR", xlabels=S128_LRS)
    what = (f"The 128e sweep's protocol for the EMO {tag} model (six peak LRs from scratch to step 10,000 = 5.24B tokens, 4 nodes each, same three metrics); "
            "the 8e-4 arm is re-run because the existing 10B run's step-10,000 checkpoint was pruned.")
    return section(f"Pretraining learning rate of the {tag} model", what, ch + tbl, BIG_LR_TAKE[tag])


STD_REMERGE_TAKE = ("Re-merging once at 61B helps the standard merge but does not close the gap: the never-re-partitioned merge stalls at 2.38 from 61B on, "
                    "the re-partitioned one keeps improving (2.380 &rarr; 2.342 at 130B) and ends 0.064 behind the baseline instead of 0.10, with its squares no "
                    "better than the original ones (2.394 vs 2.393). A fresh partition undoes part of the stall; compare the EMO control above, where "
                    "re-partitioning every 10B holds the gap at 0.02.")


def std_remerge_section():
    """Re-merge + re-partition at 61B of the standard 512e four-square control: the 116,479 merge re-split into fresh random expert groups and
    trained on to 130B (olmoe3_squares_stdremerge), against the same control's original merge, its squares and the joint baseline."""
    R = ROOT / "sparse_experts/olmoe3_routing"; RM = R / "runs_heldout300b_stdremerge"; HR = R / "runs_heldout300b_stdrand"; HRB = R / "runs_heldout300b_std"
    if not RM.exists(): return ""
    steps = [57221, 66481] + [st for st in W3_STEPS if st > 66481]; i0 = steps.index(116479)
    rv = lambda d, tag: _ce(d / f"{tag}/none"); mean4 = lambda d, st: (lambda v: sum(v) / 4 if all(x is not None for x in v) else None)([rv(d, f"sub{g}_match{st}") for g in range(4)])
    base = [rv(HRB, f"baseline_step{st}") for st in steps]; merged = [rv(HR, f"merged_match{st}") for st in steps]; sqm = [mean4(HR, st) for st in steps]
    rm = [None] * i0 + [merged[i0]] + [rv(RM, f"merged_match{st}") for st in steps[i0 + 1:]]; rs = [None] * i0 + [sqm[i0]] + [mean4(RM, st) for st in steps[i0 + 1:]]
    if not any(v is not None for v in rm[i0 + 1:]): return ""
    toks = [st * 524288 / 1e9 for st in steps]; labels = [f"{t:.3g}B" for t in toks]
    ch = CHART_CSS + line_chart(toks, [{"name": "baseline (full model, continued)", "y": base, "color": "#059669"}, {"name": "merged, 4 squares (never re-partitioned)", "y": merged, "color": "#2563eb"},
                                      {"name": "squares, mean of 4 (never re-partitioned)", "y": sqm, "color": "#2563eb", "dashed": True},
                                      {"name": "merged, re-merged + re-partitioned at 61B", "y": rm, "color": "#7c3aed"}, {"name": "squares after the re-partition, mean of 4", "y": rs, "color": "#7c3aed", "dashed": True}],
                               title="Held-out CE (300B sample), standard 512e, 4 squares", xlabels=labels, x_label="tokens trained", W=720, H=300)
    what = ("Standard-routing 512e control, 4 squares (the sub-model LR of the parent arm): at the 61B matched point the merged model is split again into "
            "fresh random groups of 128 experts (layer 1 whole) and four new squares train on the rest of window 3, merged at the same matched points as the "
            "original control. Same held-out sample; the lines before 61B are the original control.")
    return section("Re-merge + re-partition at 61B (standard 512e, 4 squares)", what, ch, STD_REMERGE_TAKE)


def std_routing_section():
    """Box 5G: the routing-similarity analysis of the standard 512e four-square control (merged model vs continued baseline vs its squares)."""
    C = RANDOM_CONTROL["std"]; a = C["arms"][0]; SQ = ROOT / "sparse_experts" / a["sqn"]
    return routing_similarity_section(SQ, C["model"], a["k"]) if (SQ / "groups.json").exists() else ""

CX_PRESET_JS = ("<style>.cx-go{font:600 14px/1 inherit;font-family:inherit;color:#fff;background:#1d5b86;border:0;border-radius:6px;padding:10px 16px;cursor:pointer}"
                ".cx-go:hover{background:#174a6d}.cx-go:focus-visible{outline:2px solid #1d5b86;outline-offset:2px}.cx-go-note{font-size:13px;color:#5d6975;margin:6px 0 0}</style>"
                "<script>document.addEventListener('click',e=>{const b=e.target.closest('.cx-go');if(!b)return;const box=document.querySelector('.cx');if(!box)return;"
                "const M=b.dataset.models.split(','),L=b.dataset.lines.split(',');box.querySelectorAll('input[data-m]').forEach(i=>{i.checked=M.includes(i.dataset.m);});"
                "box.querySelectorAll('input[data-l]').forEach(i=>{i.checked=L.includes(i.dataset.l);});const r=box.querySelector('input[name=cx-metric][value='+(b.dataset.metric||'h')+']');if(r)r.checked=true;"
                "const first=box.querySelector('input');first.dispatchEvent(new Event('change',{bubbles:true}));box.closest('.card').scrollIntoView({behavior:'smooth',block:'start'});});</script>")   # delegated: the buttons sit below this script


def explorer_button(label, models, lines, metric="h", note=""):
    """A button that configures the explorer at the top of Q5 (start models, lines, metric) and scrolls to it."""
    return (f'<p><button type="button" class="cx-go" data-models="{",".join(models)}" data-lines="{",".join(lines)}" data-metric="{metric}">{label}</button></p>'
            + (f'<p class="cx-go-note">{note}</p>' if note else ""))

SPARSE_SQ_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04)
    "Run as the normal 16-active model, both sparser merges are worse than the existing arm, and the one normalised over the 4 is far off.",
    "That gap is a mismatch at merge time: run with 4 active experts, the way their squares were trained, both merges recover.",
    "Run that way, the top-16-weights merge beats the existing arm's merge at every point, and the weights-over-the-4 merge matches it.",
    "The existing arm's own merge also improves when run with 4 active experts under top-16 weights, and is the best merged model here.",
    "The jointly trained model gets worse under the same truncation, so it is merged models specifically that do better with fewer active experts."]


def sparse_squares_section():
    """Box 5I (user request 2026-11-06): the EMO 512e eight-square control at sub-model LR 4e-4 with the squares' cut-down layers 2-9 at 4 active
    experts of 64 instead of 16 of 64 (layer 1, whole, stays at 16 of 512; EMO pool range [16, 64] unchanged; the merged model is the stock top-16
    model). Two weight rules: top4 = the stock router at top_k 4 (the 4 kept scores normalised to sum to 4); top4n16 = weights normalised over the
    top 16 as in the full model, only the 4 largest kept (emo_square_topk.py). squares_lr_sweep.sh k8 4e-4 w1w2 none top4 | top4n16."""
    d = next((x for x in control_explorer_data() if x["id"] == "emo"), None)
    if d is None: return ""
    ser = d["series"]; pts = [(15.729, "15.7B"), (20.0, "20B"), (30.0, "30B")]; idx = [next((i for i, t in enumerate(d["toks"]) if abs(t - v) < 0.01), None) for v, _ in pts]
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    val = lambda key, m, i: None if i is None or key not in ser or m not in ser[key] else ser[key][m][i]
    arms = [("baseline", "joint training"), ("l8", "8 squares, 16 of 64 active (the existing arm)"), ("t8", "8 squares, 4 of 64 active, weights normalised over the 4"),
            ("t8n", "8 squares, 4 of 64 active, weights normalised over the top 16")]
    tbl = table(["model", *[f"held-out CE @{l}" for _, l in pts], *[f"ppl sets @{l}" for _, l in pts]],
                [[lab, *[f3(val(k, "h", i)) for i in idx], *[f3(val(k, "p", i)) for i in idx]] for k, lab in arms])
    done = any(val(k, "h", i) is not None for k in ("t8", "t8n") for i in idx)
    what = ("EMO 512e, 8 random squares at sub-model LR 4e-4, 10B &rarr; 30B, merged at the usual three points. In the split layers 2&ndash;9 each square owns 64 experts; "
            "the existing arm activates 16 of them per token (25%), the new arms 4 (6%), close to the full model's 16 of 512 (3%). Layer 1 is whole in every square and stays at "
            "16 of 512, the per-document pool range stays [16, 64], and the merged model is the normal top-16 model, so only the squares' activation count changes. "
            "Two ways to weight the 4 kept experts: normalise their scores among themselves (the router's normal rule at top-4), or compute the weights as the top-16 router does and keep the 4 largest unchanged.")
    # the same full models run the way the sparser squares were trained: 4 active experts in layers 2-9 (sparse_eval_views.sh, --ce-only passes)
    R = ROOT / "sparse_experts/olmoe3_routing"; A = "runs_heldout300b_emorand8_lr4e-4"; v = lambda rel: _ce(R / rel / "none")
    RULE = {"e4": "weights normalised over the 4", "e4n16": "weights normalised over the top 16"}
    vrows = []
    for rule in ("e4", "e4n16"):
        arm = "top4" if rule == "e4" else "top4n16"
        vrows += [["joint training", RULE[rule], f3(v(f"runs_heldout300b_emo/emo_step19074_{rule}")), "&ndash;", "&ndash;", f3(v(f"runs_heldout300b_emo/baseline_step57221_{rule}"))],
                  ["8 squares, 16 of 64 active (the existing arm), merged", RULE[rule], "&ndash;", "&ndash;", "&ndash;", f3(v(f"{A}/merged_match57221_{rule}"))],
                  [f"8 squares, 4 of 64 active ({RULE[rule]}), merged", RULE[rule], "&ndash;", *[f3(v(f"{A}_{arm}/merged_match{st}_{rule}")) for st in (30000, 38148, 57221)]]]
    vdone = any(c not in ("&ndash;",) for r_ in vrows for c in r_[2:])
    vtbl = ("<p><b>The same models run with 4 active experts per token in layers 2&ndash;9</b> (layer 1 at 16), i.e. the way the sparser squares were trained; held-out CE. "
            "The 10B column is the start model.</p>" + table(["model", "weights of the 4 kept experts", "10B", "15.7B", "20B", "30B"], vrows)) if vdone else ""
    res = (explorer_button("Show this experiment in the explorer", ["emo"], ["baseline", "l8", "t8", "t8n", "start"])
           + "<p><b>Merged model run as the normal model, 16 active experts per token</b>:</p>" + tbl + vtbl
           + ("<ul>" + "".join(f"<li>{t}</li>" for t in SPARSE_SQ_TAKE) + "</ul>" if SPARSE_SQ_TAKE else "")
           + ("" if all(val(k, "h", i) is not None for k in ("t8", "t8n") for i in idx) and vdone and not any(c == "&ndash;" for r_ in vrows[2::3] for c in r_[3:]) else
              "<p class=\"note\">Training is complete for both arms (2026-11-06); evaluation passes are still arriving and the tables fill in as they finish.</p>"))
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", res)

ROUTER_LOGITS_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04); trimmed to the two kept metrics 2026-11-09
    "No square dominates: in the merged model a token's top-16 is spread across the squares as evenly as chance, in fact slightly more evenly, in every layer and every model.",
    "The squares' routers grow larger rows than a jointly trained one; the merged model inherits them, and the squares alone sit even higher.",
    "The growth is complete at the first checkpoint after the split and then stays flat; with 4 squares it fades by 61B.",
    "It is larger with 8 squares than with 4, and about the same size for 512, 1000 and 2000 experts.",
    "Freezing the routers did not reduce the merge loss (box 5F), so the larger routers accompany the divergence rather than causing it."]


def router_logits_section():
    """Box 5J (user request 2026-11-06; simplified 2026-11-09): router rows and router logits after disjoint training, from router_logits.py dumps
    reduced by router_logit_analysis.py (claude_outputs/olmoe3_routing/router_logits.json + router_logits_figs/). Two metrics across the nine MoE
    layers per model (512e / 1000e / 2000e): the router row norm and the largest square's share of a token's top-16; 4 and 8 squares (sub-model
    LR 4e-4) as check boxes drawn in the same charts, the matched checkpoint as a slider, the y axis fixed across checkpoints; plus the logit
    distribution figures of each square's experts (joint baseline / merged / the square's own model)."""
    J = _jload(OUT / "router_logits.json")
    if not J: return ""
    MOD = [("emo512", "EMO 512e"), ("emo1000", "EMO 1000e"), ("emo2000", "EMO 2000e")]; PTS = [("30000", "15.7B"), ("38148", "20B"), ("57221", "30B"), ("116479", "61B")]
    LY = [str(l) for l in range(1, 10)]; xs = list(range(1, 10)); COL = {"4": "#2563eb", "8": "#ea580c"}
    CHANCE = {"4": 0.3838, "8": 0.2625}   # E[largest of K equal groups' counts among 16 draws] / 16: what an evenly spread router gives per token
    def pick(e, kind, key, f=lambda v: v):
        return [None if kind not in e or e[kind][l].get(key) is None else f(e[kind][l][key]) for l in LY]
    def has(m, K, pt): r = J.get(m, {}).get(K); return bool(r) and pt in r["points"] and "merged" in r["points"][pt]
    S = lambda name, y, color, **kw: dict(name=name, y=y, color=color, gap=True, **kw)
    def series(m, pt, Ks):   # -> [(metric title, y label, series)] for the two metrics, lines of every K in Ks
        out = []
        for metric, title, yl in (("row_norm", "Router row norm", "mean L2 norm"), ("token_max_share", "Largest square's share of a token's top-16", "share of the 16")):
            ser = []
            for K in Ks:
                if not has(m, K, pt): continue
                e = J[m][K]["points"][pt]; st = J[m][K]["points"].get("19074", {}); c = COL[K]
                if metric == "row_norm":
                    if not ser: ser += [S("start model (10B)", pick(st, "start", metric), "#64748b", dashed=True), S("joint training", pick(e, "joint", metric), "#111827")]
                    ser += [S(f"merged, {K} squares", pick(e, "merged", metric), c), S(f"smallest square of {K}", pick(e, "squares", "sq_row_norm_g", min), c, dotted=True), S(f"largest square of {K}", pick(e, "squares", "sq_row_norm_g", max), c, dotted=True)]
                else:
                    ser += [S(f"merged, {K} squares", pick(e, "merged", metric), c), S(f"joint training, {K}-way grouping", pick(e, "joint", metric), c, dotted=True),
                            S(f"even spread over {K} squares (chance)", [CHANCE[K]] * 9, c, const=True, dashed=True)]
            out.append((title, yl, [s_ for s_ in ser if any(y is not None for y in s_["y"])]))
        return out
    pts = [(pt, pl) for pt, pl in PTS if any(has(m, K, pt) for m, _ in MOD for K in ("4", "8"))]
    if not pts: return card("info", "Setup", "<p>Router-logit passes are running (launched 2026-11-06); this box fills in when they finish.</p>")
    # one y range per model and metric over every checkpoint and both K, so the slider does not rescale the axis
    YR = {}
    for m, _ in MOD:
        for i_, (title, yl, ser) in enumerate(series(m, pts[0][0], ("4", "8"))):
            vals = [y for pt, _ in pts for _, _, ser_ in [series(m, pt, ("4", "8"))[i_]] for s_ in ser_ for y in s_["y"] if y is not None]
            if vals: lo, hi = min(vals), max(vals); pad = max(0.01, 0.08 * (hi - lo)); YR[(m, i_)] = (lo - pad, hi + pad)
    panes = []
    for Ks in (("4",), ("8",), ("4", "8")):
        for pt, pl in pts:
            rows = ""
            for i_ in range(2):
                cells = ""
                for m, ml in MOD:
                    title, yl, ser = series(m, pt, Ks)[i_]
                    cells += line_chart(xs, ser, title=f"{ml}: {title.lower()}", y_label=yl, x_label="MoE layer", xfmt=lambda v: f"{v:.0f}", W=400, H=250, yrange=YR.get((m, i_))) if ser else "<div></div>"
                rows += f'<div class="rlrow">{cells}</div>'
            fig = "".join(f'<div class="rlfig"><p><b>{ml}</b>, {K} squares at {pl}: logits of each square\'s experts in the joint baseline (grey), the merged model (colour) and the square\'s own model (outline); box = 25&ndash;75%, whiskers 5&ndash;95%</p>{img_tag(OUT / "router_logits_figs" / f"{m}_k{K}_{pt}.png", "")}</div>'
                          for K in Ks for m, ml in MOD if (OUT / "router_logits_figs" / f"{m}_k{K}_{pt}.png").exists())
            panes.append((",".join(Ks), pt, rows + fig))
    dP = "57221" if any(pt == "57221" for pt, _ in pts) else pts[-1][0]; di = [pt for pt, _ in pts].index(dP)
    what = ("For each checkpoint the same 64 held-out instances are run and the router's full logit vector is kept at the same 4,096 token positions, so models are compared token by token. "
            "Experts are grouped by the square that owned them (layer 1 is whole in every square; it is shown with the layer-2 grouping as a reference). "
            "<b>Row norm</b>: size of the router weight rows, for the start model, joint training, the merged model and the smallest and largest square alone. "
            "<b>Largest square's share</b>: per token, the fraction of its 16 selected experts that come from the single square contributing most, averaged over tokens. "
            "This is a per-token maximum, so an evenly spread router does not give 1/K: 16 draws over K equal groups put about 38% (K = 4) or 26% (K = 8) into the busiest group by chance; "
            "that chance level is the dashed line, and the jointly trained router with the same grouping sits on it. "
            "The 512e joint model at 30B comes from the one-node training segment, whose finer load-balancing granularity flattens its router; for 512e compare the merged lines with the start model or with the 61B joint point.")
    ctl = ('<style>.rl .rlpane{display:none}.rl .rlpane.on{display:block}.rl .rlrow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.rl .ctl{margin:6px 0 10px;font-size:0.95em;display:flex;flex-wrap:wrap;gap:18px;align-items:center}'
           '.rl .ctl label{margin-right:8px}.rl .ctl input[type=range]{vertical-align:middle;width:220px;margin:0 8px}.rl .rlfig img{max-width:100%}.rl .rlfig p{max-width:none;font-size:13px;margin:14px 0 2px}</style>'
           '<div class="rl"><div class="ctl"><span><b>Squares:</b> ' + " ".join(f'<label><input type="checkbox" name="rlk" value="{K}" checked> {K}</label>' for K in ("4", "8")) + '</span>'
           f'<span><b>Checkpoint:</b> <input type="range" name="rlp" min="0" max="{len(pts) - 1}" step="1" value="{di}" list="rlticks"> <b class="rlpl">{pts[di][1]}</b>'
           + '<datalist id="rlticks">' + "".join(f'<option value="{i}" label="{pl}"></option>' for i, (_, pl) in enumerate(pts)) + '</datalist></span></div>'
           + "".join(f'<div class="rlpane{" on" if (ks == "4,8" and pt == dP) else ""}" data-ks="{ks}" data-p="{pt}">{body}</div>' for ks, pt, body in panes)
           + '<p class="note rlnone" style="display:none">Tick at least one arm; no checkpoint of the ticked arms at this point.</p></div>'
           "<script>(function(){const box=document.querySelector('.rl');if(!box)return;const P=" + json.dumps([pt for pt, _ in pts]) + ",L=" + json.dumps([pl for _, pl in pts]) + ";"
           "const upd=()=>{const ks=[...box.querySelectorAll('input[name=rlk]:checked')].map(i=>i.value).sort().join(','),i=+box.querySelector('input[name=rlp]').value;box.querySelector('.rlpl').textContent=L[i];let any=false;"
           "box.querySelectorAll('.rlpane').forEach(d=>{const on=d.dataset.ks===ks&&d.dataset.p===P[i];d.classList.toggle('on',on);any=any||on;});box.querySelector('.rlnone').style.display=any?'none':'block';};"
           "box.querySelectorAll('input').forEach(i=>{i.addEventListener('change',upd);i.addEventListener('input',upd);});})();</script>")
    res = ("<ul>" + "".join(f"<li>{t}</li>" for t in ROUTER_LOGITS_TAKE) + "</ul>") if ROUTER_LOGITS_TAKE else ""
    return card("info", "What is measured", f"<p>{what}</p>") + card("results", "Results", res + CHART_CSS + ctl)

OVERLAP_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04)
    "Sharing experts between sub-models does not help: the merge of 16 overlapping sub-models of 64 experts lands exactly where the merge of 8 disjoint sub-models of 64 does, at every point.",
    "The sub-models themselves are worse than the disjoint ones, since each sees half the documents, yet the merge is no worse: averaging an expert's two copies recovers what each copy lacks.",
    "The merge cost is therefore set by the size of the expert set a sub-model trains, not by how many sub-models there are or whether their experts overlap."]


def overlap_section():
    """Box 5L (user request 2026-11-09): EMO 512e from the 10B checkpoint, sub-model LR 4e-4, 16 random groups of 64 experts per layer with every expert in
    two groups (partition_overlap.py: two independent random 8-way partitions stacked), the window documents split uniformly at random 16 ways, merged at
    15.7B / 20B / 30B with every expert the token-share-weighted mean of its two copies (squares_overlap16.sh). Explorer lines o16 / so16."""
    HO = ROOT / "sparse_experts/olmoe3_routing/runs_heldout300b_emorand16ov"
    if not HO.exists() or not any(_ce(HO / f"merged_match{st}/none") is not None for st in (30000, 38148, 57221)): return ""
    what = ("Same start model, learning rate, document windows and matched points as the 8-sub-model control of the EMO 512e model. In every layer 2&ndash;9 the experts are shuffled twice into "
            "8 groups of 64 and the two partitions are stacked, so there are 16 groups of 64 and every expert belongs to exactly two of them (a group of the first partition shares "
            "between 2 and 16 experts with a group of the second, 8 on average); layer 1 is whole in every sub-model. The documents of each 10B window go to one of the 16 sub-models "
            "uniformly at random, so each sub-model trains on half as many documents as an 8-way sub-model but every expert still sees an eighth of the documents through its two copies, "
            "and the arm costs the same GPU time. At merge time an expert's weights and its router row are the token-share-weighted mean of its two copies (near-equal shares, so a "
            "plain average); everything shared is averaged over the 16. Every sub-model is also scored alone on the held-out sample.")
    btn = explorer_button("Compare with the disjoint 8 sub-models in the explorer", ["emo"], ["baseline", "l8", "s8", "o16", "so16", "start"],
                          note="Opens the EMO 512e panel with joint training, the merged 8 disjoint sub-models and their mean alone, the merged 16 overlapping sub-models and their mean alone, and the start model.")
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", btn + "<ol>" + "".join(f"<li>{t}</li>" for t in OVERLAP_TAKE) + "</ol>")


KMEANS_TAKE = [   # short observations, one line each, no numbers
    "The merged k-means sub-models are closer to joint training than the merged random ones at both points.",
    "Alone, the k-means sub-models are worse than the random ones, so the gain appears only after merging.",
    "The k-means groups are unequal in size, so this arm changes both which experts are grouped and how evenly."]


WHOLE4_TAKE = [   # short observations, one line each, no numbers
    "The more of the model is kept whole, the closer the merge is to joint training: one whole layer is worst, two are better, four are best, for 8 and 12 sub-models and for both models.",
    "Which layers are whole matters as much as how many: layers 1, 3, 5, 9 are clearly better than layers 1 to 4 at the same sub-model size.",
    "With layers 1, 3, 5, 9 whole the 8-sub-model merge is ahead of joint training at every point for both models, and the 12-sub-model merge is ahead or level.",
    "Two whole layers (1 and 5) are not enough: every run ends behind joint training, the 12-sub-model ones clearly.",
    "Mixed-pool EMO with syncing keeps its lead over joint training almost unchanged to 30B; EMO 512e without any merging loses it slowly.",
    "Continued to 130B with layers 1, 3, 5, 9 whole, the mixed-pool merges hold their lead over joint training the whole way; it does not fade.",
    "Fewer sub-models are further ahead: 2 beat 4, and 4 beat 8, at every point; the sub-models alone stay behind joint training, so the lead comes with the merge.",
    "Most of that lead is the learning rate: the same model continued jointly at the sub-models' learning rate is itself far ahead of the usual joint baseline.",
    "Against that control, at the points scored so far, 4 sub-models are level, 8 and 12 are behind, and 2 are slightly ahead.",
    "The two models differ in start model and in syncing at once, so the difference between them cannot be put down to either one."]


def whole4_section():
    """Box 5R (user requests 2026-11-23 / 24; restructured 2026-11-30 as the layer ablation): which expert layers stay whole in every sub-model -- {1}, {1,5}, {1-4}, {1,3,5,9} -- for
    8 and 12 sub-models at LR 4e-4, 10B -> 30B. Mixed-pool EMO 512e: synced every 2B on a fixed partition (squares_sync12.sh run). EMO 512e: never merged during training
    (nosync). Explorer lines w8 / w12 (1-4), x8 / x12 (1,3,5,9), y8 / y12 (1,5) in both panels."""
    R = ROOT / "sparse_experts/olmoe3_routing"; m = lambda tag, st: _ce(R / f"runs_heldout300b_{tag}/merged_match{st}/none")
    if m("mix20sync8w4_lr4e-4", 30000) is None and m("emofix8w4_lr4e-4", 30000) is None and m("emofix12w4_lr4e-4", 30000) is None: return ""
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; PTS = (("15.7B", 30000), ("20B", 38148), ("30B", 57221))
    HB = {"mix20": "runs_heldout300b_mix20", "emo": "runs_heldout300b_emo"}; jt = lambda mdl, st: _ce(R / HB[mdl] / f"baseline_step{st}/none")
    def gap(tag, mdl, st, full=True):
        a, b = (m(tag, st) if tag else None), jt(mdl, st)
        if a is None or b is None: return "&ndash;"
        return f"{f(a)} <small>({a - b:+.3f})</small>" if full else f"{a - b:+.3f}"
    SETS = (("1", None), ("1, 5", "ws15"), ("1&ndash;4", "w4"), ("1, 3, 5, 9", "ws1359"))
    COLS = (("mix20", 8, "mix20sync"), ("mix20", 12, "mix20sync"), ("emo", 8, "emofix"), ("emo", 12, "emofix"))
    ONE = {("mix20", 8): "mix20rand8", ("mix20", 12): "mix20sync12_lr4e-4", ("emo", 8): "emorand8_lr4e-4", ("emo", 12): None}   # only layer 1 whole: the nearest existing run
    tag_of = lambda mdl, k, pre, t: ONE[(mdl, k)] if t is None else f"{pre}{k}{t}_lr4e-4"
    summ = ('<table class="num"><thead><tr><th>whole layers</th><th>mixed-pool EMO,<br>8 sub-models</th><th>mixed-pool EMO,<br>12 sub-models</th><th>EMO 512e,<br>8 sub-models</th><th>EMO 512e,<br>12 sub-models</th></tr></thead><tbody>'
            + "".join(f"<tr><td>{lab}</td>" + "".join(f"<td>{gap(tag_of(mdl, k, pre, t), mdl, 57221, full=False)}{'*' if t is None and (mdl, k) == ('mix20', 8) else ''}</td>" for mdl, k, pre in COLS) + "</tr>" for lab, t in SETS)
            + "</tbody></table>")
    def detail(mdl, k, pre):
        cols = [(lab, tag_of(mdl, k, pre, t)) for lab, t in SETS if tag_of(mdl, k, pre, t)]
        return ('<table class="num"><thead><tr><th>tokens</th><th>joint</th>' + "".join(f"<th>layers {lab}<br>whole</th>" if lab != "1" else f"<th>layer 1<br>whole{'*' if (mdl, k) == ('mix20', 8) else ''}</th>" for lab, _ in cols) + "</tr></thead><tbody>"
                + "".join(f"<tr><td>{tl}</td><td>{f(jt(mdl, st))}</td>" + "".join(f"<td>{gap(tag, mdl, st)}</td>" for _, tag in cols) + "</tr>" for tl, st in PTS) + "</tbody></table>")
    NAME = {"mix20": "Mixed-pool EMO 512e, synced every 2B", "emo": "EMO 512e, never merged during training"}
    details = "".join(f"<p><b>{NAME[mdl]}, {k} sub-models:</b></p>" + detail(mdl, k, pre) for mdl, k, pre in COLS)
    what = ("The original split keeps expert layer 1 whole in every sub-model and cuts layers 2&ndash;9 into groups. This section varies which layers are whole: "
            "<b>1</b> (the original), <b>1 and 5</b>, <b>1&ndash;4</b> (the first five blocks, counting the dense block before the nine expert layers) and <b>1, 3, 5, 9</b> (also four whole layers, "
            "spread through the stack and including the last one). 8 or 12 sub-models, one fixed random partition of the split layers, sub-model LR 4e-4, 10B to 30B; each sub-model reads its own "
            "slice of the training stream. <b>Mixed-pool EMO 512e:</b> the sub-models are merged and cut again along the same partition every 2B tokens. <b>EMO 512e:</b> they are never merged during "
            "training; the merges at the three points are for evaluation only. A sub-model with four whole layers holds about half of the full model's experts, against about a fifth with one.")
    btn = explorer_button("Show these runs in the explorer", ["mix20", "emo"], ["baseline", "j4", "x2", "x4", "x8", "x12", "w8", "w12", "y8", "y12", "start"])
    # layers 1,3,5,9 whole, mixed-pool, synced every 2B, continued to 130B (8 sub-models) and a 4-sub-model run (user request 2026-11-30); rows appear as they are scored
    LONG = (("15.7B", 30000), ("20B", 38148), ("30B", 57221), ("40B", 76295), ("50B", 95368), ("60B", 114442), ("70B", 133513), ("80B", 152589), ("90B", 171661), ("100B", 190737), ("110B", 209809), ("120B", 228881), ("130B", 247956))
    TK = {k: f"mix20sync{k}ws1359_lr4e-4" for k in (2, 4, 8, 12)}; long = ""; j4 = lambda st: _ce(R / f"runs_heldout300b_mix20lr4e-4/baseline_step{st}/none")
    if any(m(TK[k], 30000) is not None or m(TK[k], 76295) is not None for k in (2, 4, 8)):
        rows = "".join(f"<tr><td>{tl}</td><td>{f(jt('mix20', st))}</td><td>{f(j4(st))}</td>" + "".join(f"<td>{f(m(TK[k], st))}</td>" for k in (2, 4, 8)) + "</tr>" for tl, st in LONG if any(m(TK[k], st) is not None for k in (2, 4, 8)))
        fin = all(m(TK[k], 247956) is not None for k in (2, 4, 8)) and j4(247956) is not None
        long = ("<p><b>Longer and fewer, with a joint control at the same learning rate: mixed-pool EMO 512e, layers 1, 3, 5, 9 whole, synced every 2B, to 130B</b> (held-out CE). "
                "<i>Joint at 4e-4</i> is the same 10B checkpoint continued as one model at the sub-models' learning rate, with no split and no sync; the usual joint baseline stays at 8e-4.</p>"
                '<table class="num"><thead><tr><th>tokens</th><th>joint at 8e-4</th><th>joint at 4e-4</th><th>2 sub-models</th><th>4 sub-models</th><th>8 sub-models</th></tr></thead><tbody>' + rows + "</tbody></table>")
        crow = [(tl, st) for tl, st in LONG if j4(st) is not None and any(m(t, st) is not None for t in TK.values())]
        if crow:
            dg = lambda t, st: "&ndash;" if m(t, st) is None else f"{m(t, st) - j4(st):+.3f}"
            long += ("<p><b>Gap to joint training at the same learning rate</b> (merged model minus joint at 4e-4; negative = the merge is ahead):</p>"
                     '<table class="num"><thead><tr><th>tokens</th><th>2 sub-models</th><th>4 sub-models</th><th>8 sub-models</th><th>12 sub-models</th></tr></thead><tbody>'
                     + "".join(f"<tr><td>{tl}</td>" + "".join(f"<td>{dg(TK[k], st)}</td>" for k in (2, 4, 8, 12)) + "</tr>" for tl, st in crow) + "</tbody></table>")
        long += "" if fin else '<p class="note">The joint control at 4e-4 and the 2-sub-model run are still training towards 130B; dashes and missing rows fill in as points are scored.</p>'
    done = all(m(f"{pre}{k}{t}_lr4e-4", 57221) is not None for _, k, pre in COLS for _, t in SETS if t)
    pending = "" if done else '<p class="note">Runs still training or awaiting evaluation show a dash.</p>'
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", btn
        + "<p><b>Gap to joint training at 30B</b> (held-out CE of the merged model minus the jointly trained model; negative = the merge is ahead):</p>" + summ
        + '<p class="note">* no synced 8-sub-model run exists with only layer 1 whole; this is the fixed-group run that is never merged during training. The EMO 512e column with layer 1 whole is its 8-sub-model control; '
          "there is no 12-sub-model one.</p>"
        + ("<ol>" + "".join(f"<li>{t}</li>" for t in WHOLE4_TAKE) + "</ol>" if WHOLE4_TAKE else "")
        + long + "<p>All three points, held-out CE of the merged model with the gap to joint training in brackets:</p>" + details + pending)


SYNC12_TAKE = [   # short observations, one line each, no numbers
    "Trained jointly, the mixed-pool model is level with EMO 512e at every point.",
    "It splits much better: its 4-sub-model merge is ahead of joint training throughout, where EMO 512e's is level or behind, and its 8-sub-model gap is about half of EMO 512e's.",
    "Re-drawing the expert groups often narrows the 8-sub-model gap further; for 4 sub-models it changes nothing up to 30B.",
    "12 sub-models are too many with only layer 1 whole, even when synced every 2B: the merge is far behind joint training and no better than the 10B start model.",
    "Re-tuning the sub-model learning rate for 12 sub-models does not change the optimum.",
    "What does close the 12-sub-model gap is keeping more layers whole, which the next section covers."]


def sync12_section():
    """Box 5Q (restructured 2026-11-30, user request): the mixed-pool model (EMO 512e with 20% random document pools) next to EMO 512e, everything done with ONLY layer 1 whole:
    joint training, 4 / 8 fixed-group sub-models at LR 4e-4 (squares_big.sh mix20), the re-partitioned arms (squares_repartition100m.sh / _ext.sh) and the 12-sub-model run synced
    every 2B with its LR ablation (squares_sync12.sh). The layer ablation is box 5R."""
    R = ROOT / "sparse_experts/olmoe3_routing"; m = lambda tag, st: _ce(R / f"runs_heldout300b_{tag}/merged_match{st}/none")
    HB = {"mix20": "runs_heldout300b_mix20", "emo": "runs_heldout300b_emo"}
    jt = lambda mdl, st: _ce(R / HB[mdl] / ("emo_step19074/none" if (mdl, st) == ("emo", 19074) else f"baseline_step{st}/none"))
    if jt("mix20", 57221) is None: return ""
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; PTS = (("15.7B", 30000), ("20B", 38148), ("30B", 57221))
    def gap(tag, mdl, st):
        a, b = m(tag, st), jt(mdl, st); return "&ndash;" if a is None or b is None else f"{a - b:+.3f}"
    t_joint = ('<table class="num"><thead><tr><th>tokens</th><th>EMO 512e</th><th>mixed-pool EMO 512e</th></tr></thead><tbody>'
               + "".join(f"<tr><td>{tl}</td><td>{f(jt('emo', st))}</td><td>{f(jt('mix20', st))}</td></tr>" for tl, st in (("10B (start)", 19074),) + PTS) + "</tbody></table>")
    t_fixed = ('<table class="num"><thead><tr><th rowspan="2">tokens</th><th colspan="2">4 sub-models</th><th colspan="2">8 sub-models</th></tr>'
               "<tr><th>EMO 512e</th><th>mixed-pool</th><th>EMO 512e</th><th>mixed-pool</th></tr></thead><tbody>"
               + "".join(f"<tr><td>{tl}</td><td>{gap('emorand_lr4e-4', 'emo', st)}</td><td>{gap('mix20rand4', 'mix20', st)}</td><td>{gap('emorand8_lr4e-4', 'emo', st)}</td><td>{gap('mix20rand8', 'mix20', st)}</td></tr>" for tl, st in PTS)
               + "</tbody></table>")
    t_var = ('<table class="num"><thead><tr><th>tokens</th><th>4 sub-models,<br>fixed groups</th><th>4 sub-models,<br>re-partitioned every 5B</th><th>8 sub-models,<br>fixed groups</th>'
             "<th>8 sub-models,<br>re-partitioned every ~100M</th><th>12 sub-models,<br>synced every 2B</th></tr></thead><tbody>"
             + "".join(f"<tr><td>{tl}</td><td>{gap('mix20rand4', 'mix20', st)}</td><td>{gap('mix20rand4_rp5b', 'mix20', st) if st != 30000 else '&ndash;'}</td><td>{gap('mix20rand8', 'mix20', st)}</td>"
                       f"<td>{gap('mix20rand8_rp100m', 'mix20', st)}</td><td>{gap('mix20sync12_lr4e-4', 'mix20', st)}</td></tr>" for tl, st in PTS) + "</tbody></table>")
    LRS = ("1e-4", "2e-4", "4e-4", "8e-4"); cf = ROOT / "sparse_experts/olmoe3_squares_mix20sync12_choice.txt"; best = cf.read_text().strip() if cf.exists() else None
    t_lr = ""
    if any(m(f"mix20sync12_lr{lr}_val", 38148) is not None for lr in LRS):
        t_lr = ("<p><b>Sub-model learning rate for 12 sub-models</b> (held-out CE of the merged model at 20B; chosen on the selection sample):</p>"
                '<table class="num"><thead><tr><th>sub-model LR</th><th>selection sample</th><th>reporting sample</th></tr></thead><tbody>'
                + "".join(f"<tr><td>{'<b>' + lr + '</b> (chosen)' if lr == best else lr}</td><td>{f(m(f'mix20sync12_lr{lr}_val', 38148))}</td><td>{f(m(f'mix20sync12_lr{lr}', 38148))}</td></tr>" for lr in LRS) + "</tbody></table>")
    what = ("The mixed-pool model is the EMO 512e recipe with one change in pretraining: for 20% of the documents the expert pool is drawn at random instead of by relevance; the other 80% are "
            "trained as in EMO. It is trained from scratch to 10B like EMO 512e. This section collects what happens when it is split into sub-models, next to EMO 512e, in the original split where "
            "only expert layer 1 is whole and layers 2&ndash;9 are cut into random groups. All sub-models train at LR 4e-4 on a random split of the documents and are compared with the jointly "
            "trained model of their own start model. <b>Fixed groups:</b> the sub-models are never merged during training. <b>Re-partitioned:</b> merged and cut into newly drawn groups at the "
            "stated interval (section 14 has these runs to 61B and 130B). <b>Synced:</b> merged and cut again along the same groups.")
    btn = explorer_button("Compare the two models in the explorer", ["emo", "mix20"], ["baseline", "l4", "l8", "rp5", "rp100", "sync12", "start"])
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", btn
        + ("<ol>" + "".join(f"<li>{t}</li>" for t in SYNC12_TAKE) + "</ol>" if SYNC12_TAKE else "")
        + "<p><b>Joint training</b> (held-out CE):</p>" + t_joint
        + "<p><b>Fixed-group sub-models, gap to joint training</b> (merged model minus the jointly trained model of the same start model; negative = the merge is ahead):</p>" + t_fixed
        + "<p><b>Mixed-pool EMO 512e, every way of splitting tried with layer 1 whole</b> (gap to joint training):</p>" + t_var + t_lr)


SHARED4_TAKE = [   # short observations, one line each, no numbers
    "Four shared experts make the jointly trained model slightly better at every point, at about a tenth more active parameters.",
    "The 8-sub-model merge is still far behind joint training; the gap is only marginally smaller than with one shared expert.",
    "The 4-sub-model merge tracks joint training as closely as with one shared expert: level to 20B, slightly behind at 30B.",
    "So a larger shared, never-split part does not remove the cost of merging 8 sub-models."]


def shared4_section():
    """Box 5P (user request 2026-11-19): EMO 512e with 4 shared experts per MoE block (olmoe3_275m_emo_sh4_10b, from scratch), its joint baseline to 30B and its 4- / 8-square
    controls at LR 4e-4 (squares_shared4.sh), against the same arms of the 1-shared-expert EMO 512e model. Explorer panel emosh4."""
    R = ROOT / "sparse_experts/olmoe3_routing"; B4 = R / "runs_heldout300b_emosh4"; B1 = R / "runs_heldout300b_emo"
    A = {(4, 4): R / "runs_heldout300b_emosh4rand4", (8, 4): R / "runs_heldout300b_emosh4rand8", (4, 1): R / "runs_heldout300b_emorand_lr4e-4", (8, 1): R / "runs_heldout300b_emorand8_lr4e-4"}
    if _ce(B4 / "baseline_step19074/none") is None: return ""
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; g = lambda a, b: "&ndash;" if a is None or b is None else f"{a - b:+.3f}"
    def row(tl, st):
        j4 = _ce(B4 / f"baseline_step{st}/none"); j1 = _ce(B1 / (f"baseline_step{st}/none" if st != 19074 else "emo_step19074/none"))
        if st == 19074: return f"<tr><td>{tl}</td><td>{f(j1)}</td><td>{f(j4)}</td>" + "<td>&ndash;</td>" * 4 + "</tr>"
        m = {k: _ce(H / f"merged_match{st}/none") for k, H in A.items()}
        return (f"<tr><td>{tl}</td><td>{f(j1)}</td><td>{f(j4)}</td><td>{g(m[(4, 1)], j1)}</td><td>{g(m[(4, 4)], j4)}</td><td>{g(m[(8, 1)], j1)}</td><td>{g(m[(8, 4)], j4)}</td></tr>")
    tbl = ('<table class="num"><thead><tr><th rowspan="2">tokens</th><th colspan="2">joint training, CE</th><th colspan="2">4 sub-models merged,<br>gap to its joint model</th><th colspan="2">8 sub-models merged,<br>gap to its joint model</th></tr>'
           "<tr><th>1 shared</th><th>4 shared</th><th>1 shared</th><th>4 shared</th><th>1 shared</th><th>4 shared</th></tr></thead><tbody>"
           + "".join(row(tl, st) for tl, st in (("10B (start)", 19074), ("15.7B", 30000), ("20B", 38148), ("30B", 57221))) + "</tbody></table>")
    what = ("Every MoE block of the EMO 512e model has one shared expert: a full-width feed-forward that every token passes through, next to its 16 routed experts. This arm has four "
            "(all always active, mixed by a small learned gate) and is otherwise the EMO 512e recipe, trained from scratch to 10B. The routed side is unchanged, so the model is about 10% "
            "larger in active parameters (305M against 277M). From 10B it is split exactly like the EMO 512e controls: 4 or 8 sub-models with random expert groups, the same random "
            "document packs, sub-model LR 4e-4, merged at 15.7B, 20B and 30B. Shared experts are never split: every sub-model holds all four and they are averaged at the merge.")
    btn = explorer_button("Compare with EMO 512e in the explorer", ["emo", "emosh4"], ["baseline", "l4", "l8", "s4", "s8", "start"])
    done = all(_ce(H / "merged_match57221/none") is not None for k, H in A.items() if k[1] == 4) and _ce(B4 / "baseline_step57221/none") is not None
    pending = "" if done else '<p class="note">Runs still training or awaiting evaluation show a dash.</p>'
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", btn + "<p>Held-out CE. Gap = merged model minus the jointly trained model with the same number of shared experts (negative = the merge is ahead).</p>" + tbl + pending
                                                          + ("<ol>" + "".join(f"<li>{t}</li>" for t in SHARED4_TAKE) + "</ol>" if SHARED4_TAKE and done else ""))


REPART_OFTEN_TAKE = [   # short observations, one line each, no numbers
    "Re-partitioning every ~100M tokens removes more than half of the 8-sub-model merge's gap to joint training, and the remaining gap grows only slowly.",
    "That gain is in the merge: its sub-models alone are no better than the fixed-group ones.",
    "With 4 sub-models, re-partitioning every 5B changes nothing measurable up to 30B; the fixed-group merge is already ahead of joint training there.",
    "The 4-sub-model merge's lead over joint training shrinks steadily and is gone at 61B.",
    "From 61B to 130B the re-partitioned 4-sub-model merge stays just behind joint training and does not drift further away."]


def repartition_often_section():
    """Box 5O (user requests 2026-11-15 / 2026-11-17): mixed-pool EMO 512e (20% random pools), sub-model LR 4e-4. 8 squares re-merged + re-partitioned every ~100M tokens
    (squares_repartition100m.sh to 30B, squares_repartition_ext.sh rp100m61 to 61B), 4 squares every 5B (rp5b), joint baseline to 61B. Explorer lines rp100 / srp100 / rp5 / srp5."""
    R = ROOT / "sparse_experts/olmoe3_routing"; HB = R / "runs_heldout300b_mix20"; H1 = R / "runs_heldout300b_mix20rand8_rp100m"; H5 = R / "runs_heldout300b_mix20rand4_rp5b"
    C4 = R / "runs_heldout300b_mix20rand4"; C8 = R / "runs_heldout300b_mix20rand8"
    if not any(_ce(H / f"merged_match{st}/none") is not None for H in (H1, H5) for st in (30000, 38148, 57221)): return ""
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; m = lambda H, st: _ce(H / f"merged_match{st}/none") if st else None
    PTS = [("15.7B", 30000, 30000, None), ("20B", 38148, 38148, 38148), ("30B", 57221, 57221, 57221), ("35B", 66481, 66481, 66757), ("61B", 116479, 116479, 116479),
           ("70B", 133513, None, 133513), ("80B", 152589, None, 152589), ("90B", 171661, None, 171661), ("100B", 190737, None, 190737), ("110B", 209809, None, 209809), ("120B", 228881, None, 228881), ("130B", 247956, None, 247956)]
    PTS = [p for p in PTS if p[1] <= 116479 or _ce(HB / f"baseline_step{p[1]}/none") is not None or m(H5, p[3]) is not None]   # rows of the 130B extension appear as they are evaluated   # label, joint step, 8-square step, 5B-arm step
    rows = "".join(f"<tr><td>{tl}</td><td>{f(_ce(HB / f'baseline_step{sj}/none'))}</td><td>{f(m(H1, s8))}</td><td>{f(m(C8, s8))}</td><td>{f(m(H5, s5))}</td><td>{f(m(C4, s8))}</td></tr>" for tl, sj, s8, s5 in PTS)   # m() returns None for a step of None
    tbl = ('<table class="num"><thead><tr><th>tokens</th><th>joint</th><th>8 sub-models,<br>every ~100M</th><th>8 sub-models,<br>fixed groups</th><th>4 sub-models,<br>every 5B</th><th>4 sub-models,<br>fixed groups</th></tr></thead><tbody>' + rows + "</tbody></table>")
    what = ("Start model: mixed-pool EMO 512e at 10B (20% of documents get a random expert pool). All sub-models train at LR 4e-4. At every re-partition the sub-models are merged (optimizer state "
            "carried) and the merged model is cut into new sub-models with freshly drawn random expert groups (layer 1 whole). <b>8 sub-models:</b> re-partitioned every ~100M tokens, about 24 steps "
            "of each sub-model. <b>4 sub-models:</b> re-partitioned every 5B tokens. Documents are the fixed-group controls' random document packs up to 30B (same documents, same order); after 30B "
            "each sub-model reads its own contiguous slice of the training stream, a random subset of the documents. The fixed-group controls stop at 30B; the 8-sub-model run stops at 61B; "
            "joint training and the 4-sub-model run continue to 130B.")
    btn = explorer_button("Show these runs in the explorer", ["mix20"], ["baseline", "l4", "l8", "rp5", "srp5", "rp100", "srp100", "start"])
    pending = "" if m(H1, 116479) is not None else '<p class="note">The 8-sub-model run is still training towards 61B; its 61B cell fills in when it is evaluated.</p>'
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", btn + "<p>Held-out CE of the merged models (the 35B row is 34.9B for joint and 8 sub-models, 35.0B for 4).</p>" + tbl + pending
                                                          + "<ol>" + "".join(f"<li>{t}</li>" for t in REPART_OFTEN_TAKE) + "</ol>")


def kmeans_section():
    """Box 5N (user request 2026-11-15): EMO 512e 8-square control at LR 4e-4 with k-means expert groups (partition_kmeans.py, squares_kmeans.sh), 10B -> 20B. Explorer lines km8 / skm8."""
    R = ROOT / "sparse_experts/olmoe3_routing"; HK = R / "runs_heldout300b_emokm8"; HRD = R / "runs_heldout300b_emorand8_lr4e-4"; HB = R / "runs_heldout300b_emo"
    if not any(_ce(HK / f"merged_match{st}/none") is not None for st in (30000, 38148)): return ""
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    def mean(H, st):
        v = [_ce(H / f"sub{g}_match{st}/none") for g in range(8)]; return sum(v) / 8 if all(x is not None for x in v) else None
    rows = "".join(f"<tr><td>{tl}</td><td>{f(_ce(HK / f'merged_match{st}/none'))}</td><td>{f(_ce(HRD / f'merged_match{st}/none'))}</td><td>{f(_ce(HB / f'baseline_step{st}/none'))}</td><td>{f(mean(HK, st))}</td><td>{f(mean(HRD, st))}</td></tr>"
                   for st, tl in ((30000, "15.7B"), (38148, "20B")))
    tbl = ('<table class="num"><thead><tr><th>tokens</th><th>merged, k-means</th><th>merged, random</th><th>joint</th><th>alone, k-means</th><th>alone, random</th></tr></thead><tbody>' + rows + "</tbody></table>")
    what = ("The 8-sub-model control of the EMO 512e model at sub-model LR 4e-4 with one change: in every layer 2&ndash;9 the experts are grouped by k-means (k = 8) on their "
            "router rows instead of at random, giving groups of 25 to 124 experts; clusters are matched across layers by centroid similarity and layer 1 stays whole. "
            "Documents, learning rate and matched points are the random-group control's.")
    btn = explorer_button("Show the k-means sub-models in the explorer", ["emo"], ["baseline", "l8", "s8", "km8", "skm8", "start"])
    # how the groups are formed + their sizes (user request 2026-11-16); groups_stats.json: cosine statistics of the router rows / cluster centroids
    SQK = ROOT / "sparse_experts/olmoe3_squares_emokm8"; G = _jload(SQK / "groups.json"); ST = _jload(SQK / "groups_stats.json") or {}; how = ""
    if G:
        sz = {l: G["sizes"][str(l)] for l in range(2, 10)}; lo = min(min(v) for v in sz.values()); hi = max(max(v) for v in sz.values())
        shade = lambda n: f'background:rgba(190,24,93,{0.06 + 0.5 * (n - lo) / max(1, hi - lo):.2f})'
        m = ST.get("matched", {}); u = ST.get("unmatched", {})
        srows = "".join(f"<tr><td>layer {l}</td>" + "".join(f'<td style="{shade(n)}">{n}</td>' for n in sz[l]) + (f"<td>{m[str(l)]:.2f} / {u[str(l)]:.2f}</td>" if str(l) in m else "<td>&ndash;</td>") + "</tr>" for l in range(2, 10))
        tot = [sum(sz[l][g] for l in sz) for g in range(8)]
        srows += "<tr><td><b>layers 2&ndash;9</b></td>" + "".join(f"<td><b>{n}</b></td>" for n in tot) + "<td></td></tr>"
        stbl = ('<table class="num"><thead><tr><th></th>' + "".join(f"<th>sub-model {g + 1}</th>" for g in range(8)) + "<th>similarity to the layer above:<br>matched / other clusters</th></tr></thead><tbody>" + srows + "</tbody></table>")
        w = ST.get("within", {}); bt = ST.get("between", {})
        tight = (f" The clusters are loose: two experts of the same cluster have a mean cosine of {min(w.values()):.2f}&ndash;{max(w.values()):.2f} between their router rows, "
                 f"against {min(bt.values()):.2f}&ndash;{max(bt.values()):.2f} for experts of different clusters." if w and bt else "")
        how = card("info", "How the groups are formed", "<ul>"
            "<li><b>Within a layer.</b> An expert's router row is the direction of the hidden state that makes the router pick it, so experts with similar rows are picked for similar tokens. "
            "K-means on the rows (scaled to unit length) puts each layer's 512 experts into 8 clusters. Nothing forces the clusters to be equal, so their sizes differ." + tight + "</li>"
            "<li><b>Across layers.</b> Each layer is clustered on its own, so a sub-model needs one cluster picked from every layer. All routers read the same residual stream, which makes "
            "cluster centres comparable between neighbouring layers: starting from layer 9, each layer's 8 clusters are paired one-to-one with the 8 clusters of the layer above so that paired "
            "centres point as much alike as possible. A sub-model is one such chain of paired clusters, so it holds experts that fire for similar hidden states all the way up.</li>"
            "<li><b>How good the pairing is.</b> Paired cluster centres have a cosine of about 0.4&ndash;0.6 with each other, unpaired ones 0.0&ndash;0.2 (last column), so the chains follow real structure.</li>"
            "<li><b>Sizes.</b> Experts per sub-model in each layer (the random control has 64 everywhere). Layer 1 is kept whole in every sub-model.</li></ul>" + stbl)
    return card("info", "Setup", f"<p>{what}</p>") + how + card("results", "Results", btn + "<p>Held-out CE; alone = mean of the 8 sub-models.</p>" + tbl + "<ol>" + "".join(f"<li>{t}</li>" for t in KMEANS_TAKE) + "</ol>")


SCRATCH_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04)
    "Split at the random init, every sub-model trains: its loss falls from the first steps, and the sub-models of an arm stay indistinguishable from one another.",
    "Merging works even this early: the merged model is level with its sub-models at every probe step and marginally better by step one hundred.",
    "At the same total tokens the merge is far behind joint training in the first hundred steps, and eight sub-models are further behind than four: each sub-model has taken only a quarter or an eighth of the updates the joint model took on the same tokens."]
SCRATCH_TAKE_10B = [
    "Split at the random init, the merged model is far behind joint training at every point of the first 10B tokens, many times the gap of any split that starts from a 10B joint checkpoint, and eight sub-models are much further behind than four.",
    "The sub-models themselves keep learning: alone, each improves steadily through the whole window, although a sub-model trained on its share of 10B tokens only reaches about where joint training stood at 2.6B.",
    "The merge does not follow them: the merged model is clearly worse than its sub-models at the first point already, and it stops improving early and then gets worse through the second half of the window (from the first point on with four sub-models, from the second with eight), so the cost of merging grows as the sub-models train.",
    "Sub-model learning rate does not fix it: a higher rate makes the sub-models better alone but their merge worse, and a lower rate makes both worse.",
    "The load-balancing weight makes almost no difference to the merge."]


def scratch_section():
    """Box 5M (user request 2026-11-13): standard MoE 512e split into 4 / 8 random squares at the random init (step0 of olmoe3_275m_scratch_joint_steps800),
    documents of the run's own first 10B tokens split at random. Probe: 100 square steps, merges at 10..100 vs the joint run's first 800 steps
    (squares_scratch_probe.sh). 10B arms and LR / LB ablations stopped at 2.6B: squares_scratch.sh; joint baseline = olmoe3_275m_10b."""
    HP = ROOT / "sparse_experts/olmoe3_routing/runs_heldout300b_scratch_steps"; HT = ROOT / "sparse_experts/olmoe3_routing/runs_heldout300b_scratch"
    c = lambda H, n: _ce(H / n / "none")
    def mean(v): return sum(v) / len(v) if v and all(x is not None for x in v) else None
    if c(HP, "joint_step0") is None: return ""
    PS = [10, 20, 30, 50, 70, 100]; JS = [0, 10, 20, 30, 50, 70, 100, 150, 200, 300, 400, 600, 800]
    what = ("The standard-routing 512e model is cut into 4 groups of 128 or 8 groups of 64 random experts per layer (layer 1 whole) <b>before any training</b>: every sub-model starts from the same random "
            "initialisation, sliced. The documents of the joint run's own first 10B tokens are split uniformly at random into 4 or 8 packs, one per sub-model. Each sub-model trains on its pack with the "
            "joint recipe (peak LR 8e-4, load-balancing weight 0.01, global batch of 0.5M tokens) and a linear warm-up of 2000/K steps, which is the joint run's 2,000-step warm-up measured in tokens "
            "(K sub-models together consume K batches per step). The sub-models are never merged during training; at each evaluation point their checkpoints are merged with token-share weights and "
            "the merge and every sub-model alone are scored on the 300B held-out sample. The reference is always joint training from the same random initialisation on the same stream.")
    js = {st: c(HP, f"joint_step{st}") for st in JS}
    xs = sorted(set(JS) | {4 * st for st in PS} | {8 * st for st in PS}); lab = {0, 100, 200, 300, 400, 600, 800}
    MT = lambda x: x * 0.524288   # joint steps -> million tokens (one global batch = 524,288 tokens)
    tok_chart = line_chart([MT(x) for x in xs], [{"name": "joint training", "y": [js.get(x) for x in xs], "color": "#059669", "gap": True},
                                {"name": "merged 4 sub-models", "y": [c(HP, f"k4_merged_step{x // 4}") if x % 4 == 0 and x // 4 in PS else None for x in xs], "color": "#2563eb", "gap": True},
                                {"name": "merged 8 sub-models", "y": [c(HP, f"k8_merged_step{x // 8}") if x % 8 == 0 and x // 8 in PS else None for x in xs], "color": "#ea580c", "gap": True},
                                {"name": "4 sub-models alone, mean", "y": [mean([c(HP, f"k4_sub{g}_step{x // 4}") for g in range(4)]) if x % 4 == 0 and x // 4 in PS else None for x in xs], "color": "#2563eb", "dotted": True, "gap": True},
                                {"name": "8 sub-models alone, mean", "y": [mean([c(HP, f"k8_sub{g}_step{x // 8}") for g in range(8)]) if x % 8 == 0 and x // 8 in PS else None for x in xs], "color": "#ea580c", "dotted": True, "gap": True}],
                           title="First 100 steps of every sub-model, plotted against the tokens the whole arm has trained on", x_label="tokens trained on, summed over all sub-models of an arm (millions)", xlabels=[f"{MT(x):.0f}M" if x in lab else "" for x in xs], W=640, H=380)
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; td = "padding:2px 10px;text-align:right"
    ptab = ("<table style='border-collapse:collapse;font-size:13px'><tr>" + "".join(f"<th style='{td}'>{h}</th>" for h in
            ("steps per sub-model", "4 sub-models: tokens", "merged 4", "4 alone, mean", "joint, same tokens", "8 sub-models: tokens", "merged 8", "8 alone, mean", "joint, same tokens")) + "</tr>"
            + "".join(f"<tr><td style='{td}'>{st}</td><td style='{td}'>{MT(4 * st):.0f}M</td><td style='{td}'>{f(c(HP, f'k4_merged_step{st}'))}</td><td style='{td}'>{f(mean([c(HP, f'k4_sub{g}_step{st}') for g in range(4)]))}</td><td style='{td}'>{f(js.get(4 * st))}</td>"
                      f"<td style='{td}'>{MT(8 * st):.0f}M</td><td style='{td}'>{f(c(HP, f'k8_merged_step{st}'))}</td><td style='{td}'>{f(mean([c(HP, f'k8_sub{g}_step{st}') for g in range(8)]))}</td><td style='{td}'>{f(js.get(8 * st))}</td></tr>" for st in PS) + "</table>")
    out = card("info", "Setup", f"<p>{what}</p>")
    out += card("results", "First 100 steps", CHART_CSS + tok_chart + f"<p>Held-out CE; the random initialisation scores {f(js[0])}. The x-axis is training tokens in millions. One step is one batch of 524,288 tokens (about 0.5M), for the joint model and for every sub-model alike, so the joint model after 800 steps has trained on 419M tokens, 4 sub-models after 100 steps each on 4 &times; 100 batches = 210M, and 8 sub-models after 100 steps each on 8 &times; 100 batches = 419M. Each line is placed at the tokens its whole arm has trained on, so points above one another have seen the same amount of data. A sub-model alone keeps only a quarter or an eighth of the experts.</p>" + ptab
                + "<ol>" + "".join(f"<li>{t}</li>" for t in SCRATCH_TAKE) + "</ol>")
    # ---- 10B arms and ablations (fill in as their points are scored) ----
    MS = [5000, 10000, 15000, 19074]; TOK = {5000: "2.6B", 10000: "5.2B", 15000: "7.9B", 19074: "10B"}; base = [c(HT, f"baseline_step{m}") for m in MS]
    arm = lambda K, lr, lb, m: c(HT, f"k{K}_lr{lr}_lb{lb}_merged_match{m}")
    sub = lambda K, lr, lb, m: mean([c(HT, f"k{K}_lr{lr}_lb{lb}_sub{g}_match{m}") for g in range(K)])
    main = {K: [arm(K, "8e-4", "1e-2", m) for m in MS] for K in (4, 8)}
    rows = [("LR 4e-4", "4e-4", "1e-2"), ("LR 8e-4 (main arm)", "8e-4", "1e-2"), ("LR 1.6e-3", "1.6e-3", "1e-2"), ("LB 0.001", "8e-4", "1e-3"), ("LB 0.01 (main arm)", "8e-4", "1e-2"), ("LB 0.1", "8e-4", "1e-1")]
    if any(arm(K, lr, lb, m) is not None for K in (4, 8) for _, lr, lb in rows for m in MS):
        ch = line_chart([2.6, 5.2, 7.9, 10.0], [{"name": "joint training", "y": base, "color": "#059669"},
                         {"name": "merged 4 sub-models", "y": main[4], "color": "#2563eb"}, {"name": "merged 8 sub-models", "y": main[8], "color": "#ea580c"},
                         {"name": "4 sub-models alone, mean", "y": [sub(4, "8e-4", "1e-2", m) for m in MS], "color": "#2563eb", "dotted": True},
                         {"name": "8 sub-models alone, mean", "y": [sub(8, "8e-4", "1e-2", m) for m in MS], "color": "#ea580c", "dotted": True}],
                        title="First 10B tokens from scratch (LR 8e-4, LB 0.01)", x_label="tokens trained", xfmt=lambda v: f"{v:g}B", W=560, H=340)
        tab = ("<table style='border-collapse:collapse;font-size:13px'><tr>" + "".join(f"<th style='{td}'>{h}</th>" for h in ("tokens", "joint", "merged 4", "4 alone", "merged 8", "8 alone")) + "</tr>"
               + "".join(f"<tr><td style='{td}'>{TOK[m]}</td><td style='{td}'>{f(base[i])}</td><td style='{td}'>{f(main[4][i])}</td><td style='{td}'>{f(sub(4, '8e-4', '1e-2', m))}</td>"
                         f"<td style='{td}'>{f(main[8][i])}</td><td style='{td}'>{f(sub(8, '8e-4', '1e-2', m))}</td></tr>" for i, m in enumerate(MS)) + "</table>")
        abl = ("<p>Sub-model LR and load-balancing weight, merged model at 2.6B tokens (joint training: " + f(base[0]) + "). One knob changes at a time; the joint baseline is not re-tuned.</p>"
               "<table style='border-collapse:collapse;font-size:13px'><tr>" + "".join(f"<th style='{td}'>{h}</th>" for h in ("sub-model setting", "merged 4", "merged 8")) + "</tr>"
               + "".join(f"<tr><td style='{td};text-align:left'>{n}</td><td style='{td}'>{f(arm(4, lr, lb, 5000))}</td><td style='{td}'>{f(arm(8, lr, lb, 5000))}</td></tr>" for n, lr, lb in rows) + "</table>")
        out += card("results", "First 10B tokens", CHART_CSS + ch + tab + abl + ("<ol>" + "".join(f"<li>{t}</li>" for t in SCRATCH_TAKE_10B) + "</ol>" if SCRATCH_TAKE_10B else "<p>Points still being scored are shown as &ndash;.</p>"))
    else:
        out += card("info", "First 10B tokens", "<p>The 4- and 8-sub-model arms have trained through 10B tokens from the random initialisation, with LR (4e-4, 1.6e-3) and load-balancing (0.001, 0.1) ablation arms "
                    "stopped at 2.6B; their merges are being scored. Joint training on the held-out sample: " + ", ".join(f"{f(b)} at {TOK[m]}" for m, b in zip(MS, base)) + ".</p>")
    return out


ZOOM_CHART_JS = r"""<script>(function(){
function nice(lo,hi,n){var st=(hi-lo)/n,m=Math.pow(10,Math.floor(Math.log10(st))),f=st/m;st=(f<1.5?1:f<3?2:f<7?5:10)*m;var t=[],v=Math.ceil(lo/st)*st;for(;v<=hi+1e-9;v+=st)t.push(+v.toFixed(10));return [t,st];}
function fmtTok(m){return m>=1000?(+(m/1000).toPrecision(4))+'B':(+m.toPrecision(4))+'M';}
document.querySelectorAll('.zc').forEach(function(el){
  var D=JSON.parse(el.getAttribute('data-z')),W=D.W,H=D.H,x0=58,y0=12,pw=W-x0-20,ph=H-y0-46,NS='http://www.w3.org/2000/svg';
  var all=[];D.series.forEach(function(s){s.p.forEach(function(p){all.push(p);});});
  var full={xa:Math.log10(Math.min.apply(null,all.map(function(p){return p[0];}))),xb:Math.log10(Math.max.apply(null,all.map(function(p){return p[0];}))),ya:Math.min.apply(null,all.map(function(p){return p[1];})),yb:Math.max.apply(null,all.map(function(p){return p[1];}))};
  var px=(full.xb-full.xa)*0.02,py=(full.yb-full.ya)*0.04;full={xa:full.xa-px,xb:full.xb+px,ya:full.ya-py,yb:full.yb+py};
  var dom=Object.assign({},full),svg=el.querySelector('svg'),tip=el.querySelector('.zc-tip'),btn=el.querySelector('.zc-reset'),id='zc'+Math.random().toString(36).slice(2);
  function X(v){return x0+(Math.log10(v)-dom.xa)/(dom.xb-dom.xa)*pw;} function Y(v){return y0+(dom.yb-v)/(dom.yb-dom.ya)*ph;}
  function mk(n,a,t){var e=document.createElementNS(NS,n);for(var k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;svg.appendChild(e);return e;}
  var pts=[];
  function draw(){
    while(svg.firstChild)svg.removeChild(svg.firstChild);pts=[];
    var cp=mk('clipPath',{id:id});var r=document.createElementNS(NS,'rect');r.setAttribute('x',x0);r.setAttribute('y',y0);r.setAttribute('width',pw);r.setAttribute('height',ph);cp.appendChild(r);
    var yt=nice(dom.ya,dom.yb,5),dec=Math.max(0,Math.min(4,-Math.floor(Math.log10(yt[1]))));
    yt[0].forEach(function(t){mk('line',{x1:x0,x2:x0+pw,y1:Y(t),y2:Y(t),stroke:'#e5e7eb'});mk('text',{x:x0-6,y:Y(t)+4,'font-size':11,'text-anchor':'end',fill:'#475569'},t.toFixed(dec));});
    var xt=[],lo=Math.pow(10,dom.xa),hi=Math.pow(10,dom.xb);
    for(var k=Math.floor(dom.xa)-1;k<=Math.ceil(dom.xb);k++)[1,2,5].forEach(function(f){var v=f*Math.pow(10,k);if(v>=lo&&v<=hi)xt.push(v);});
    if(xt.length<4)xt=nice(lo,hi,6)[0].filter(function(v){return v>0;});
    xt.forEach(function(v){mk('line',{x1:X(v),x2:X(v),y1:y0+ph,y2:y0+ph+4,stroke:'#94a3b8'});mk('text',{x:X(v),y:y0+ph+17,'font-size':11,'text-anchor':'middle',fill:'#475569'},fmtTok(v));});
    mk('line',{x1:x0,x2:x0+pw,y1:y0+ph,y2:y0+ph,stroke:'#94a3b8'});mk('line',{x1:x0,x2:x0,y1:y0,y2:y0+ph,stroke:'#94a3b8'});
    mk('text',{x:x0+pw/2,y:H-6,'font-size':11,'text-anchor':'middle',fill:'#475569'},D.xl);
    mk('text',{transform:'translate(13,'+(y0+ph/2)+') rotate(-90)','font-size':11,'text-anchor':'middle',fill:'#475569'},'CE');
    D.series.forEach(function(s){
      mk('polyline',{fill:'none',stroke:s.c,'stroke-width':s.w||1.8,'stroke-dasharray':s.d?'2,3':'none','clip-path':'url(#'+id+')',points:s.p.map(function(p){return X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1);}).join(' ')});
      s.p.forEach(function(p){var a=X(p[0]),b=Y(p[1]);if(a<x0-1||a>x0+pw+1||b<y0-1||b>y0+ph+1)return;if(!s.d)mk('circle',{cx:a,cy:b,r:2.6,fill:s.c});pts.push([a,b,s,p]);});});
    btn.style.display=(dom.xa===full.xa&&dom.xb===full.xb&&dom.ya===full.ya&&dom.yb===full.yb)?'none':'inline-block';
  }
  var sel=null,box=null;
  function pos(e){var r=svg.getBoundingClientRect(),k=W/r.width;return [(e.clientX-r.left)*k,(e.clientY-r.top)*k];}
  svg.addEventListener('mousedown',function(e){var p=pos(e);if(p[0]<x0||p[0]>x0+pw||p[1]<y0||p[1]>y0+ph)return;sel=p;box=mk('rect',{x:p[0],y:p[1],width:0,height:0,fill:'#2563eb22',stroke:'#2563eb','stroke-dasharray':'3,2'});e.preventDefault();});
  svg.addEventListener('mousemove',function(e){var p=pos(e);
    if(sel){var a=Math.max(x0,Math.min(x0+pw,p[0])),b=Math.max(y0,Math.min(y0+ph,p[1]));box.setAttribute('x',Math.min(a,sel[0]));box.setAttribute('y',Math.min(b,sel[1]));box.setAttribute('width',Math.abs(a-sel[0]));box.setAttribute('height',Math.abs(b-sel[1]));tip.style.display='none';return;}
    var best=null,bd=400;pts.forEach(function(q){var d=(q[0]-p[0])*(q[0]-p[0])+(q[1]-p[1])*(q[1]-p[1]);if(d<bd){bd=d;best=q;}});
    if(!best){tip.style.display='none';return;}
    var r=svg.getBoundingClientRect(),k=r.width/W;tip.style.display='block';tip.style.left=(best[0]*k+12)+'px';tip.style.top=(best[1]*k-10)+'px';
    tip.innerHTML='<b style="color:'+best[2].c+'">'+best[2].n+'</b><br>'+fmtTok(best[3][0])+' tokens &middot; CE '+best[3][1].toFixed(3);});
  svg.addEventListener('mouseleave',function(){tip.style.display='none';});
  window.addEventListener('mouseup',function(e){if(!sel)return;var p=pos(e),a=Math.max(x0,Math.min(x0+pw,p[0])),b=Math.max(y0,Math.min(y0+ph,p[1])),s=sel;sel=null;
    if(Math.abs(a-s[0])>6&&Math.abs(b-s[1])>6){var xa=dom.xa+(Math.min(a,s[0])-x0)/pw*(dom.xb-dom.xa),xb=dom.xa+(Math.max(a,s[0])-x0)/pw*(dom.xb-dom.xa),yb=dom.yb-(Math.min(b,s[1])-y0)/ph*(dom.yb-dom.ya),ya=dom.yb-(Math.max(b,s[1])-y0)/ph*(dom.yb-dom.ya);dom={xa:xa,xb:xb,ya:ya,yb:yb};}
    draw();});
  svg.addEventListener('dblclick',function(){dom=Object.assign({},full);draw();});
  btn.addEventListener('click',function(){dom=Object.assign({},full);draw();});
  draw();});})();</script>"""


def zoom_chart(series, *, title, x_label, W=980, H=520):
    """Line chart with drag-to-zoom (user request 2026-11-15): drag a rectangle over the plot to zoom into it (both axes), double-click or the button to reset;
    hovering a point shows its series, tokens and CE. series: dicts(n=name, c=colour, d=dotted, p=[[x in million tokens, y], ...]); log x axis."""
    data = html.escape(json.dumps({"W": W, "H": H, "xl": x_label, "series": series}), quote=True)
    return (f'<div class="zc" data-z="{data}" style="position:relative;display:inline-block;max-width:100%"><div class="lc-title">{title}</div>'
            f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="max-width:100%;height:auto;cursor:crosshair;user-select:none"></svg>'
            '<div class="zc-tip" style="display:none;position:absolute;pointer-events:none;background:#fff;border:1px solid #cbd5e1;border-radius:4px;padding:4px 8px;font-size:12px;box-shadow:0 1px 4px #0002;white-space:nowrap;z-index:5"></div>'
            '<div style="font-size:12px;color:#64748b;margin:2px 0 0 58px">Drag over the plot to zoom into a region; double-click to reset. '
            '<button type="button" class="zc-reset" style="display:none;font-size:12px;padding:1px 8px;margin-left:6px;cursor:pointer">Reset zoom</button></div></div>')


BRANCH_TAKE = [
    "The later the split, the smaller its cost: after 100M tokens of split training the merged model trails joint training by a wide margin when split within the first few million tokens, and the margin shrinks steadily with every later branch point.",
    "Split after 1B tokens, four sub-models merged are level with joint training 100M tokens later, and eight are only slightly behind.",
    "Eight sub-models are behind four at every branch point, and the difference between them shrinks along with the gap itself.",
    "The transition is in how the merge relates to its sub-models: up to about 100M tokens of joint training the merged model is no better than a sub-model alone; from about 200M on it is better, and by more at each later branch point.",
    "There is no sharp switch: both the gap to joint training and the merge's advantage over its sub-models change gradually across the first billion tokens.",
    "Early splits show no jump at the split: the merged model simply improves more slowly than joint training. From about 200M tokens on with eight sub-models and about 400M with four, the first merge after the split is worse than the model that was split, the same immediate jump as in the first-steps probes of the 10B models, and the branch then recovers below its starting point within its 100M tokens."]


def branch_section():
    """Box 5M, branch-point experiment (user request 2026-11-15): the joint standard-MoE 512e run olmoe3_275m_scratch_joint_1b split into 4 / 8 random
    sub-models at nine log-spaced points of its first 1B tokens (joint steps 10 .. 1907), each branch trained for the next 100M tokens in total and scored
    at 8 points (squares_branch.sh). One chart: the joint curve with every branch's merged model and its sub-models' mean."""
    import math
    HB = ROOT / "sparse_experts/olmoe3_routing/runs_heldout300b_branch"; LG = ROOT / "sparse_experts/olmoe3_squares_branch/logs"
    c = lambda n: _ce(HB / n / "none")
    BS = [10, 25, 50, 100, 200, 400, 800, 1300, 1907]; MT = lambda st: st * 0.524288
    jsteps = sorted({b + o for b in BS for o in (0, 48, 96, 144, 191)}); J = {st: c(f"joint_step{st}") for st in jsteps}; J = {k: v for k, v in J.items() if v is not None}
    if len(J) < 5: return ""
    def jat(st):   # joint CE at a joint step, linear interpolation between scored checkpoints
        ks = sorted(J)
        if st in J: return J[st]
        lo = max((k for k in ks if k < st), default=None); hi = min((k for k in ks if k > st), default=None)
        if lo is None or hi is None: return None
        return J[lo] + (J[hi] - J[lo]) * (st - lo) / (hi - lo)
    def mean(v): return sum(v) / len(v) if v and all(x is not None for x in v) else None
    br = {}   # (B, K) -> list of (joint-step-equivalent, merged, sub mean)
    for B in BS:
        for K in (4, 8):
            f = LG / f"b{B}_k{K}/steps.txt"
            if not f.exists(): continue
            pts = [(B + K * s, c(f"b{B}_k{K}_merged_s{s}"), mean([c(f"b{B}_k{K}_sub{g}_s{s}") for g in range(K)])) for s in map(int, f.read_text().split())]
            if all(p[1] is not None for p in pts): br[(B, K)] = pts
    what = ("The joint standard-MoE 512e run from the random initialisation is checkpointed at nine log-spaced points of its first 1B tokens (joint steps 10, 25, 50, 100, 200, 400, 800, 1,300 and 1,907, "
            "i.e. 5M to 1B tokens). From each point the model is cut into 4 or 8 random sub-models (the from-scratch arms' expert groups; optimizer state carried) which train for the next 100M tokens of the "
            "stream in total, split at random, about 48 steps each for 4 sub-models and 24 for 8. The sub-models continue the joint run's learning-rate ramp at the same tokens, so a branch differs from joint "
            "training only by the split. Every 12.6M tokens the sub-models are merged and the merge and each sub-model alone are scored; the joint run is scored at the branch point and 25M, 50M, 75M and "
            "100M tokens later.")
    out = card("info", "Where does splitting start to work? Branching off the joint run", f"<p>{what}</p>")
    if not br:
        return out + card("info", "Branches", "<p>The joint run is scored (" + ", ".join(f"{J[b]:.2f} at {MT(b):.0f}M" for b in BS if b in J) + "); the branches are training and being scored, two at a time.</p>")
    zs = [{"n": "joint training", "c": "#059669", "w": 2.2, "p": [[MT(x), J[x]] for x in sorted(J)]}]
    for (B, K), pts in sorted(br.items()):
        col = "#2563eb" if K == 4 else "#ea580c"; start = [[MT(B), J[B]]] if B in J else []
        zs.append({"n": f"merged {K} sub-models, split after {MT(B):.0f}M", "c": col, "p": start + [[MT(p[0]), p[1]] for p in pts]})
        zs.append({"n": f"{K} sub-models alone (mean), split after {MT(B):.0f}M", "c": col, "d": True, "p": start + [[MT(p[0]), p[2]] for p in pts if p[2] is not None]})
    lab = set(BS); TL = lambda st: "1B" if st == 1907 else f"{MT(st):.0f}M"
    legend = ('<div style="font-size:12px;margin:2px 0 8px 46px">' + "".join(f'<span style="display:inline-block;margin-right:14px"><span style="display:inline-block;width:18px;border-top:2px {sty} {col};vertical-align:middle"></span> {n}</span>'
              for n, col, sty in (("joint training", "#059669", "solid"), ("merged 4 sub-models", "#2563eb", "solid"), ("merged 8 sub-models", "#ea580c", "solid"), ("4 sub-models alone, mean", "#2563eb", "dotted"), ("8 sub-models alone, mean", "#ea580c", "dotted"))) + "</div>")
    ch = zoom_chart(zs, title="Joint training with 4- and 8-sub-model branches of 100M tokens each", x_label="tokens trained on (log scale); every branch starts on the joint line") + ZOOM_CHART_JS
    # end-of-branch summary: gap to joint at the same tokens, and merge cost (merged minus sub-models' mean)
    f = lambda v: "&ndash;" if v is None else f"{v:.3f}"; g = lambda a, b: None if a is None or b is None else a - b; td = "padding:2px 10px;text-align:right"
    end = {k: v[-1] for k, v in br.items()}; BX = [b for b in BS if (b, 4) in end or (b, 8) in end]
    gap = line_chart([math.log10(b) for b in BX], [{"name": f"merged {K} minus joint", "y": [g(end[(b, K)][1], jat(end[(b, K)][0])) if (b, K) in end else None for b in BX], "color": col, "gap": True} for K, col in ((4, "#2563eb"), (8, "#ea580c"))]
                     + [{"name": f"merged {K} minus its sub-models' mean", "y": [g(end[(b, K)][1], end[(b, K)][2]) if (b, K) in end else None for b in BX], "color": col, "dashed": True, "gap": True} for K, col in ((4, "#2563eb"), (8, "#ea580c"))],
                     title="After 100M tokens of split training: distance to joint training, and merged model vs its sub-models", y_label="CE difference", x_label="branch point (tokens of joint training before the split, log scale)",
                     xlabels=[TL(b) for b in BX], W=720, H=340)
    tab = ("<table style='border-collapse:collapse;font-size:13px'><tr>" + "".join(f"<th style='{td}'>{h}</th>" for h in ("split after", "joint at split", "joint +100M", "merged 4", "4 alone, mean", "merged 8", "8 alone, mean")) + "</tr>"
           + "".join(f"<tr><td style='{td}'>{TL(b)}</td><td style='{td}'>{f(J.get(b))}</td><td style='{td}'>{f(jat(b + 191))}</td>" + "".join(f"<td style='{td}'>{f(end[(b, K)][1]) if (b, K) in end else '&ndash;'}</td><td style='{td}'>{f(end[(b, K)][2]) if (b, K) in end else '&ndash;'}</td>" for K in (4, 8)) + "</tr>" for b in BS) + "</table>")
    note = f"<p>{len(br)} of 18 branches scored so far; the rest fill in as they finish.</p>" if len(br) < 18 else ""
    return out + card("results", "Branches", CHART_CSS + ch + legend + gap + "<p>Held-out CE at the end of each branch (100M tokens after the split); a sub-model alone keeps a quarter or an eighth of the experts.</p>" + tab + note
                      + ("<ol>" + "".join(f"<li>{t}</li>" for t in BRANCH_TAKE) + "</ol>" if BRANCH_TAKE else ""))


FIRST_STEPS_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04); continued probe 2026-11-09
    "The degradation is immediate: one training step of every square already makes the merge worse than the start model, and it worsens step by step.",
    "Eight squares pay about three times the four-square jump.",
    "Four squares: the peak comes within the first five steps; the merge turns down right after, is back at the start model's level by about fifty steps and improves smoothly from there, with no second bump.",
    "Eight squares: the jump saturates within about seven steps, but the plateau is not flat: the merge keeps drifting up slowly through at least the first three hundred steps and is only back at its ten-step level by the first regular point (15.7B), so its worst lies somewhere between a few hundred steps and that point.",
    "In both arms every square alone improves fast and monotonically from the first step, so the merge's early rise is a merge cost, not the squares getting worse.",
    "The four-square merge recovers from its jump and is ahead of joint training by 15.7B; the eight-square merge is still above the start model at 30B.",
    "The standard-routing model spikes far harder: both of its merges jump several times higher than EMO's in the first steps, four squares peaking within four steps and eight squares within nine.",
    "The standard four-square merge then recovers only slowly and is still above its start model after three hundred steps, where EMO's was back below it within fifty.",
    "The standard eight-square merge dips briefly after its peak and then climbs again through step three hundred, ending near where its control arm's merge sits at the first regular point, the same shape as EMO's eight-square plateau.",
    "Square 0 alone improves monotonically for the standard model as well, so for both routers the early rise is a merge cost, not the squares getting worse.",
    "The mixed-pool model barely spikes at all: its four-square merge rises by a couple of thousandths and is below its start model within fifteen steps, and its eight-square merge peaks at under half of EMO's jump and, unlike EMO's, comes back down steadily to its start model by step three hundred and below it at the first regular point."]


FIRST_STEPS_MODELS = [   # (model id of the explorer, label, start pass, per-model arms); std added 2026-11-11 (user request 2026-11-10: same probe at LR 4e-4)
    dict(id="emo", label="EMO 512e", start="runs_heldout300b_emo/emo_step19074/none", ref_keys=("l8", "l4"), ref_note="the control arms' merges at LR 4e-4",
         arms=[("8 squares", "runs_heldout300b_emorand8_lr4e-4_steps", 10, "runs_heldout300b_emorand8_lr4e-4_steps300", "runs_heldout300b_emorand8_lr4e-4", {30000: 1365, 38148: 2383, 57221: 4766}, "#ea580c"),
               ("4 squares", "runs_heldout300b_emorand_lr4e-4_steps", 5, "runs_heldout300b_emorand_lr4e-4_steps300", "runs_heldout300b_emorand_lr4e-4", {30000: 2731, 38148: 4768, 57221: 9536}, "#2563eb")]),
    dict(id="std", label="standard MoE 512e", start="runs_heldout300b_std/std_step19074/none", ref_keys=("m8", "m4"), ref_note="the control arms' merges, which train at the pretraining LR 8e-4 (the probe at 4e-4 has no longer run)",
         arms=[("8 squares", "runs_heldout300b_stdrand8_lr4e-4_steps300", 10, "runs_heldout300b_stdrand8_lr4e-4_steps300", "runs_heldout300b_stdrand8", {30000: 1365, 38148: 2383, 57221: 4766}, "#ea580c"),
               ("4 squares", "runs_heldout300b_stdrand_lr4e-4_steps300", 10, "runs_heldout300b_stdrand_lr4e-4_steps300", "runs_heldout300b_stdrand", {30000: 2731, 38148: 4768, 57221: 9536}, "#2563eb")]),
    dict(id="mix20", label="mixed-pool EMO 512e", start="runs_heldout300b_mix20/baseline_step19074/none", ref_keys=("l8", "l4"), ref_note="the control arms' merges at LR 4e-4",   # 2026-11-12
         arms=[("8 squares", "runs_heldout300b_mix20rand8_lr4e-4_steps300", 10, "runs_heldout300b_mix20rand8_lr4e-4_steps300", "runs_heldout300b_mix20rand8", {30000: 1365, 38148: 2383, 57221: 4766}, "#ea580c"),
               ("4 squares", "runs_heldout300b_mix20rand4_lr4e-4_steps300", 10, "runs_heldout300b_mix20rand4_lr4e-4_steps300", "runs_heldout300b_mix20rand4", {30000: 2731, 38148: 4768, 57221: 9536}, "#2563eb")])]


def first_steps_model(M):
    """The two charts + tables of box 5K for one start model (see FIRST_STEPS_MODELS): CE of the merge after each of the first steps, and the
    log-x continuation to the control arms' regular points with square 0 alone. Returns "" when the model has no probe data yet."""
    import math
    R = ROOT / "sparse_experts/olmoe3_routing"; start = _ce(R / M["start"]); d = next((x for x in control_explorer_data() if x["id"] == M["id"]), None)
    N = max(a[2] for a in M["arms"]); ser = []; rows = []
    for name, hr1, n, hr2, hrc, reg, col in M["arms"]:
        ys = [start] + [_ce(R / hr1 / f"merged_step{s}/none") for s in range(1, n + 1)]
        if not any(y is not None for y in ys[1:]): continue
        ser.append({"name": f"merged, {name} (LR 4e-4)", "y": ys + [None] * (N - n), "color": col, "gap": True}); rows.append([name] + [f"{y:.3f}" if y is not None else "&ndash;" for y in ys] + ["&ndash;"] * (N - n))
    if not ser: return ""
    ser.append({"name": "start model (10B)", "y": [start] * (N + 1), "const": True, "dashed": True, "color": "#64748b"})
    for key, lab, col in ((M["ref_keys"][0], "merged, 8 squares at 15.7B (the control arm's first point)", "#ea580c"), (M["ref_keys"][1], "merged, 4 squares at 15.7B", "#2563eb"), ("baseline", "joint training at 15.7B", "#059669")):
        if d and key in d["series"]:
            i = next((i for i, t in enumerate(d["toks"]) if abs(t - 15.729) < 0.01), None); v = d["series"][key]["h"][i] if i is not None else None
            if v is not None: ser.append({"name": lab, "y": [v] * (N + 1), "const": True, "dotted": True, "color": col})
    ch = line_chart(list(range(N + 1)), ser, title=f"{M['label']}: held-out CE of the merged model after each training step of the squares", y_label="CE", x_label="training steps of every square (0 = start model)",
                    xfmt=lambda v: f"{v:.0f}", W=720, H=320)
    tbl = table(["squares", *[f"step {s}" for s in range(N + 1)]], rows)
    E_STEPS = [15, 20, 30, 50, 70, 100, 150, 200, 300]; pts = {}
    for name, hr1, n, hr2, hrc, reg, col in M["arms"]:
        m = {s: _ce(R / hr1 / f"merged_step{s}/none") for s in range(1, n + 1)}; m.update({s: _ce(R / hr2 / f"merged_step{s}/none") for s in E_STEPS})
        m.update({st: _ce(R / hrc / f"merged_match{k}/none") for k, st in reg.items()})
        q = {s: _ce(R / hr2 / f"sub0_step{s}/none") for s in E_STEPS}; q.update({st: _ce(R / hrc / f"sub0_match{k}/none") for k, st in reg.items()})
        pts[(name, "m")] = {k: v for k, v in m.items() if v is not None}; pts[(name, "q")] = {k: v for k, v in q.items() if v is not None}
    if not any(s in pts[(name, "m")] for name, *_ in M["arms"] for s in E_STEPS): return ch + tbl
    xs2 = sorted({s for d_ in pts.values() for s in d_}); lx = [math.log10(s) for s in xs2]
    want = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]; lab_at = {min(xs2, key=lambda s: abs(math.log10(s) - math.log10(w))) for w in want}
    xl = [(f"{s/1000:g}k" if s >= 1000 else str(s)) if s in lab_at else "" for s in xs2]
    ser2 = []
    for name, hr1, n, hr2, hrc, reg, col in M["arms"]:
        if pts[(name, "m")]: ser2.append({"name": f"merged, {name}", "y": [pts[(name, "m")].get(s) for s in xs2], "color": col, "gap": True})
        if pts[(name, "q")]: ser2.append({"name": f"square 0 alone, {name}", "y": [pts[(name, "q")].get(s) for s in xs2], "color": col, "dashed": True, "gap": True})
    ser2.append({"name": "start model (10B)", "y": [start] * len(xs2), "const": True, "dashed": True, "color": "#64748b"})
    if d and "baseline" in d["series"]:
        for tk, lab in ((15.729, "15.7B"), (20.0, "20B"), (30.0, "30B")):
            i = next((i for i, t in enumerate(d["toks"]) if abs(t - tk) < 0.01), None); v = d["series"]["baseline"]["h"][i] if i is not None else None
            if v is not None: ser2.append({"name": f"joint training at {lab}", "y": [v] * len(xs2), "const": True, "dotted": True, "color": "#059669"})
    ch2 = line_chart(lx, ser2, title=f"{M['label']}: held-out CE of the merged model vs training steps of the squares (log axis), up to the control arms' regular points", y_label="CE",
                     x_label=f"training steps of every square (log scale); the last three points of each line are {M['ref_note']}", xfmt=lambda v: f"{10 ** v:.0f}", xlabels=xl, W=720, H=340)
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"; rows2 = []
    for name, hr1, n, hr2, hrc, reg, col in M["arms"]:
        regs = sorted(reg.values()); rows2.append([f"merged, {name}"] + [f3(pts[(name, "m")].get(s)) for s in E_STEPS + regs]); rows2.append([f"square 0 alone, {name}"] + [f3(pts[(name, "q")].get(s)) for s in E_STEPS + regs])
    # the linear chart of steps 0-10 is dropped when the log-axis chart exists: it shows the same points (user request 2026-11-17); the per-step table stays
    return ch2 + tbl + table(["", *[f"step {s}" for s in E_STEPS], "15.7B", "20B", "30B"], rows2)


def first_steps_section():
    """Box 5K (user requests 2026-11-07 / 2026-11-09 / 2026-11-10): the random squares trained from the 10B checkpoint at sub-model LR 4e-4 for the first
    steps, a checkpoint after every step (steps 1-10) and at 15 .. 300, the squares merged after every checkpoint (token-share weights) and each merge scored
    on the reporting held-out sample; square 0 also scored alone from step 15 on. EMO 512e (squares_firststeps.sh + squares_earlysteps.sh, 8 squares for 10
    steps / 4 squares for 5, then 15-300) and the standard-routing 512e model (squares_steps_std.sh: both K for steps 1-10 and 15-300). Step 0 = the start model."""
    parts = [(M["label"], first_steps_model(M)) for M in FIRST_STEPS_MODELS]; parts = [(lab, h) for lab, h in parts if h]
    if not parts: return card("info", "Setup", "<p>The probe is running; this box fills in when the per-step merges are evaluated.</p>")
    what = ("Each square trains from its start slice on its own documents exactly as in the control arm (same data order, constant LR 4e-4, one warm-up step) and is checkpointed after every one of the first "
            "steps and at 15, 20, 30, 50, 70, 100, 150, 200 and 300; after every checkpoint the squares are merged with the control arms' token-share weights and the merge is scored on the 300B held-out "
            "sample; from step 15 on square 0 is also scored alone (a square keeps a quarter or an eighth of the experts, so its own CE is far above the merge's). One step is one global batch of 0.5M "
            "tokens per square. The charts have a log step axis and end with the control arms' 15.7B / 20B / 30B points (15.7B is about 1,365 / 2,731 square steps for 8 / 4 squares); "
            "dotted lines: joint training at those three points. The standard-routing model's control arms train at the pretraining LR 8e-4, so its probe (LR 4e-4) is not an exact prefix "
            "of them; EMO's is.")
    body = "".join(f"<h4>{lab}</h4>{h}" for lab, h in parts)
    return card("info", "Setup", f"<p>{what}</p>") + card("results", "Results", ("<ol>" + "".join(f"<li>{t}</li>" for t in FIRST_STEPS_TAKE) + "</ol>" if FIRST_STEPS_TAKE else "") + CHART_CSS + body)

LB_WEIGHTS = ["3e-4", "1e-3", "3e-3", "1e-2", "3e-2", "1e-1"]
BIG_LB_TAKE = [   # short observations, one line each, no numbers (user rule 2026-11-04)
    "The recipe's weight is close to the optimum: a third of it is marginally better, three times it is clearly worse.",
    "Over-balancing costs more than under-balancing at this expert count; the largest weight is the worst arm by a wide margin.",
    "The gain available from retuning is within what the LR sweep treated as noise, so the 2000e baseline stands."]


def big_lb_sweep_section(tag="2000e"):
    """Load-balancing-loss-weight sweep of the EMO 2000e model (big_lb_sweep.sh, user request 2026-11-07): five arms from scratch at LR 8e-4 with
    lb_loss_weight 3e-4 .. 1e-1 to step 10,000 (5.24B tokens), the recipe's 1e-2 being the LR sweep's 8e-4 arm; the LR sweep's three metrics."""
    R = ROOT / "sparse_experts/olmoe3_routing"; HV = R / f"runs_heldout300b_emo{tag[:-1]}lb_val"; H = R / f"runs_heldout300b_emo{tag[:-1]}lb"; P = ROOT / f"sparse_experts/olmoe3_squares_emo{tag[:-1]}lb/ppl_validation"
    if not HV.exists(): return ""
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"
    def row(w):
        if w == "1e-2":   # the recipe's weight = the LR sweep's 8e-4 arm
            return dict(w=w, val=_ce(R / f"runs_heldout300b_emo{tag[:-1]}lr_val/lr8e-4_step10000/none"), ho=_ce(R / f"runs_heldout300b_emo{tag[:-1]}lr/lr8e-4_step10000/none"),
                        ppl=_ppl(ROOT / f"sparse_experts/olmoe3_squares_emo{tag[:-1]}lr/ppl_validation/olmoe3_275m_{tag}_emo_lr8e-4_5b/step10000.json"))
        return dict(w=w, val=_ce(HV / f"lb{w}_step10000/none"), ho=_ce(H / f"lb{w}_step10000/none"), ppl=_ppl(P / f"olmoe3_275m_{tag}_emo_lb{w}_5b" / "step10000.json"))
    rows = [row(w) for w in LB_WEIGHTS]
    if not any(r["val"] is not None for r in rows if r["w"] != "1e-2"): return ""
    best = min((r["val"] for r in rows if r["val"] is not None), default=None)
    tb = [[r["w"] + (" (the recipe's weight)" if r["w"] == "1e-2" else ""), f"<b>{f3(r['val'])}</b>" if r["val"] == best and best is not None else f3(r["val"]), f3(r["ho"]), f3(r["ppl"])] for r in rows]
    tbl = table(["load-balancing loss weight", "selection CE @5.24B", "held-out CE @5.24B", "ppl sets @5.24B"], tb)
    xs = list(range(len(LB_WEIGHTS)))
    ch = CHART_CSS + line_chart(xs, [{"name": "selection sample", "y": [r["val"] for r in rows], "color": "#7c3aed", "gap": True}, {"name": "held-out (reporting) sample", "y": [r["ho"] for r in rows], "color": "#2563eb", "gap": True}],
                                title=f"EMO {tag} from scratch: CE at 5.24B vs load-balancing loss weight (LR 8e-4)", y_label="CE", x_label="load-balancing loss weight", xlabels=LB_WEIGHTS)
    what = (f"The LR sweep's protocol for the EMO {tag} model with the pretraining LR fixed at its winner 8e-4 and the load-balancing loss weight varied by factors of three around the recipe's 1e-2 "
            "(five new arms from scratch to step 10,000 = 5.24B tokens, 4 nodes each; the 1e-2 row is the LR sweep's 8e-4 arm). The in-loop W&B balancing loss is weight &times; loss, so arms are not comparable on that curve.")
    pending = "" if all(r["val"] is not None for r in rows) else "<p class=\"note\">Arms still training or awaiting evaluation show a dash.</p>"
    return section(f"Load-balancing loss weight of the {tag} model", what, ch + tbl + pending, " ".join(BIG_LB_TAKE) if BIG_LB_TAKE else "pending until every arm is evaluated.")


PRETRAIN_LR_SIMPLE_TAKE = ["The recipe's 8e-4 wins at every scale, from 128 to 2000 experts, so no start model was retrained.",
                           "The optimum is flat: the neighbouring learning rates are within noise of it, and only the extremes lose clearly."]


def pretraining_lr_simple():
    """Pretraining-LR sweeps as one simple chart per scale (held-out CE at 5.24B vs peak LR, from scratch): standard 128e, EMO 1000e, EMO 2000e."""
    R = ROOT / "sparse_experts/olmoe3_routing"; charts = []
    for lab, H in (("standard 128e", R / "runs_heldout300b_s128lr"), ("EMO 1000e", R / "runs_heldout300b_emo1000lr"), ("EMO 2000e", R / "runs_heldout300b_emo2000lr")):
        if not H.exists(): continue
        ho = [_ce(H / f"lr{lr}_step10000/none") for lr in S128_LRS]
        if not any(v is not None for v in ho): continue
        charts.append(line_chart(list(range(len(S128_LRS))), [{"name": f"{lab}, held-out CE at 5.24B", "y": ho, "color": "#2563eb", "gap": True}], title=f"{lab} from scratch: CE at 5.24B vs pretraining LR",
                                 y_label="CE", x_label="peak pretraining LR (the recipe uses 8e-4)", xlabels=S128_LRS, W=460, H=270))
    if not charts: return ""
    what = ("Every start model's recipe uses a peak LR of 8e-4. Each scale was swept from scratch over six peak LRs to 5.24B tokens (the 128e sweep's protocol; "
            "the LR was chosen on a separate selection sample, the charts show the reporting held-out sample).")
    return card("info", "Pretraining learning rate", f"<p>{what}</p>") + card("results", "Results", "<ol>" + "".join(f"<li>{t}</li>" for t in PRETRAIN_LR_SIMPLE_TAKE) + "</ol>"
                                                                           + CHART_CSS + '<div style="display:flex;flex-wrap:wrap;gap:12px">' + "".join(f"<div>{c}</div>" for c in charts) + "</div>")


LR_SWEEP_SIMPLE_TAKE = [   # short observations, no numbers (user rule 2026-11-04)
    "The sub-models want a lower learning rate than the pretraining one: 4e-4 wins for both four and eight sub-models, with the next lower LR close behind.",
    "At the pretraining LR the four-sub-model merge trails joint training; at 4e-4 it is level with it at the end of the first window.",
    "The optimum is the same for four and eight sub-models, so 4e-4 is the sub-model LR of every later experiment."]


def lr_sweep_simple():
    """Box 5B as one chart: merged held-out CE at 20B vs sub-model LR for the 4- and 8-square EMO 512e controls, baseline dashed (the full
    tables live in lr_sweep_section, no longer shown)."""
    R = ROOT / "sparse_experts/olmoe3_routing"; base = _ce(R / "runs_heldout300b_emo/baseline_step38148/none")
    ys = {}
    for k, parent in ((4, "emorand"), (8, "emorand8")):
        ys[k] = [_ce(R / (f"runs_heldout300b_{parent}" if lr == "8e-4" else f"runs_heldout300b_{parent}_lr{lr}") / "merged_match38148/none") for lr in LR_SWEEP_LRS]
    if not any(v is not None for k in ys for v in ys[k]): return ""
    xs = list(range(len(LR_SWEEP_LRS)))
    ch = CHART_CSS + line_chart(xs, [{"name": "merged, 4 sub-models", "y": ys[4], "color": "#2563eb", "gap": True}, {"name": "merged, 8 sub-models", "y": ys[8], "color": "#ea580c", "gap": True},
                                    {"name": "joint training", "y": [base] * len(xs), "const": True, "dashed": True, "color": "#059669"}],
                               title="EMO 512e: held-out CE of the merged model at 20B vs the sub-models' learning rate", y_label="CE", x_label="sub-model LR (shared by all sub-models; 8e-4 is the pretraining LR)", xlabels=LR_SWEEP_LRS, W=720, H=320)
    what = ("Every sub-model of an arm trains with the same constant LR from the 10B start model on its random documents (the same groups, packs and sliced start checkpoints as the main runs), "
            "and the sub-models are merged at the end of the first 10B window (20B). The LR was chosen on a separate selection sample; the chart shows the reporting held-out sample.")
    btn = explorer_button("Compare EMO 512e at the pretraining LR and at 4e-4 in the explorer", ["emo"], ["baseline", "m4", "m8", "l4", "l8", "start"],
                          note="Opens the explorer above with the EMO 512e start model: joint baseline, merged 4 and 8 sub-models at the pretraining LR (8e-4) and at the new sub-model LR (4e-4), and the start model.")
    return card("info", "Sub-model learning rate", f"<p>{what}</p>") + card("results", "Results", btn + "<ol>" + "".join(f"<li>{t}</li>" for t in LR_SWEEP_SIMPLE_TAKE) + "</ol>" + ch)


LB_SIMPLE_TAKE = ["The recipe's weight is close to the optimum; a smaller weight is marginally better, a much larger one clearly worse.",
                  "Over-balancing costs more than under-balancing, so the 2000e baseline stands as trained."]


def lb_sweep_simple(tag="2000e"):
    """The load-balancing-loss-weight ablation of the 2000e model as one simple chart inside box 5C (from-scratch arms to 5.24B at LR 8e-4)."""
    R = ROOT / "sparse_experts/olmoe3_routing"; H = R / f"runs_heldout300b_emo{tag[:-1]}lb"
    if not H.exists(): return ""
    ho = [_ce(R / f"runs_heldout300b_emo{tag[:-1]}lr/lr8e-4_step10000/none") if w == "1e-2" else _ce(H / f"lb{w}_step10000/none") for w in LB_WEIGHTS]
    if not any(v is not None for v in ho): return ""
    xs = list(range(len(LB_WEIGHTS)))
    ch = CHART_CSS + line_chart(xs, [{"name": f"EMO {tag}, held-out CE at 5.24B", "y": ho, "color": "#2563eb", "gap": True}], title=f"EMO {tag} from scratch: held-out CE at 5.24B vs load-balancing loss weight (the recipe uses 1e-2)",
                               y_label="CE", x_label="load-balancing loss weight", xlabels=LB_WEIGHTS, W=720, H=300)
    what = (f"The EMO {tag} model from scratch to 5.24B tokens at the pretraining LR (the LR sweep's protocol), the load-balancing loss weight varied by factors of three around the recipe's 1e-2; "
            "the chart shows the reporting held-out sample.")
    return card("info", "Load-balancing loss weight", f"<p>{what}</p>") + card("results", "Results", "<ol>" + "".join(f"<li>{t}</li>" for t in LB_SIMPLE_TAKE) + "</ol>" + ch)


def build_q5_controls():
    """Q5: the random-partition controls, one box per start model (moved out of Q3 on 2026-09-24)."""
    body = question_card("q5")
    body += card("info", "Method",
        "<ol><li><b>Split at random.</b> In every layer 2&ndash;9 the experts are shuffled into K equal groups (layer 1 is kept whole in every "
        "sub-model), and every document of the training window goes to a uniformly random group, so each of the K sub-models owns 1/K of the "
        "experts and a random 1/K of the tokens. No routing information is used anywhere.</li>"
        "<li><b>Train.</b> Each sub-model trains on its own documents (windows 1 and 2: document-level random packs of 10B each; window 3: a "
        "contiguous 1/K slice of the next 100B, a random share of documents since the stream is a global shuffle).</li>"
        "<li><b>Merge.</b> Experts side by side, shared parameters averaged with equal weights; the untrained slices merge back to exactly the "
        "start model (the 10B point on every chart).</li>"
        "<li><b>Compare.</b> Against the same start model continued jointly on all documents, at matched checkpoints, on the 300B-token held-out "
        "sample and the v3-small ppl sets. The squares are also scored alone, each on all held-out documents (a random split gives a held-out document no "
        "'own' square), as the mean of the K and the best one. The 10B point of every chart is the start model (untrained slices merge back to it exactly).</li></ol>"
        "<p>The same random expert groups and document packs are used for every 512-expert start model, so the boxes differ only in the start model; "
        "the 1000- and 2000-expert and half-size-expert models (box 5C) use the same document packs with their own random groups.</p>")
    body += CX_CSS + control_explorer() + CX_PRESET_JS
    has = lambda d: (ROOT / "sparse_experts" / d / "groups.json").exists()
    SM_COLS = ["start model (10B tokens)", "routed experts", "top-k", "total / active", "joint baseline continued to", "sub-models: K &times; experts per group", "sub-model LR", "merge points"]
    def start_models(rows, note, cols=SM_COLS):
        return card("info", "Start models", table(cols, rows) + f"<p>{note}</p>")
    boxes = {}
    # 5A: the four 512-expert start models under the same random split
    rows = [["EMO 512e (the main model)", "2.61B / 276.7M", "130B", "8e-4 (4e-4 arms: boxes 5B, 5E, 5F)"],
            ["standard MoE 512e", "2.61B / 276.7M", "130B", "8e-4"]]
    if has("olmoe3_squares_randsel4"):
        rows += [["random-pool EMO 512e, pools [16, 512] (each document's pool is a <i>random</i> set of experts of the EMO pool size; in-loop CE 3.036 vs 3.000 at 10B)", "2.61B / 276.7M", "130B (random-pool recipe)", "8e-4"],
                 ["random-pool EMO 512e, pools [64, 512] (no pool smaller than an eighth of the experts; 3.019 at 10B)", "2.61B / 276.7M", "130B (random-pool recipe)", "8e-4"]]
    models_5a = ["emo", "std"] + (["randsel", "randsel64"] if has("olmoe3_squares_randsel4") else [])
    takes_5a = ["Four sub-models work for every start model.",
                "Eight sub-models do not work for standard 512e or EMO 512e.",
                "The standard model spikes right after the split.",
                "Random pools remove the spike, but the model is worse overall."]
    boxes["5A"] = (start_models(rows, "All four are 512 experts of hidden size 544, top-16, split into 4 groups of 128 or 8 groups of 64 with the same random expert groups and random document packs, "
                                      "merged and evaluated at every matched checkpoint from 10B to 130B; the random-pool models' squares and baselines train with their own random-pool recipe.",
                                cols=["start model (10B tokens)", "total / active", "joint baseline continued to", "sub-model LR"])
                   + card("results", "Results", explorer_button("Show these models in the explorer", models_5a, ["baseline", "m4", "m8", "start"],
                                                                note="Opens the explorer above with the four start models, one panel each: joint baseline, merged 4 and merged 8 sub-models, and the start model.")
                          + "<ol>" + "".join(f"<li>{t}</li>" for t in takes_5a) + "</ol>"))
    # 5B: the sub-model LR sweep (moved before the expert-count box, user 2026-11-09): one chart, one-line observations
    boxes["5B"] = pretraining_lr_simple() + lb_sweep_simple("2000e") + lr_sweep_simple()
    # 5C: expert count (512e / 1000e / 2000e) and expert width (half-size 1024e) at sub-model LR 4e-4 -- like 5A: start-model table + one explorer
    # button + one-line observations (user 2026-11-09), plus the load-balancing-weight ablation of the 2000e model as one simple chart
    rows = [["EMO 512e (the main model)", "2.61B / 276.7M", "130B", "4e-4"]]; models_5c = ["emo"]
    if has("olmoe3_squares_emo1000rand8"):
        rows.append(["EMO 1000e (ladder: the 512e recipe with 1000 experts, pools uniform in [16, 1000])", "4.90B / 279.5M", "61B", "4e-4"]); models_5c.append("emo1000")
    if has("olmoe3_squares_emo2000rand8"):
        rows.append(["EMO 2000e (ladder: 2000 experts, pools uniform in [16, 2000], expert parallelism 2)", "9.61B / 285.2M", "130B (4 sub-models; 8 sub-models to 30B)", "4e-4"]); models_5c.append("emo2000")
    if half_size_experts_card():
        rows += [["EMO 1024e half-size experts, top-32 (routed parameters = 512e; the 512e model's active FFN width)", "2.61B / 279.6M", "30B", "4e-4"],
                 ["EMO 1024e half-size experts, top-16 (half the active FFN width)", "2.61B / 242.0M", "30B", "4e-4"]]; models_5c += ["emo1024h272k32", "emo1024h272k16"]
    takes_5c = ["More full-width experts make the split cheaper: from 512 to 1000 to 2000 experts the four-sub-model merge goes from slightly behind joint training to level to ahead, and the eight-sub-model gap shrinks.",
                "Halving the expert width at fixed total size makes the split costlier at either K, and those eight-sub-model merges never regain their start model.",
                "Every merge stays ahead of its sub-models alone; four sub-models work for all of these models, eight cost a lot for all of them."]
    boxes["5C"] = (start_models(rows, "Same random document packs as the 512e controls; each model's expert groups are a fresh random shuffle of its own experts into 4 or 8 equal groups. "
                                      "All sub-models train at LR 4e-4, the winner of the sub-model LR sweep (box 5B), and are merged at 15.7B / 20B / 30B "
                                      "(the 512e and 2000e four-sub-model arms continued to 61B and 130B, the 1000e one to 61B).",
                                cols=["start model (10B tokens)", "total / active", "joint baseline continued to", "sub-model LR"])
                   + card("results", "Results", explorer_button("Show these models in the explorer", models_5c, ["baseline", "l4", "l8", "start"],
                                                                note="Opens the explorer above with these start models, one panel each: joint baseline, merged 4 and merged 8 sub-models (LR 4e-4), and the start model.")
                          + "<ol>" + "".join(f"<li>{t}</li>" for t in takes_5c) + "</ol>"))
    boxes["5E"] = repartition_section() + std_remerge_section()
    boxes["5F"] = freeze_section() + router_norm_section()
    boxes["5G"] = std_routing_section()
    boxes["5H"] = load_balance_section()
    boxes["5I"] = sparse_squares_section()
    boxes["5J"] = router_logits_section()
    boxes["5K"] = first_steps_section()
    boxes["5L"] = overlap_section()
    boxes["5M"] = scratch_section()
    if boxes["5M"]: boxes["5M"] += branch_section()
    boxes["5N"] = kmeans_section()
    boxes["5O"] = repartition_often_section()
    boxes["5P"] = shared4_section()
    boxes["5Q"] = sync12_section()
    boxes["5R"] = whole4_section()
    boxes = {L: inner for L, inner in boxes.items() if inner}
    body += VARIANT_CSS + card("info", "Experiments",
        '<ul class="q3index">' + "".join(f'<li><a href="#q5-{L}"><b>{L}</b> &middot; {t}</a> &mdash; {bl}</li>' for L, t, _, bl in VARIANTS if L in boxes) + "</ul>")
    for L, inner in boxes.items(): body += variant(L, inner, tab="q5")
    return body


def load_balance_section():
    """Box 5H (user request 2026-10-30: plots only, no text or tables). (1) Held-out expert-load CV of the joint baselines and of their merged four-square
    LR-4e-4 models (load_balance.py). (2) Per model, the in-loop load-balancing loss of joint training against the COMBINED loss of the four- and
    eight-square sub-model trainings at LR 4e-4 (load_balance_wandb.py / load_balance_squares_wandb.py: the merged model's loss is the mean of the
    squares' losses, see the latter's docstring); 1 = perfect balance, W&B values divided by the 0.01 loss weight, mean over the nine MoE blocks."""
    J = _jload(OUT / "load_balance.json"); W = _jload(OUT / "load_balance_wandb.json") or {}; Q = _jload(OUT / "load_balance_squares_wandb.json") or {}
    if not J: return ""
    pts = [(19074, "10B"), (30000, "15.7B"), (38148, "20B"), (57221, "30B"), (116479, "61B")]; models = list(J.keys()); COL = {"EMO 512e": "#2563eb", "EMO 1000e": "#b45309", "EMO 2000e": "#9333ea"}
    xs = [st * 524288 / 1e9 for st, _ in pts]; labels = [tl for _, tl in pts]
    def ser(kind, dashed):
        return [{"name": f"{m}, {'joint baseline' if kind == 'baseline' else 'merged 4 squares (LR 4e-4)'}", "y": [J[m].get(kind, {}).get(str(st), {}).get("mean", {}).get("cv") for st, _ in pts],
                 "color": COL.get(m, "#64748b"), "dashed": dashed, "gap": True} for m in models]
    c1 = line_chart(xs, ser("baseline", False) + ser("merged4", True), title="Held-out expert loads: CV = std / mean of the per-expert token counts (0 = uniform), mean over layers 1-9",
                    y_label="CV", xlabels=labels, x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B", W=720, H=300)
    html = CHART_CSS + c1
    if W:
        bins = list(range(19000, 118000, 1000)); bx = [b * 524288 / 1e9 for b in bins]   # from the 10B start model (the warm-up transient of the first steps is not the point)
        def joint(m):
            pts_ = W.get(m, {}).get("series", {}).get("lb_loss", []); out = []
            for b in bins:
                v = [y / 0.01 for s_, y in pts_ if b <= s_ < b + 1000]; out.append(sum(v) / len(v) if v else None)
            return out
        def squares(m, K):
            d = {b: v for b, v, _ in Q.get(m, {}).get(str(K), {}).get("series", [])}; return [d.get(b) for b in bins]
        # one colour per training mode (the same in every panel; the panel title names the model): joint black, 4 squares orange, 8 squares teal
        per = {m: [{"name": "joint training", "y": joint(m), "color": "#111827", "gap": True},
                   {"name": "4 squares, combined (LR 4e-4)", "y": squares(m, 4), "color": "#ea580c", "dashed": True, "gap": True},
                   {"name": "8 squares, combined (LR 4e-4)", "y": squares(m, 8), "color": "#0d9488", "dotted": True, "gap": True}] for m in models}
        ys = [v for S in per.values() for s_ in S for v in s_["y"] if v is not None]
        if ys:
            lo, hi = min(ys), max(ys); pad = max(0.005, 0.08 * (hi - lo)); yr = (lo - pad, hi + pad)
            # the 512e joint run's 10B -> 30B continuations ran on ONE node (8 ranks) instead of four (32): with DP-global balancing at local-batch granularity the loss
            # is evaluated over 8 x 16k instead of 32 x 16k tokens there, so its finite-sample level is higher; the global imbalance (max / mean) is unchanged (2.0)
            band = {"EMO 512e": [(19074 * 524288 / 1e9, 57221 * 524288 / 1e9, "joint run on 1 node (loss over 8 ranks, not 32)")]}
            panels = "".join(line_chart(bx, per[m], title=f"{m}: load-balancing loss (1 = balanced), 1,000-step bins", y_label="LB loss", x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B", W=400, H=300, yrange=yr, shade=band.get(m)) for m in models)
            html += '<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">' + panels + "</div>"
    # (3) the same loss recomputed OFFLINE on the held-out sample in fixed 524k-token blocks (lb_loss_passes.py -> extract_routing.py --lb-only): every model is
    # scored on the same tokens with the same block size, so the GPU-count effect of the in-loop numbers is gone and differences are real balance differences
    LB = ROOT / "sparse_experts/olmoe3_routing/runs_lbloss"; TAG = {"EMO 512e": "emo512", "EMO 1000e": "emo1000", "EMO 2000e": "emo2000"}
    BLOCKS = [("16384", "16k tokens (one rank's micro-batch)"), ("131072", "131k tokens (8 ranks = 1 node)"), ("524288", "524k tokens (32 ranks = 4 nodes, the global batch)"), ("all", "whole sample (65.5M tokens)")]
    def off(m, kind, st, block):
        f = LB / TAG[m] / f"{kind}_step{st}" / "lb_loss.json"
        if kind != "joint" and st == 19074: f = LB / TAG[m] / f"joint_step{st}" / "lb_loss.json"   # a merged model at 10B is the start model
        if not f.exists(): return None
        b = _jload(f).get("blocks", {}).get(block); return None if not b else b["mean"]
    rows3 = []
    for block, blabel in BLOCKS:
        per3 = {m: [{"name": "joint training", "y": [off(m, "joint", st, block) for st, _ in pts], "color": "#111827", "gap": True},
                    {"name": "merged 4 squares (LR 4e-4)", "y": [off(m, "merged4", st, block) for st, _ in pts], "color": "#ea580c", "dashed": True, "gap": True},
                    {"name": "merged 8 squares (LR 4e-4)", "y": [off(m, "merged8", st, block) for st, _ in pts], "color": "#0d9488", "dotted": True, "gap": True}] for m in models if m in TAG}
        ys3 = [v for S_ in per3.values() for s_ in S_ for v in s_["y"] if v is not None]
        if not ys3: continue
        lo, hi = min(ys3), max(ys3); pad = max(0.005, 0.08 * (hi - lo)); yr3 = (lo - pad, hi + pad)
        panels3 = "".join(line_chart(xs, per3[m], title=f"{m}: held-out load-balancing loss in blocks of {blabel.split(' (')[0]} (same tokens for every model)", y_label="LB loss", xlabels=labels,
                                     x_label="tokens trained", xfmt=lambda v: f"{v:.0f}B", W=400, H=300, yrange=yr3) for m in per3)
        rows3.append((block, blabel, panels3))
    if rows3:
        default = "524288" if any(b == "524288" for b, _, _ in rows3) else rows3[0][0]
        html += ('<style>.lbb .lbrow{display:none}.lbb .lbrow.on{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.lbb .ctl{margin:10px 0 4px;font-size:0.95em}</style>'
                 '<div class="lbb"><div class="ctl"><b>Held-out load-balancing loss, block size:</b> ' + " ".join(f'<label><input type="radio" name="lbblock" value="{b}"{" checked" if b == default else ""}> {bl}</label>' for b, bl, _ in rows3) + "</div>"
                 + "".join(f'<div class="lbrow{" on" if b == default else ""}" data-b="{b}">{pn}</div>' for b, _, pn in rows3)
                 + "</div><script>document.querySelectorAll('.lbb input[name=lbblock]').forEach(r=>r.addEventListener('change',e=>{document.querySelectorAll('.lbb .lbrow').forEach(d=>d.classList.toggle('on',d.dataset.b===e.target.value));}));</script>")
    return card("results", "Load balancing", html)


def emo1000_table(which="emo1000"):
    """The three points of an eight-square control with mid/final checkpoints (box 5B) as numbers: merged model, squares alone (mean / best of 8), joint baseline,
    start model; held-out CE and ppl-set CE."""
    return "".join(_points_table(which, a) for a in RANDOM_CONTROL[which]["arms"])


def _points_table(which, arm):
    C = RANDOM_CONTROL[which]; R = ROOT / "sparse_experts/olmoe3_routing"; HR = R / arm["hr"]; HRB = R / C["hrb"]; SQ = ROOT / "sparse_experts" / arm["sqn"]; K = arm["k"]
    st_pack = _jload(SQ / "pack/stats.json"); st_pack2 = _jload(SQ / "pack2/stats.json")
    if not st_pack: return ""
    f3 = lambda v: "&ndash;" if v is None else f"{v:.3f}"; rp = arm["sqn"].replace("olmoe3_squares_", "olmoe3_275m_") + "_square"
    def sq_step(g, st):  # the square checkpoint at a matched point: window-1 mid / final, window-2 final
        fin = st_pack["tokens_per_group"][g] // 524288
        if st == 30000: return f"{rp}{g}/step{max(1, round(fin * 10926 / 19074))}"
        if st == 38148: return f"{rp}{g}/step{fin}"
        W3_OFF = {116479: 14815, 166478: 27315, 216477: 39815, 247956: 47684}   # window-3 square steps at the 61B / 87B / 113B / 130B points (squares_big_w3.sh, squares_big_w3_130b.sh)
        if st in W3_OFF: return f"{rp}{g}_w3/step{57221 + g * 47684 + W3_OFF[st]}"
        return f"{rp}{g}_w2/step{st_pack2['tokens_per_group'][g] // 524288}" if st_pack2 else None
    rows = []
    pts = [(19074, "10B (start)"), (30000, "15.7B"), (38148, "20B"), (57221, "30B")] + ([(st, f"{st * 524288 / 1e9:.3g}B") for st in W3_STEPS if st > 57221 and _ce(HR / f"merged_match{st}/none") is not None] if K == 4 else [])   # window-3 points (61B, 87B, 113B, 130B) as their results land
    for st, lab in pts:
        if st == 19074:   # the untrained slices scored alone (init_point_evals.sh: sub<g>_match19074, ppl of init_ckpt/group<g>); the merged slices reproduce the start model
            sh = [_ce(HR / f"sub{g}_match19074/none") for g in range(K)]; sp = [_ppl(SQ / "ppl_validation/init_ckpt" / f"group{g}.json") for g in range(K)]
            mean = lambda v: sum(v) / len(v) if v and all(x is not None for x in v) else None
            best = lambda v: min(x for x in v if x is not None) if any(x is not None for x in v) else None
            rows.append([lab + " (untrained slices)", f3(_ce(HR / "merged_match19074/none") or _ce(HRB / f"{C['start']}/none")), f3(mean(sh)), f3(best(sh)), f3(_ce(HRB / f"{C['start']}/none")),
                         f3(_ppl(ROOT / f"claude_outputs/debug_validation/ppl_validation/{C['start_ppl']}/step19074.json")), f3(mean(sp)), "&ndash;"]); continue
        sh = [_ce(HR / f"sub{g}_match{st}/none") for g in range(K)]; sp = [_ppl(SQ / "ppl_validation" / f"{sq_step(g, st)}.json") if sq_step(g, st) else None for g in range(K)]
        mean = lambda v: sum(v) / len(v) if v and all(x is not None for x in v) else None
        best = lambda v: min(x for x in v if x is not None) if any(x is not None for x in v) else None
        rows.append([lab, f3(_ce(HR / f"merged_match{st}/none")), f3(mean(sh)), f3(best(sh)), f3(_ce(HRB / f"baseline_step{st}/none")),
                     f3(_ppl(SQ / "ppl_validation/merged" / f"match{st}.json")), f3(mean(sp)),
                     f3(next((_ppl(ROOT / "sparse_experts" / d / run / f"step{st}.json") for d in C["ppl_dirs"] for run in C["base_runs"] if (ROOT / "sparse_experts" / d / run / f"step{st}.json").exists()), None))])   # the baseline ppl may live in a sibling arm's dir
    return card("results", f"Numbers &mdash; {C['model']}, {K} squares" + (", sub-model LR 4e-4" if arm.get("lr") == "4e-4" else ""), table(["tokens", "merged, held-out CE", f"squares alone, mean of {K}", "best square", "baseline (joint)", "merged, ppl sets", "squares alone, ppl sets", "baseline, ppl sets"], rows))


def build_q4():
    body = question_card("q4")
    body += card("info", "Setup shared by everything below",
        "<ul>"
        "<li><b>Predict d.</b> In each MoE layer a small linear head reads the document's mean hidden state and outputs its pool size d, "
        "between 16 (the top-k) and 512 (all experts). Routing then works exactly as in EMO with that pool size: the document's d "
        "highest-scoring experts are the pool, tokens pick their top-16 inside it.</li>"
        "<li><b>Size penalty.</b> The loss gets an extra term &lambda;<sub>d</sub> &middot; (d &minus; 16)/496, averaged over documents, so "
        "every pool is pushed to shrink. Something must push back, otherwise every pool ends at 16; the two sections below are two ways to do that.</li>"
        "<li><b>Warm-up.</b> Training starts with all 512 experts and no penalty; over the first W steps the allowed pool shrinks to 16 and the "
        "penalty ramps up to &lambda;<sub>d</sub>.</li>"
        "<li><b>Head LR.</b> The head trains with a learning-rate multiplier, because at the base rate d barely moves (Adam steps a scalar by "
        "about one learning rate per step).</li>"
        "<li><b>Eval.</b> Route each document with its predicted d.</li>"
        "</ul>")
    tab = LD / "sweep_table.json"
    T = {r["run"].split("sweep_", 1)[1]: r for r in json.load(open(tab))} if tab.exists() else {}
    import re as _re
    def parse(key):
        if key == "control_uniform": return None
        m = _re.match(r"T([\d.]+)_l([\d.]+)_w(\d+)_m([\d.]+)(?:_coveragec([\d.]+))?", key)
        T_, l, w, mult, cov = m.groups()
        return {"T": float(T_), "lambda": float(l), "W": int(w), "mult": float(mult), "cov": float(cov) if cov else None}
    sweep_what = ("One run per row, all from scratch on the same 2000 steps (1.05B tokens) as the first 2000 steps of the 10B arms. "
                  "d = mean predicted pool at step 2000 over layers 2&ndash;9 (layer 1 in brackets); docs &le; 64 = share of documents whose layer-5 "
                  "pool is at most 64 experts; eval CE = mean over the 11 v3-small validation sets at step 2000, routing with the predicted d.")
    # ---- STE ----
    ste_text = (
        "<p><b>Idea.</b> Let the language-model loss itself decide the pool size: if the model predicts better with a few more experts, grow "
        "the pool; if the last experts admitted do nothing, let the penalty shrink it.</p>"
        "<p><b>The obstacle.</b> Membership in the pool is a hard yes/no (rank &le; d or not), and round(d) has no gradient, so the loss cannot "
        "tell d anything directly.</p>"
        "<p><b>The trick (straight-through estimator).</b> Give each expert a soft membership m<sub>e</sub> = sigmoid((d &minus; rank<sub>e</sub> + "
        "0.5) / T): about 1 deep inside the pool, about 0 far outside, sliding between the two over roughly T ranks around d. Multiply each "
        "selected expert's routing weight by m<sub>e</sub> + (hard<sub>e</sub> &minus; m<sub>e</sub>).detach(). In the forward pass this is the hard "
        "membership, always 1 for a selected expert, so predictions are exactly those of the hard pool. In the backward pass its derivative is "
        "that of m<sub>e</sub>, so the loss gradient flows into d through the 16 selected experts' weights, mostly through the ones ranked "
        "closest to d. That gradient is the only thing pushing against the size penalty.</p>"
        "<p><b>Loss</b>: L = L<sub>LM</sub> + EMO's usual auxiliary losses + &lambda;<sub>d</sub> &middot; size, with size = mean over documents of "
        "(d &minus; 16)/496. Knobs: &lambda;<sub>d</sub>, T, warm-up W, head LR. Default T = 2, W = 500, head LR &times;10.</p>")
    body += card("info", "Method 1: STE, let the language-model loss set d", ste_text)
    if T:
        keys = sorted([k for k in T if "coverage" not in k], key=lambda k: (0 if k == "control_uniform" else 1, (parse(k) or {}).get("lambda", 0), (parse(k) or {}).get("T", 0), (parse(k) or {}).get("W", 0), (parse(k) or {}).get("mult", 0)))
        body += section("STE sweep (2000 steps)", sweep_what,
            table(["&lambda;<sub>d</sub>", "T", "warm-up", "head LR", "d at step 2000", "docs &le; 64", "train CE", "eval CE", "skipped steps"], _q4_sweep_rows(T, keys, parse, False)),
            "Every arm collapses to d = 16 in every layer within a few hundred steps, whatever the penalty (even &lambda;<sub>d</sub> = 0), the "
            "temperature, the warm-up or the head LR, at a cost of +0.05 eval CE against the uniform-pool control. The gradient is the problem, not "
            "the tuning: raising d raises the soft membership of all 16 selected experts, the low-ranked ones most, and after the weights are "
            "re-normalised that shifts weight from the document's best experts to its marginal ones. The LM loss almost always prefers the "
            "opposite, so it asks for a smaller d no matter what. The excluded experts, the ones a larger pool would actually add, never enter the "
            "gradient at all.")
    # ---- coverage ----
    cov_text = (
        "<p><b>Why a second signal.</b> The STE gradient only ever sees the experts already in the pool, so it cannot know whether the experts "
        "just outside would help; it can only reshuffle weight among the selected ones, and that reshuffle happens to favour smaller pools. "
        "The counter-force therefore has to come from something that does see the excluded experts.</p>"
        "<p><b>Idea.</b> Use the router's own opinion. Averaging the router's softmax over a document's tokens gives each expert's share of that "
        "document's routing (3% for one expert, 0.5% for another; shares sum to 100%). A pool is too small if it leaves out experts that still "
        "carry a real share, so the loss charges the share left outside the pool: coverage = mean over documents of "
        "&Sigma;<sub>e</sub> share<sub>e</sub> &middot; (1 &minus; m<sub>e</sub>), with the same soft membership m<sub>e</sub> as before (this makes "
        "it differentiable in d; the shares are treated as constants). The language-model loss is left untouched: the hard pool is used with "
        "no straight-through term.</p>"
        "<p><b>Loss</b>: L = L<sub>LM</sub> + EMO's usual auxiliary losses + &lambda;<sub>d</sub> &middot; size + &lambda;<sub>cov</sub> &middot; "
        "coverage. Growing a pool by one expert lowers coverage by that expert's share and raises size by 1/496, so the loss is lowest when the "
        "pool holds exactly the experts whose share exceeds &lambda;<sub>d</sub> / (&lambda;<sub>cov</sub> &middot; 496): a per-document rule "
        "\"keep every expert with at least this much of my routing\". Focused documents get small pools, diffuse ones large pools. The sweep varies "
        "that threshold with &lambda;<sub>cov</sub> = 1 and the other knobs at their defaults.</p>")
    body += card("info", "Method 2: coverage, let the router set d", cov_text)
    if T:
        keys = sorted([k for k in T if "coverage" in k or k == "control_uniform"], key=lambda k: (0 if k == "control_uniform" else 1, (parse(k) or {}).get("lambda", 0)))
        body += section("Coverage sweep (2000 steps)", sweep_what,
            table(["&lambda;<sub>d</sub>", "&lambda;<sub>cov</sub>", "threshold", "warm-up", "head LR", "T", "d at step 2000", "docs &le; 64", "train CE", "eval CE", "skipped steps"], _q4_sweep_rows(T, keys, parse, True)),
            "The threshold sets the pool size as intended: 0.001 gives pools of 215&ndash;256 experts, 0.002 gives 110&ndash;130 with two thirds of "
            "the documents at 64 or fewer, 0.005 gives 23&ndash;50. At 0.002 the eval CE matches the uniform-pool control (3.710 vs 3.705) with "
            "pools a quarter of the size, so that setting is used for the 10B run below.")
    body += learnedd_10b()
    if (ROOT / "sparse_experts/olmoe3_squares_learnedd/groups.json").exists():
        body += VARIANT_CSS + '<div class="variant" id="q4-squares" style="--vc:#0891b2"><h2><span class="vb">S</span>Squares on the learned-pool model</h2>' \
            '<p class="lead">the Q3 pipeline (k = 4 block-groups, documents assigned by routing, four sub-models trained on their own documents of the next 10B, merged, ' \
            'compared with the full model continued; then 0.5B and 1B of post-merge finetuning) applied to the 10B learned-pool checkpoint. The sub-models keep the ' \
            'learned-d head and the coverage signal.</p>' \
            + squares_block("learnedd", "olmoe3_275m_emo_learnedd_10b", "olmoe3_275m_emo_learnedd_10b", "olmoe3_275m_learnedd_20b_1node",
                take_main="Same shape as the uniform-pool model in Q3 A: the merged model beats the baseline only at 5% (2.417 vs 2.453) and then "
                          "drifts up while the baseline keeps improving, ending 0.16 above it (2.549 vs 2.389); 0.5B of finetuning brings it to 2.424.",
                take_pw="The squares on their own track and then beat the baseline (2.365 vs 2.389 at 100%; every group's own square keeps improving), "
                        "so learned pools change nothing about the diagnosis: averaging the diverged shared parameters is what loses.",
                stage1_take="49% of the selections a sub-model's documents make fall inside its own group (52% for the uniform-pool model); the "
                            "learned pools give a partition of the same quality.") + "</div>"
    return body


def learnedd_10b():
    intro = ("<p>EMO 512e trained from scratch for 10B tokens with the coverage signal at threshold 0.002 (T = 2, warm-up 500 steps, head LR &times;10), "
             "otherwise the recipe of the other 10B arms (run olmoe3_275m_emo_learnedd_10b).</p>")
    wb = LD / "learnedd_10b_wandb.json"
    if not wb.exists():
        return card("info", "10B run", intro + "<p>Running.</p>")
    J = json.load(open(wb))
    out = card("info", "10B run", intro)
    rows = []
    for e in J["d_traj"]:
        if e["step"] in (1000, 5000, 10000, 15000, 19074):
            d = e["d"]; fr = e["frac_le64"]
            rows.append([f"{e['step']:,}", *[f"{v:.0f}" for v in d], f"{100*sum(fr[1:])/len(fr[1:]):.0f}%"])
    out += section("Learned pool size during training",
        "Mean predicted d per layer at the logged step (the training batch's documents), and the share of documents whose pool is at most 64 experts, "
        "averaged over layers 2&ndash;9.",
        table(["step", *[f"L{l}" for l in range(1, 10)], "docs &le; 64"], rows),
        "The pools settle within the first 1000 steps and stay at roughly 110&ndash;190 experts for the rest of training, with about 60% of the "
        "documents at 64 or fewer; they do not keep shrinking as the router sharpens. Layer 1 keeps the largest pools.")
    ev = J.get("eval", {}); ref = J.get("ref_eval", {})
    steps = ["5000", "10000", "15000", "19074"]
    def m(d, st):
        v = d.get(st) if d.get(st) is not None else d.get(int(st))
        return sum(v.values()) / len(v) if isinstance(v, dict) else v
    rows = [["EMO, learned pools (routing with the predicted d)", *[f(m(ev, st), 3) for st in steps]],
            ["EMO, uniform pools [16, 512] (routing with all 512)", *[f(m(ref.get("olmoe3_275m_emo_10b", {}), st), 3) for st in steps]],
            ["standard MoE", *[f(m(ref.get("olmoe3_275m_10b", {}), st), 3) for st in steps]]]
    out += section("Validation CE during training",
        "Mean CE over the 11 v3-small validation sets (one padded instance per document) at the checkpoint steps; the learned-pool model "
        "routes each validation document with its predicted d, the uniform-pool EMO model with the full expert set.",
        table(["model", *[f"step {int(st):,}" for st in steps]], rows),
        "With pools of about 140 experts on average (60% of documents at 64 or fewer), the learned-pool model ends at the standard model's "
        "validation CE and 0.028 below the uniform-pool EMO model evaluated with all 512 experts. Train CE over the last 100 steps: 2.452 vs "
        "2.443 (uniform EMO) and 2.434 (standard).")
    H = ROOT / "sparse_experts/olmoe3_routing/runs/emo_learnedd"
    hp = H / "none/meta.json"; hf = H / "fixed512/meta.json"
    if hp.exists() or hf.exists():
        rows = []
        if hp.exists():
            mp = json.load(open(hp)); pp = mp.get("pred_pool_mean") or {}
            rows.append(["predicted d", f(mp["mean_ce"], 3), ", ".join(f"L{l} {v:.0f}" for l, v in sorted(pp.items(), key=lambda kv: int(kv[0])))])
        if hf.exists():
            rows.append(["all 512 experts", f(json.load(open(hf))["mean_ce"], 3), "512"])
        refs = {"EMO, uniform pools": ROOT / "sparse_experts/olmoe3_routing/runs/emo/none/meta.json", "standard MoE": ROOT / "sparse_experts/olmoe3_routing/runs/std/none/meta.json"}
        for lab, pth in refs.items():
            if pth.exists(): rows.append([lab, f(json.load(open(pth))["mean_ce"], 3), "512"])
        out += section("Held-out CE, both eval modes",
            "The same 65.5M unseen training-stream tokens as the rest of the report, through the final checkpoint routing with the predicted "
            "d per document and, separately, with every expert available (the fixed eval pool); mean token CE.",
            table(["routing", "held-out CE", "mean pool per layer (tokens)"], rows),
            "On the held-out sample the learned pools do better than opening every expert (2.460 vs 2.474): the model was trained with its "
            "pools and prefers them. Against the other arms it matches the uniform-pool EMO model (2.463) and stays 0.016 behind the standard "
            "model (2.444); the token-weighted mean pool is 320&ndash;360 experts because long documents get the large pools. "
            "Its document-level structure is stronger than the uniform-pool model's (Q1 purity at k = 4, layers 1/5/9: 0.52/0.60/0.55 vs "
            "0.34/0.51/0.54) but less aligned across layers (Q2 block agreement with layer 9, NMI 0.65&ndash;0.94 vs 0.85&ndash;1.00); both "
            "rows are in the Q1 and Q2 grids. The spikes in its Q1 purity histograms are a quantisation effect: 27% of the held-out "
            "documents get a layer-5 pool of exactly 16 experts, so every token of such a document selects the same 16 experts and its purity "
            "is a multiple of 1/16 (7/16, 8/16, 9/16, &hellip;); no document of the uniform-pool model uses fewer than 65 experts.")
    else:
        out += card("info", "Held-out CE", "<p>Routing passes on the held-out sample (predicted d and full pool) running.</p>")
    return out


EXPLORER_CSS = """<style>
.xp .btn{display:inline-block;padding:4px 10px;margin:2px 6px 2px 0;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;font-size:13px}
.xp .btn.on{background:#2563eb;color:#fff;border-color:#2563eb}
.xp .meta{font-size:12px;color:#475569;margin:6px 0 10px}
.xp .doc{border:1px solid #e2e8f0;border-radius:6px;padding:8px 10px;margin:8px 0;background:#fff}
.xp .doc .hd{font-size:12px;color:#334155;margin-bottom:4px}.xp .doc .hd b{color:#0f172a}
.xp .doc .tag{display:inline-block;padding:0 6px;border-radius:4px;background:#eef2f7;margin-right:6px;font-size:11px}
.xp .doc pre{white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.35;margin:0;max-height:220px;overflow:hidden;font-family:ui-monospace,Menlo,Consolas,monospace;color:#1e293b}
.xp .doc pre.open{max-height:none}.xp .doc .more{font-size:12px;color:#2563eb;cursor:pointer;margin-top:4px}
.xp table{font-size:12px}
</style>"""
EXPLORER_JS = """<script>(function(){
const D=JSON.parse(document.getElementById('explorer-data').textContent);
const esc=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function card(d,showPools){const pools=showPools&&d.pools?'<span class="tag">pools L1..L9: '+d.pools.join(' / ')+'</span>':'';
 return '<div class="doc"><div class="hd"><span class="tag">'+esc(d.family)+'</span><b>'+esc(d.source)+'</b> &middot; '+d.tokens+' tokens &middot; in-group share '+d.share.toFixed(2)+' '+pools+'</div>'
 +'<pre>'+esc(d.snippet)+'</pre>'+(d.full.length>d.snippet.length?'<div class="more" data-full="'+esc(d.full).replace(/"/g,'&quot;')+'">show more</div>':'')+'</div>';}
function wire(root){root.querySelectorAll('.more').forEach(m=>m.addEventListener('click',()=>{const pre=m.previousElementSibling;if(pre.classList.contains('open')){pre.textContent=m.dataset.snip;pre.classList.remove('open');m.textContent='show more';}else{m.dataset.snip=pre.textContent;pre.textContent=m.dataset.full;pre.classList.add('open');m.textContent='show less';}}));}
// section 1: documents by sub-model
const s1=document.getElementById('xp-groups'); if(s1&&D.models){const keys=Object.keys(D.models); let mk=keys[0], gi=0;
 const mb=document.getElementById('xp-model'), gb=document.getElementById('xp-group'), body=document.getElementById('xp-groups-body');
 function render(){mb.innerHTML=keys.map(k=>'<span class="btn'+(k===mk?' on':'')+'" data-k="'+k+'">'+esc(D.models[k].label)+'</span>').join('');
  const M=D.models[mk]; gb.innerHTML=M.groups.map((g,i)=>'<span class="btn'+(i===gi?' on':'')+'" data-i="'+i+'">group '+g.group+' &middot; '+(100*g.token_share).toFixed(0)+'% of tokens</span>').join('');
  const g=M.groups[gi]; const fam=Object.entries(g.families).map(([f,v])=>f+' '+(100*v).toFixed(0)+'%').join(', ');
  body.innerHTML='<div class="meta">'+g.n_docs.toLocaleString()+' held-out documents; mean in-group share '+g.mean_share.toFixed(2)+' (assignment rule: '+(M.size_normalized?'selections per expert of the group':'raw count of selections')+'); experts per layer '+Object.entries(g.experts_per_layer).map(([l,n])=>'L'+l+':'+n).join(' ')+'<br>document families: '+fam+'<br>'+g.docs.length+' random documents (at least 64 tokens), most typical first:</div>'+g.docs.map(d=>card(d,mk==='learnedd')).join('');
  mb.querySelectorAll('.btn').forEach(b=>b.addEventListener('click',()=>{mk=b.dataset.k;gi=0;render();})); gb.querySelectorAll('.btn').forEach(b=>b.addEventListener('click',()=>{gi=+b.dataset.i;render();})); wire(body);}
 render();}
// section 2: learned pool size per document
const s2=document.getElementById('xp-pools'); if(s2&&D.buckets){const B=D.buckets; let bi=0; const bb=document.getElementById('xp-bucket'), body=document.getElementById('xp-pools-body');
 function render(){bb.innerHTML=B.buckets.map((b,i)=>'<span class="btn'+(i===bi?' on':'')+'" data-i="'+i+'">'+b.name+' &middot; '+(100*b.frac_docs).toFixed(0)+'% of docs</span>').join('');
  const b=B.buckets[bi]; const fam=Object.entries(b.families).map(([f,v])=>f+' '+(100*v).toFixed(0)+'%').join(', ');
  body.innerHTML='<div class="meta">'+b.n_docs.toLocaleString()+' documents ('+(100*b.frac_docs).toFixed(1)+'% of documents, '+(100*b.frac_tokens).toFixed(1)+'% of tokens); mean length '+(b.mean_tokens||0).toFixed(0)+' tokens, median '+(b.median_tokens||0).toFixed(0)+'<br>document families: '+fam+'<br>'+b.docs.length+' random documents:</div>'+b.docs.map(d=>card(d,true)).join('');
  bb.querySelectorAll('.btn').forEach(x=>x.addEventListener('click',()=>{bi=+x.dataset.i;render();})); wire(body);}
 render();}
})();</script>"""


def build_explorer():
    fp = OUT / "explorer.json"
    if not fp.exists():
        return card("warn", "Explorer", "<p>Explorer data not built yet.</p>")
    D = json.load(open(fp)); payload = open(fp).read().replace("</", "<\\/")
    body = card("info", "What this shows",
        "<p>The held-out 20B-window documents (7,991 instances, 56,547 documents from training-stream steps 38,148&ndash;38,547, unseen by every "
        "model) as the Q3 pipeline partitions them into the four sub-models, for three start models. Each document goes to the group receiving "
        "most of its layer 2&ndash;9 top-16 selections in that model (per expert of the group for the standard model). Text is decoded with the "
        "dolma2 tokenizer; the source label is the training mix's own label for the document's shard.</p>")
    body += card("info", "Documents by sub-model",
        '<div class="xp" id="xp-groups"><div id="xp-model"></div><div id="xp-group"></div><div id="xp-groups-body"></div></div>')
    if D.get("buckets"):
        B = D["buckets"]
        fam_rows = [[fam, f"{v['n']:,}", f(v["mean_pool"], 0), f(v["median_pool"], 0), f"{100*v['frac_le16']:.0f}%", f"{100*v['frac_le64']:.0f}%", f(v["mean_tokens"], 0)] for fam, v in B["by_family"].items()]
        len_rows = [[r, f"{v['n']:,}", f(v["mean_pool"], 0), f"{100*v['frac_le16']:.0f}%", f"{100*v['frac_le64']:.0f}%"] for r, v in B["by_length"].items()]
        body += card("info", "Learned pool size per document (EMO 512e, learned pools)",
            "<p>The learned-pool model's predicted pool size for each held-out document (one prediction per MoE layer; here the mean over "
            f"layers 2&ndash;9, {B['n_docs']:,} documents with at least 64 tokens). Mean pool per layer L1&ndash;L9: {' / '.join(str(v) for v in B['layer_mean'])}.</p>"
            "<p>Pool size is almost entirely a function of document length, not topic: documents of 64&ndash;128 tokens get a mean pool of 17 "
            "(72% exactly 16), 128&ndash;512 tokens 21, 512&ndash;2,048 tokens 164, and longer documents 482. That is what the coverage rule implies: "
            "a short document's tokens touch few experts, so few experts carry more than 0.2% of its routing; a long document spreads its routing "
            "over most of them. Within a length band the families differ little; PDFs get the largest pools because they are the longest documents.</p>"
            "<p><b>By document family</b> (mean and median pool, share of documents whose mean pool is 16 or at most 64):</p>"
            + table(["family", "documents", "mean pool", "median pool", "pool = 16", "pool &le; 64", "mean tokens"], fam_rows)
            + "<p><b>By document length</b>:</p>" + table(["tokens", "documents", "mean pool", "pool = 16", "pool &le; 64"], len_rows)
            + '<p><b>Documents by pool-size bucket</b>:</p><div class="xp" id="xp-pools"><div id="xp-bucket"></div><div id="xp-pools-body"></div></div>')
    else:
        body += card("info", "Learned pool size per document", "<p>Per-document pool pass running.</p>")
    return EXPLORER_CSS + body + f'<script id="explorer-data" type="application/json">{payload}</script>' + EXPLORER_JS


def build_next():
    return card("info", "Next steps", "<ul><li>Add the 2000-expert arms (EP=2) to the partition and block-agreement grids once their 10B runs finish.</li>"
                "<li>Use the persistent document-level blocks as the expert subsets for selective-expert finetuning, as in the sparse_experts plan.</li></ul>")


Q5_BACKUP = OUT / "q5_backup.html"
EXTRA_CSS = "<style>.muted{color:var(--muted);font-weight:normal;font-size:0.85em} .what{color:#475569;font-size:0.93em;border-left:3px solid #cbd5e1;padding-left:10px;margin:4px 0 10px}</style>"


def q5_page(body, path, title, lead):
    """A self-contained single-page copy of the Q5 tab (its own CSS, inline SVG charts, explorer and scripts; no external resources)."""
    import datetime; stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style>{EXTRA_CSS}
<style>body{{padding:0 8px}}</style></head><body><p class="muted">{lead} Built {stamp} by scripts/olmoe3_routing/build_report.py.</p><main><section class="tab active" id="q5">{body}</section></main>{CHART_JS}</body></html>""")
    print(f"Wrote Q5 page -> {path} ({path.stat().st_size/1e6:.1f} MB)")

ARTIFACT_CSS = """<style>
:root { /* Disjoint Training Report: one reading column with a sticky contents rail; charts may run wider than the text measure. Complete stylesheet: nothing inherited from the parent report */
  --paper:#f3f5f7; --panel:#ffffff; --ink:#172029; --muted:#5d6975; --line:#d8dee5; --accent:#1d5b86; --accent-soft:#e6eff6; --good:#2a7f62; --bad:#b4232c;
  --font-display:"IBM Plex Serif",Georgia,"Times New Roman",serif; --font-body:"IBM Plex Sans","Helvetica Neue",Arial,sans-serif; --font-mono:"IBM Plex Mono",Menlo,Consolas,monospace;
  color-scheme:light; }
* { box-sizing:border-box; }
html { scroll-behavior:smooth; background:var(--paper); } @media (prefers-reduced-motion:reduce) { html { scroll-behavior:auto; } }
body { margin:0; background:var(--paper); color:var(--ink); font-family:var(--font-body); font-size:15px; line-height:1.55; }
a { color:var(--accent); }
.rp-head { background:var(--panel); color:var(--ink); border-bottom:1px solid var(--line); padding:32px 24px 26px; }
.rp-head > div { max-width:1400px; margin:0 auto; }
.rp-head .eyebrow { margin:0 0 10px; font-size:12.5px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
.rp-head h1 { margin:0; font:600 40px/1.1 var(--font-display); color:var(--ink); letter-spacing:-.01em; text-wrap:balance; }
.rp-head .dek { margin:0; max-width:68ch; font-size:18px; line-height:1.45; color:var(--ink); }
.rp-foot { margin:48px 0 0; max-width:80ch; font-size:12.5px; color:var(--muted); border-top:1px solid var(--line); padding-top:12px; }
.rp-wrap { max-width:1400px; margin:0 auto; padding:24px 24px 96px; display:grid; grid-template-columns:minmax(0,1fr); gap:32px; }
.rp-toc { display:block; background:transparent; padding:0; font-size:13.5px; }
.rp-toc h2 { margin:0 0 8px; font:600 12.5px var(--font-body); letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
.rp-toc ol { list-style:none; margin:0; padding:0; max-width:none; display:flex; flex-wrap:wrap; gap:4px 18px; }
.rp-toc li { margin:0; }
.rp-toc a { color:var(--ink); text-decoration:none; display:inline-block; padding:3px 0; border-left:2px solid transparent; }
.rp-toc a .n { display:inline-block; min-width:1.6em; color:var(--muted); font-variant-numeric:tabular-nums; }
.rp-toc a:hover, .rp-toc a.current { color:var(--accent); }
a:focus-visible, input:focus-visible, button:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
main { min-width:0; max-width:1120px; margin:0; padding:0; }
section.tab { display:block; }
main p, main ul, main ol { max-width:72ch; } main li { margin:4px 0; }
main h3, main h4 { text-wrap:balance; }
.card { background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:18px 22px; margin:18px 0; }
.card h3 { margin:0 0 10px; font:600 15.5px/1.3 var(--font-body); color:var(--ink); scroll-margin-top:16px; }
.card.ok { border-left-color:var(--accent); background:var(--accent-soft); } .card.ok h3 { color:var(--accent); } .card.ok p { font-size:16.5px; line-height:1.5; max-width:70ch; }
.card.results { border-left-color:var(--good); } .card.results h3 { color:var(--good); }
.card.goal { border-left-color:var(--accent); } .card.method { border-left-color:#6b4fa3; }
.what { color:var(--muted); font-size:14px; border-left:3px solid var(--line); padding-left:12px; margin:4px 0 12px; }
.muted { color:var(--muted); font-weight:normal; font-size:.85em; }
.note { font-size:13px; color:var(--muted); } .missing { color:var(--bad); font-size:13px; }
.variant { margin:56px 0 8px; padding:0; border-left:0; border-top:3px solid var(--vc); scroll-margin-top:16px; }
.variant > h2 { margin:16px 0 6px; font:600 26px/1.2 var(--font-display); color:var(--ink); letter-spacing:-.005em; text-wrap:balance; }
.variant > h2 .vb { display:inline-block; min-width:30px; height:30px; line-height:30px; padding:0 6px; margin-right:12px; border-radius:4px; background:var(--vc); color:#fff; text-align:center; font:600 14px/30px var(--font-body); vertical-align:4px; }
.variant > p.lead { margin:0 0 16px; color:var(--muted); font-size:15.5px; max-width:72ch; }
.rp-index { display:block; } .q3index li { margin:3px 0; }
.scroll { overflow-x:auto; -webkit-overflow-scrolling:touch; margin:12px 0; } .scroll table { margin:0; }
table { border-collapse:collapse; margin:12px 0; font-size:13.5px; font-variant-numeric:tabular-nums; width:auto; max-width:100%; }
th, td { border:0; border-bottom:1px solid var(--line); padding:7px 12px; text-align:left; vertical-align:top; }
th { background:transparent; border-bottom:2px solid var(--ink); font-weight:600; }
tbody tr:hover { background:var(--accent-soft); }
code { font-family:var(--font-mono); font-size:.88em; background:var(--accent-soft); color:var(--ink); padding:1px 5px; border-radius:3px; }
.figrow { display:flex; gap:16px; flex-wrap:wrap; margin:14px 0; }
figure { flex:1 1 380px; min-width:0; max-width:720px; margin:0; } figure img { width:100%; max-width:100%; border:1px solid var(--line); border-radius:6px; background:#fff; }
figcaption { font-size:12.5px; color:var(--muted); margin-top:4px; }
.lc svg, .rs-panel svg { font-family:var(--font-body); } .lc .lc-title, .rs-panel h4 { font-family:var(--font-body); }
@media (min-width:1100px) {
  .rp-wrap { grid-template-columns:230px minmax(0,1fr); gap:44px; }
  .rp-toc { position:sticky; top:20px; align-self:start; max-height:calc(100vh - 40px); overflow:auto; }
  .rp-toc ol { display:block; }
  .rp-toc a { display:block; padding:5px 0 5px 10px; margin-left:-12px; }
  .rp-toc a.current { border-left-color:var(--accent); }
  .rp-index { display:none; }
}
@media (max-width:640px) {
  .rp-head { padding:24px 16px 20px; } .rp-head h1 { font-size:30px; } .rp-head .dek { font-size:16px; }
  .rp-wrap { padding:16px 16px 64px; } .card { padding:14px 16px; } table { font-size:12.5px; } th, td { padding:5px 8px; }
}
</style>"""
ARTIFACT_JS = """<script>(function(){const links=[...document.querySelectorAll('.rp-toc a')];const secs=links.map(a=>document.querySelector(a.getAttribute('href'))).filter(Boolean);
if(!secs.length||!('IntersectionObserver' in window))return;const set=id=>links.forEach(a=>a.classList.toggle('current',a.getAttribute('href')==='#'+id));
const io=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting)set(e.target.id);});},{rootMargin:'-10% 0px -70% 0px'});secs.forEach(s=>io.observe(s));})();</script>"""


PRESENTATION_PLOTS = []   # (title, html) entries of the "Presentation plots" tab of the Disjoint Training Report (user request 2026-11-12): filled on request


def pres_plot_block_a():
    """Presentation plot 1 (user request 2026-11-12): block A's stages 2-4 chart (EMO 512e, routing-based 4-way split, window 1 10B -> 20B) with only
    the continued baseline, the merged squares and the start model, x = tokens trained."""
    hv = lambda tag: _ce(HELD / f"{tag}/none"); start = hv("emo_step19074")
    steps = [st for st, _ in MATCH]; toks = [st * 524288 / 1e9 for st in steps]
    b = [start if st == 19074 else hv(f"baseline_step{st}") for st in steps]; m = [start if st == 19074 else hv(f"merged_match{st}") for st in steps]
    if not any(v is not None for v in b[1:] + m[1:]): return ""
    ch = CHART_CSS + line_chart(toks, [{"name": "baseline (full model, continued)", "y": b, "color": "#059669"}, {"name": "disjoint training w. specialization", "y": m, "color": "#2563eb"},
                                      {"name": "start model (10B)", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"}],
                               title="", y_label="held-out CE", x_label="tokens trained", xlabels=["" if abs(t - 10.49) < 0.05 else f"{t:.3g}B" for t in toks], W=1300, H=720, fs=3.0)   # presentation: no title, 3x fonts; the 10.5B tick label would collide with 10B
    what = ("The original disjoint-training experiment (block A of the routing report): the EMO 512e model at 10B tokens is split by its own routing into 4 sub-models (spectral expert groups, "
            "each document assigned to the group its routing favours), the sub-models train separately on their documents of the next 10B tokens and are merged at matched points; "
            "compared with the same model continued jointly on all documents. Held-out CE on the 20B-window sample; the 10B point is the start model.")
    return f"<p>{what}</p>" + ch


def pres_plot_std_control(with_remerge=False, model="std", squares=True, with_l4=False):
    """Presentation plots 2-4 (user request 2026-11-12): a start model's panel of the report's explorer: joint training, the merged 4 random squares at
    sub-model LR 8e-4 and the squares alone (mean of 4), 10B -> 130B, same style as plot 1; plot 3 adds the std re-merge line, plot 4 is the EMO 512e panel."""
    d = next((x for x in control_explorer_data() if x["id"] == model), None)
    if not d or "m4" not in d["series"]: return ""
    toks = d["toks"]; S = d["series"]; start = S["start"]["h"][0]
    lab = ["10B", "20B", "30B", "61B", "87B", "113B", "130B"]; want = [10.0, 20.001, 30.0, 61.069, 87.282, 113.496, 130.0]
    xl = [next((l for l, w in zip(lab, want) if abs(t - w) < 0.01), "") for t in toks]
    m4_name = "disjoint training, 4 random partitions" + (", sub-model LR 8e-4" if with_l4 else "")
    ser = [{"name": "baseline (joint training)", "y": S["baseline"]["h"], "color": "#059669", "gap": True}, {"name": m4_name, "y": S["m4"]["h"], "color": "#2563eb", "gap": True}]
    if squares: ser.append({"name": "partitions alone, mean of 4", "y": S["s4"]["h"], "color": "#2563eb", "dashed": True, "gap": True})
    if with_l4 and "l4" in S: ser.append({"name": "disjoint training, 4 random partitions, sub-model LR 4e-4", "y": S["l4"]["h"], "color": "#ea580c", "gap": True})
    if with_remerge and "rm" in S: ser.append({"name": "re-merged + re-partitioned at 61B", "y": S["rm"]["h"], "color": "#7c3aed", "gap": True})
    ser.append({"name": "start model (10B)", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"})
    ch = CHART_CSS + line_chart(toks, ser, title="", y_label="held-out CE", x_label="tokens trained", xlabels=xl, W=1300, H=720, fs=3.0)
    what = (f"The {'standard-routing' if model == 'std' else 'EMO'} 512e model split into 4 random squares (random expert groups, random document split) at sub-model LR 8e-4 and trained 10B to 130B "
            "(section 1 of the report): the merged model and the squares alone against the same model continued jointly. Held-out CE on the 300B-stream sample.")
    return f"<p>{what}</p>" + ch


def pres_plot_scales_row(with_l8=False):
    """Presentation plot 6 (user request 2026-11-12): one row of three panels, EMO 512e / 1000e / 2000e, each with joint training and the merged 4 random
    partitions at sub-model LR 4e-4 (and the start model), 10B -> 130B."""
    data = {x["id"]: x for x in control_explorer_data()}; panels = []
    for mid, lab in (("emo", "EMO 512e"), ("emo1000", "EMO 1000e"), ("emo2000", "EMO 2000e")):
        d = data.get(mid)
        if not d or "l4" not in d["series"]: continue
        toks = d["toks"]; S = d["series"]; start = S["start"]["h"][0]
        xl = [next((l for l, w in zip(["10B", "30B", "61B", "87B", "130B"], [10.0, 30.0, 61.069, 87.282, 130.0]) if abs(t - w) < 0.01), "") for t in toks]
        ser = [{"name": "baseline (joint training)", "y": S["baseline"]["h"], "color": "#059669", "gap": True}, {"name": "disjoint training, 4 random partitions", "y": S["l4"]["h"], "color": "#ea580c", "gap": True}]
        if with_l8 and "l8" in S: ser.append({"name": "disjoint training, 8 random partitions", "y": S["l8"]["h"], "color": "#7c3aed", "gap": True})
        ser.append({"name": "start model (10B)", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"})
        ch = line_chart(toks, ser, title="", y_label="held-out CE", x_label="tokens trained", xlabels=xl, W=440, H=420, fs=2.0, legend_on=False)   # one shared legend row under the three panels
        panels.append(f'<div style="flex:1 1 0;min-width:0"><div style="font-size:28px;font-weight:600;line-height:1.2;margin:0 0 6px 46px">{lab}</div>{ch}</div>')
    if not panels: return ""
    what = (f"The three EMO start models (512, 1000 and 2000 experts) split into 4 random partitions at sub-model LR 4e-4 and trained 10B to 130B{' (and into 8 random partitions, 10B to 30B)' if with_l8 else ''}, each against its own joint "
            "continuation (sections 1 and 3 of the report). Held-out CE on the 300B-stream sample.")
    sw = lambda c, style: f'<span style="display:inline-block;width:36px;border-top:4px {style} {c};vertical-align:middle;margin-right:8px"></span>'
    legend = ('<div style="font-size:24px;display:flex;justify-content:center;gap:48px;flex-wrap:wrap;margin:10px 0 4px">'
              f'<span>{sw("#059669", "solid")}baseline (joint training)</span><span>{sw("#ea580c", "solid")}disjoint training, 4 random partitions</span>'
              + (f'<span>{sw("#7c3aed", "solid")}disjoint training, 8 random partitions</span>' if with_l8 else "") + f'<span>{sw("#64748b", "dashed")}start model (10B)</span></div>')
    return f"<p>{what}</p>" + CHART_CSS + '<div style="display:flex;gap:12px;align-items:flex-start">' + "".join(panels) + "</div>" + legend


def pres_plot_freeze():
    """Presentation plot 8 (user request 2026-11-12): EMO 512e, joint training and the merged 4 random partitions at sub-model LR 4e-4, plus the merged 8 random
    partitions at 4e-4 and its three freeze ablations (routers frozen / routers + attention frozen / everything but the experts frozen), 10B -> 30B."""
    d = next((x for x in control_explorer_data() if x["id"] == "emo"), None)
    if not d or "l4" not in d["series"]: return ""
    S = d["series"]; keep = [i for i, t in enumerate(d["toks"]) if t <= 30.01]; toks = [d["toks"][i] for i in keep]; start = S["start"]["h"][0]
    pick = lambda key: [S[key]["h"][i] for i in keep] if key in S else None
    xl = [next((l for l, w in zip(["10B", "15.7B", "20B", "30B"], [10.0, 15.729, 20.001, 30.0]) if abs(t - w) < 0.01), "") for t in toks]
    spec = [("baseline", "baseline (joint training)", "#059669", False), ("l4", "disjoint training, 4 random partitions", "#ea580c", False), ("l8", "disjoint training, 8 random partitions", "#7c3aed", False),
            ("f8r", "8 partitions, routers frozen", "#0891b2", True), ("f8ra", "8 partitions, routers + attention frozen", "#d97706", True), ("f8e", "8 partitions, everything frozen except experts", "#db2777", True)]
    ser = [{"name": lab, "y": pick(k), "color": c, "gap": True, "dashed": dsh} for k, lab, c, dsh in spec if pick(k)]
    ser.append({"name": "start model (10B)", "y": [start] * len(toks), "const": True, "dashed": True, "color": "#64748b"})
    ch = CHART_CSS + line_chart(toks, ser, title="", y_label="held-out CE", x_label="tokens trained", xlabels=xl, W=1300, H=720, fs=3.0)
    what = ("EMO 512e, 10B to 30B: joint training, the merged 4 random partitions at sub-model LR 4e-4, the merged 8 random partitions at 4e-4 and the same 8-partition split with parameters "
            "frozen in the sub-models (section 5 of the report): routers frozen, routers and attention frozen, everything frozen except the experts. Held-out CE on the 300B-stream sample.")
    return f"<p>{what}</p>" + ch


def presentation_section():
    global PRESENTATION_PLOTS
    PRESENTATION_PLOTS = [(t, h) for t, h in [("1. Merged squares vs continued baseline (block A, EMO 512e, 10B to 20B)", pres_plot_block_a()),
                                              ("2. Standard MoE 512e: joint training vs merged 4 random squares vs the squares alone (10B to 130B)", pres_plot_std_control()),
                                              ("3. As plot 2, plus the merge re-merged and re-partitioned at 61B", pres_plot_std_control(with_remerge=True)),
                                              ("4. EMO 512e: joint training vs merged 4 random squares vs the squares alone (10B to 130B)", pres_plot_std_control(model="emo")),
                                              ("5. EMO 512e: joint training vs merged 4 random squares at sub-model LR 8e-4 and 4e-4 (10B to 130B)", pres_plot_std_control(model="emo", squares=False, with_l4=True)),
                                              ("6. EMO 512e / 1000e / 2000e: joint training vs merged 4 random partitions at sub-model LR 4e-4 (10B to 130B)", pres_plot_scales_row()),
                                              ("7. As plot 6, plus the merged 8 random partitions at sub-model LR 4e-4 (10B to 30B)", pres_plot_scales_row(with_l8=True)),
                                              ("8. EMO 512e: joint training, merged 4 and 8 random partitions at sub-model LR 4e-4, and the 8-partition freeze ablations (10B to 30B)", pres_plot_freeze())] if h]
    """The second tab of the Disjoint Training Report: plots prepared for the presentation, one card each, independent of the report sections."""
    if not PRESENTATION_PLOTS:
        return card("info", "Presentation plots", "<p>Plots for the presentation go here, one card each. None yet: ask for the first one.</p>")
    return "".join(card("results", t, h) for t, h in PRESENTATION_PLOTS)


TAB_CSS = ("<style>.rp-tabs{max-width:1400px;margin:18px auto 0;display:flex;gap:6px;border-bottom:1px solid var(--line)}"
           ".rp-tabs button{font:600 14px/1 inherit;font-family:inherit;color:var(--muted);background:none;border:0;border-bottom:3px solid transparent;padding:10px 14px 12px;cursor:pointer;margin-bottom:-1px}"
           ".rp-tabs button.on{color:var(--ink);border-bottom-color:#1d5b86}.rp-tabs button:hover{color:var(--ink)}"
           "body.tab-plots .rp-toc,body.tab-paper .rp-toc{display:none}body.tab-plots #q5,body.tab-paper #q5{display:none}body:not(.tab-plots) #plots{display:none}body:not(.tab-paper) #paper{display:none}"
           "body.tab-plots .rp-wrap,body.tab-paper .rp-wrap{display:block}body.tab-plots .rp-wrap > main,body.tab-paper .rp-wrap > main{max-width:1400px;margin:0 auto;width:100%}#plots .card,#paper .card{max-width:none}</style>")
TAB_JS = ("<script>(function(){const b=document.body,bt=[...document.querySelectorAll('.rp-tabs button')];"
          "const T=['plots','paper'],h=()=>location.hash.slice(1);"
          "const show=t=>{T.forEach(x=>b.classList.toggle('tab-'+x,t===x));bt.forEach(x=>x.classList.toggle('on',x.dataset.tab===t));if(T.includes(t)){history.replaceState(null,'','#'+t);}else if(T.includes(h())){history.replaceState(null,'',' ');}};"
          "bt.forEach(x=>x.addEventListener('click',()=>show(x.dataset.tab)));show(T.includes(h())?h():'report');"
          "window.addEventListener('hashchange',()=>{if(T.includes(h()))show(h());else if(location.hash.startsWith('#s'))show('report');});})();</script>")


def paper_ready_section():
    """The third tab of the Disjoint Training Report: the tuned baseline (scripts/paper_ready/report_section.py)."""
    import sys; sys.path.insert(0, str(ROOT / "scripts/paper_ready")); import report_section
    return report_section.section(card, table, line_chart, CHART_CSS)


def artifact_page(body, path):
    """The Disjoint Training Report: Q5 as its own page (a Claude artifact). Same content as the Q5 tab, renumbered 1-8 (the 5A-5H
    letters only mean something inside the parent report), with a header, a sticky contents rail and its own stylesheet."""
    import datetime, re
    letters = "ABCEFGHIJKLMNOPQR"; num = lambda L: str(letters.index(L) + 1)   # no 5D any more (its sweeps live in 5B)
    for L in letters:
        body = body.replace(f'id="q5-5{L}"', f'id="s{num(L)}"').replace(f'href="#q5-5{L}"', f'href="#s{num(L)}"').replace(f'<span class="vb">5{L}</span>', f'<span class="vb">{num(L)}</span>').replace(f'<b>5{L}</b> &middot;', f'<b>{num(L)}</b> &middot;')
    body = re.sub(r"boxes 5([A-M])((?:, 5[A-M])+)", lambda m: "sections " + ", ".join(num(x) for x in re.findall(r"5([A-M])", m.group(0))), body)
    body = re.sub(r"box 5([A-M])", lambda m: "section " + num(m.group(1)), body)
    body = body.replace('<div class="card info"><h3>Experiments</h3>', '<div class="card info rp-index"><h3>Experiments</h3>')
    body = re.sub(r'<div class="card ok"><h3>Question</h3>.*?</div>', "", body, count=1, flags=re.S)   # the question card (user 2026-11-03: title only, no question box)
    toc = "".join(f'<li><a href="#s{num(L[1])}"><span class="n">{num(L[1])}</span> {t}</a></li>' for L, t, _, _ in VARIANTS if L.startswith("5") and f'id="s{num(L[1])}"' in body)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Disjoint Training Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&family=IBM+Plex+Mono&display=swap" rel="stylesheet">
{ARTIFACT_CSS}</head>
<body><header class="rp-head"><div><h1>Disjoint Training Report</h1></div><div class="rp-tabs"><button type="button" class="on" data-tab="report">Report</button><button type="button" data-tab="plots">Presentation plots</button><button type="button" data-tab="paper">Paper-ready</button></div></header>
<div class="rp-wrap"><nav class="rp-toc" aria-label="Contents"><h2>Contents</h2><ol>{toc}</ol></nav>
<main><section class="tab active" id="q5">{body}</section><section class="tab active" id="plots">{presentation_section()}</section><section class="tab active" id="paper">{paper_ready_section()}</section><p class="rp-foot">Built {stamp} by scripts/olmoe3_routing/build_report.py. Held-out cross-entropy in nats per token on a 300B-stream sample of 8,000 unseen documents and on the v3-small ppl sets.</p></main></div>
{CHART_JS}{ARTIFACT_CSS}{TAB_CSS}{ARTIFACT_JS}{TAB_JS}</body></html>""")   # the stylesheet is repeated after the body so it also wins over the inline <style> blocks of the sections)
    print(f"Wrote Disjoint Training Report -> {path} ({path.stat().st_size/1e6:.1f} MB)")


def freeze_q5(body):
    """Frozen copy of the Q5 tab (claude_outputs/olmoe3_routing/q5_backup.html), taken 2026-11-02 before the Q5 clean-up so the old and new Q5
    can be compared side by side (Q5_backup tab); `build_report.py --freeze-q5` overwrites it with the current Q5."""
    q5_page(body, Q5_BACKUP, "Q5 backup", "Frozen copy of the Q5 tab.")


def build_q5_backup():
    """The Q5_backup tab: the frozen snapshot rendered in an isolated iframe (its own ids, scripts and explorer, independent of the live Q5)."""
    if not Q5_BACKUP.exists(): return ""
    import datetime; stamp = datetime.datetime.fromtimestamp(Q5_BACKUP.stat().st_mtime, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = html.escape(Q5_BACKUP.read_text(), quote=True)
    return (card("info", "Frozen copy of Q5", f"<p>Verbatim snapshot of the Q5 tab as built on <b>{stamp}</b>, kept for comparison while Q5 is cleaned up. It is rendered in an "
                 "isolated frame, so its charts and explorer work on their own and nothing here changes when Q5 does. Refresh it with "
                 "<code>python scripts/olmoe3_routing/build_report.py --freeze-q5</code>; delete <code>claude_outputs/olmoe3_routing/q5_backup.html</code> to drop this tab.</p>")
            + f'<iframe id="q5b-frame" srcdoc="{doc}" style="width:100%;height:1200px;border:1px solid #cbd5e1;border-radius:6px;background:#fff"></iframe>'
            "<script>(function(){const f=document.getElementById('q5b-frame');setInterval(()=>{try{const h=f.contentDocument&&f.contentDocument.documentElement.scrollHeight;"
            "if(h&&Math.abs(h-f.clientHeight)>8)f.style.height=(h+24)+'px';}catch(e){}},800);})();</script>")


def main():
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--freeze-q5", action="store_true", help="overwrite the frozen Q5 snapshot (Q5_backup tab) with the current Q5")
    ap.add_argument("--q5-page", metavar="PATH", help="also write the current Q5 as the Disjoint Training Report, a self-contained single page (published as a Claude artifact)"); a = ap.parse_args()
    q5_body = build_q5_controls()
    if a.freeze_q5: freeze_q5(q5_body)
    if a.q5_page: artifact_page(q5_body, Path(a.q5_page))
    tabs = [
        ("overview", "Overview", build_overview()),
        ("q1", QUESTIONS[0][1], build_q5()),
        ("q2", QUESTIONS[1][1], build_q6()),
        ("q3", QUESTIONS[2][1], build_q3()),
        ("q4", QUESTIONS[3][1], build_q4()),
        ("q5", QUESTIONS[4][1], q5_body),
        ("q5b", "Q5_backup", build_q5_backup()),
        ("explorer", "Explorer", build_explorer()),
        ("next", "Next steps", build_next()),
    ]
    tabs = [t for t in tabs if t[2]]   # a tab with no body (e.g. Q5_backup without its snapshot file) is left out
    nav = "".join(f'<button data-target="{tid}">{name}</button>' for tid, name, _ in tabs)
    sections = "".join(f'<section class="tab" id="{tid}">{body}</section>' for tid, _, body in tabs)
    import datetime; stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = "OLMoE3-ladder 275M: document-level expert blocks, standard MoE vs EMO"
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style>{EXTRA_CSS}</head>
<body><header><a class="home-link" href="/">&larr; all reports</a><h1>{html.escape(title)}</h1>
<p>olmoe3_routing &mdash; document-level expert blocks in the 275M-active OLMoE3-ladder models trained here (standard MoE vs EMO; 128 / 512 / 1000 experts),
from routing statistics on 65.5M unseen training-stream tokens &middot;
generated by scripts/olmoe3_routing/build_report.py on {stamp}</p></header>
<div class="topbar"><nav>{nav}</nav><div id="subnav"></div></div><main>{sections}</main><script>{JS}</script>{CHART_JS}{SUBNAV_JS}</body></html>"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.html").write_text(page)
    print(f"Wrote {OUT/'report.html'} ({(OUT/'report.html').stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
