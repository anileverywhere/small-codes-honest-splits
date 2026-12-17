"""Extra analyses for the IJACSA journal version.

Everything here is computed from result files that already exist
(no new training runs):
  - ICRCICN/3_experiments/results/{e3_matrix.csv, leak.json, leak_stats.json,
    amazon_stats.json, summary.csv}
  - the per-run records in the code repo (results/E1.jsonl), which hold
    per-class F1, confusion matrices and the adjacent-error share.
Outputs go to 04_analysis/out/ (numbers) and 03_manuscript/figures/ (figures).
Usage: python make_extra.py <dir with e3_matrix.csv, leak*.json, amazon_stats.json, summary.csv> <dir with E1.jsonl> [output dir]
In the code repository: python src/make_extra.py results/summary results figures
"""
import ast, json, sys, os, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType, no Type 3 fonts
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

RES, REPO = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 3:          # optional: one output directory for numbers and figures
    OUT = FIG = sys.argv[3]
else:                          # default layout of the IJACSA paper folder
    OUT = os.path.join(HERE, "out")
    FIG = os.path.join(HERE, "..", "03_manuscript", "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
report = {}

# ---------- 1. Amazon-4D statistics ----------
st = json.load(open(os.path.join(RES, "amazon_stats.json")))
rows = []
for dom, s in st.items():
    rows.append(dict(domain=dom, raw=s["raw"], dedup=s["dedup"], dup_removed=s["dup_removed"],
                     cutoff=datetime.datetime.fromtimestamp(s["cutoff_ts"] / 1000, datetime.timezone.utc).strftime("%Y-%m-%d"),
                     test_products_overlap=s["test_products_overlap"]))
report["amazon_stats"] = rows

# ---------- 2. Transfer matrices + heatmap ----------
m = pd.read_csv(os.path.join(RES, "e3_matrix.csv")).set_index(["name", "train"])
doms = ["Books", "Electronics", "Home_and_Kitchen", "Movies_and_TV"]
short = ["Books", "Electr.", "Home", "Movies"]
def mat(name):
    return np.array([[m.loc[(name, f"amz_{s}"), f"amz_{t}"] for t in doms] for s in doms]) * 100
ft, bn, rrb2, rrb05 = mat("ft_linear"), mat("bn-d64-l0"), mat("ae-d64-l2"), mat("ae-d64-l0.5")
report["transfer"] = {k: np.round(v, 1).tolist() for k, v in
                      dict(ft_linear=ft, ft_bn=bn, rrb_l2=rrb2, rrb_l05=rrb05).items()}
off = ~np.eye(4, dtype=bool)
report["transfer_ood_wins_bn_vs_ft"] = int((bn[off] > ft[off]).sum())
report["transfer_ood_wins_rrb2_vs_ft"] = int((rrb2[off] > ft[off]).sum())
report["transfer_ood_wins_rrb05_vs_ft"] = int((rrb05[off] > ft[off]).sum())
report["transfer_by_source_ood_mean"] = {
    s: dict(ft=round(float(ft[i, off[i]].mean()), 1), bn=round(float(bn[i, off[i]].mean()), 1),
            rrb2=round(float(rrb2[i, off[i]].mean()), 1)) for i, s in enumerate(doms)}
report["transfer_by_target_ood_mean"] = {
    t: dict(ft=round(float(ft[off[:, j], j].mean()), 1), bn=round(float(bn[off[:, j], j].mean()), 1),
            rrb2=round(float(rrb2[off[:, j], j].mean()), 1)) for j, t in enumerate(doms)}

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
im0 = ax[0].imshow(ft, cmap="Blues", vmin=44, vmax=58)
for i in range(4):
    for j in range(4):
        ax[0].text(j, i, f"{ft[i, j]:.1f}", ha="center", va="center", fontsize=8,
                   color="white" if ft[i, j] > 53 else "black")
d = bn - ft
lim = np.abs(d).max()
im1 = ax[1].imshow(d, cmap="RdBu", vmin=-lim, vmax=lim)
for i in range(4):
    for j in range(4):
        ax[1].text(j, i, f"{d[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                   color="white" if abs(d[i, j]) > 1.6 else "black")
for a, t in zip(ax, ["(a) FT-Lin: macro-F1 (%)",
                     "(b) FT-BN minus FT-Lin (points)"]):
    a.set_xticks(range(4)); a.set_xticklabels(short, fontsize=8)
    a.set_yticks(range(4)); a.set_yticklabels(short, fontsize=8)
    a.set_xlabel("Target domain (test)", fontsize=8); a.set_ylabel("Source domain (train)", fontsize=8)
    a.set_title(t, fontsize=8.5)
fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "transfer_heatmap.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "transfer_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 3. Per-class F1, confusion matrices, adjacent errors (E1) ----------
runs = [json.loads(l) for l in open(os.path.join(REPO, "E1.jsonl"))]
def test_of(r):
    t = r["test"]
    return ast.literal_eval(t) if isinstance(t, str) else t
want = {("distilbert-base-uncased", "ft_linear"): "FT-Lin",
        ("distilbert-base-uncased", "bn"): "FT-BN",
        ("distilbert-base-uncased", "ae"): "RRB",
        ("deberta-v3-base", "ft_linear"): "DeBERTaV3"}
pc = {}
for ds in ["sst5", "amz_all", "tweet"]:
    for (model, meth), lab in want.items():
        sel = [test_of(r)[ds] for r in runs if r["train"] == ds and r["model"] == model and r["method"] == meth]
        if not sel:
            continue
        cm = np.sum([np.array(s["cm"]) for s in sel], axis=0)
        pc[(ds, lab)] = dict(
            n_seeds=len(sel),
            per_class_f1=np.round(np.mean([s["per_class_f1"] for s in sel], axis=0) * 100, 1).tolist(),
            per_class_f1_sd=np.round(np.std([s["per_class_f1"] for s in sel], axis=0, ddof=1) * 100, 1).tolist(),
            acc=round(float(np.mean([s["acc"] for s in sel]) * 100), 1),
            mcc=round(float(np.mean([s["mcc"] for s in sel]) * 100), 1),
            mae=round(float(np.mean([s["mae"] for s in sel])), 3),
            adjacent_err_share=round(float(np.mean([s["adjacent_err_share"] for s in sel]) * 100), 1),
            cm_row_norm=np.round(cm / cm.sum(1, keepdims=True) * 100, 1).tolist())
report["per_class"] = {f"{k[0]}|{k[1]}": v for k, v in pc.items()}

fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
names = ["v.neg", "neg", "neut", "pos", "v.pos"]
for a, (ds, title) in zip(ax, [("sst5", "(a) SST-5"), ("amz_all", "(b) Amazon-4D (1-5 stars)")]):
    cmn = np.array(pc[(ds, "RRB")]["cm_row_norm"])
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=8,
                   color="white" if cmn[i, j] > 55 else "black")
    lab = names if ds == "sst5" else ["1", "2", "3", "4", "5"]
    a.set_xticks(range(5)); a.set_xticklabels(lab, fontsize=8)
    a.set_yticks(range(5)); a.set_yticklabels(lab, fontsize=8)
    a.set_xlabel("Predicted class", fontsize=8); a.set_ylabel("True class", fontsize=8)
    a.set_title(title + ", RRB head, row %", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "confusion.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "confusion.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 4. Leakage per domain ----------
lk = json.load(open(os.path.join(RES, "leak.json")))
ls = json.load(open(os.path.join(RES, "leak_stats.json")))
lrows = []
for dom in doms:
    L = lk[dom]
    lrows.append(dict(domain=dom,
                      clean_own=round(L["clean_full"] * 100, 1),
                      rand_own=round(L["rand_own"] * 100, 1),
                      randdd_own=round(L["randdd_own"] * 100, 1),
                      inj10=round(L["inj10_full"] * 100, 1), inj50=round(L["inj50_full"] * 100, 1),
                      clean_unseen=round(L["clean_unseen"] * 100, 1),
                      rand_unseen=round(L["rand_unseen"] * 100, 1),
                      randdd_unseen=round(L["randdd_unseen"] * 100, 1),
                      p_rand=L["rand_vs_clean_unseen"]["p"], p_randdd=L["randdd_vs_clean_unseen"]["p"],
                      prod_overlap_rand=round(ls[f"rand_{dom}"]["test_product_in_train"] * 100, 1),
                      dup_rand=round(ls[f"rand_{dom}"]["test_dup_in_train"] * 100, 2),
                      n_unseen=L["n_unseen"]))
report["leak_per_domain"] = lrows

# ---------- 5. Extra in-domain metrics (accuracy, MCC, MAE) ----------
s = pd.read_csv(os.path.join(RES, "summary.csv"))
s = s[s.tag == "E1"]
keep = s[["train", "model", "method", "d", "lam", "acc_mean", "mcc_mean", "mae_mean", "qwk_mean"]].copy()
for c in ["acc_mean", "mcc_mean", "qwk_mean"]:
    keep[c] = (keep[c] * 100).round(1)
keep["mae_mean"] = keep["mae_mean"].round(3)
report["e1_extra_metrics"] = keep.to_dict(orient="records")

json.dump(report, open(os.path.join(OUT, "extra_numbers.json"), "w"), indent=1, default=str)
print(json.dumps({k: report[k] for k in ["amazon_stats", "transfer_ood_wins_bn_vs_ft",
                  "transfer_ood_wins_rrb2_vs_ft", "transfer_ood_wins_rrb05_vs_ft",
                  "transfer_by_source_ood_mean", "transfer_by_target_ood_mean", "leak_per_domain"]},
                 indent=1, default=str))
for k, v in pc.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "cm_row_norm"})
print(keep.to_string())
