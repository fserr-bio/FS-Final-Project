#!/usr/bin/env python3
"""
T2D vs CAD overlap diagram from GWAS summary statistics.

Produces one figure with three panels:
  A. Venn-style diagram of genome-wide significant LOCI (T2D-only / shared / CAD-only)
  B. Z-score scatter (T2D vs CAD) across harmonized variants, significant hits highlighted
  C. Per-chromosome count of T2D, CAD and shared loci

Dependencies: pandas, numpy, matplotlib   (no matplotlib-venn needed)

Usage:
  python t2d_cad_overlap.py --t2d diagram.tsv.gz --cad cardiogram.tsv.gz
  python t2d_cad_overlap.py --demo          # run on simulated data to test the pipeline

Edit COLUMNS below to match your files' headers.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ----------------------------------------------------------------------------
# The keys here are standard names, and I changed the values to match the column names in my files.
# There should be a window around each defined locus, specified by WINDOW_KB
# ----------------------------------------------------------------------------
COLUMNS = {
    "t2d": dict(chr="Chromsome", pos="Position", a1="EffectAllele",
                a2="NonEffectAllele", beta="Beta", se="SE", p="PvalAssociation"),
    "cad": dict(chr="CHR", pos="BP", a1="Allele1",
                a2="Allele2", beta="Effect", se="StdErr", p="P-value"),
}
P_THRESH = 5e-8
WINDOW_KB = 500    
EXCLUDE_MHC = True       
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
ALLELE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


# ----------------------------------------------------------------------------
# Data is loaded from the Final Project_Data folder in which I uploaded the files. They are specified as .gz or .gzip files
# ----------------------------------------------------------------------------
def load_sumstats(path, cols):
    # Both inputs are tab-separated. Read only fields used below; delimiter
    # inference with the Python parser was prohibitively memory intensive.
    df = pd.read_csv(path, sep="\t", usecols=list(cols.values()))
    df.rename(columns={v: k for k, v in cols.items()}, inplace=True)
    df["chr"] = df["chr"].astype(str).str.replace("chr", "", regex=False)
    df = df[df["chr"].isin([str(i) for i in range(1, 23)])]
    df["chr"] = df["chr"].astype("int8")
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df = df.dropna(subset=["pos"])
    df["pos"] = df["pos"].astype("int32")
    # Four canonical bases fit in uint8 and avoid large Python string columns.
    df["a1"] = df["a1"].astype("string").str.upper().map(ALLELE_CODE)
    df["a2"] = df["a2"].astype("string").str.upper().map(ALLELE_CODE)
    for c in ("beta", "se", "p"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["beta", "se", "p"])
    df = df.dropna(subset=["a1", "a2"])
    df["a1"] = df["a1"].astype("uint8")
    df["a2"] = df["a2"].astype("uint8")
    df = df[(df["se"] > 0) & (df["p"] > 0)]
    return df.drop_duplicates(["chr", "pos"]).reset_index(drop=True)

# ----------------------------------------------------------------------------
# Harmonizaiton starardizes alleles to each other and drops unused SNPs so the data can be merged without bias.
# ----------------------------------------------------------------------------

def harmonize(t2d, cad):
    m = t2d.merge(cad, on=["chr", "pos"], suffixes=("_t2d", "_cad"))
    # Drop strand-ambiguous (A/T, C/G) SNPs
    # With A=0, C=1, G=2, T=3, complementary pairs sum to 3.
    amb = (m["a1_t2d"] + m["a2_t2d"]) == 3
    m = m[~amb].copy()

    same = (m["a1_t2d"] == m["a1_cad"]) & (m["a2_t2d"] == m["a2_cad"])
    swap = (m["a1_t2d"] == m["a2_cad"]) & (m["a2_t2d"] == m["a1_cad"])
    # Strand flip cases
    c1 = 3 - m["a1_cad"]
    c2 = 3 - m["a2_cad"]
    same_f = (m["a1_t2d"] == c1) & (m["a2_t2d"] == c2)
    swap_f = (m["a1_t2d"] == c2) & (m["a2_t2d"] == c1)

    keep = same | swap | same_f | swap_f
    m = m[keep].copy()
    flip_sign = (swap | swap_f)[keep]
    m.loc[flip_sign, "beta_cad"] *= -1

    m["z_t2d"] = m["beta_t2d"] / m["se_t2d"]
    m["z_cad"] = m["beta_cad"] / m["se_cad"]
    if EXCLUDE_MHC:
        mhc = (m["chr"] == 6) & m["pos"].between(25_000_000, 34_000_000)
        m = m[~mhc]
    return m.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Defining loci refers to a distance-based method of "greedy" lead-SNP selection, which filters by significance and defines each LD clump to prevent correlated variants.
# ----------------------------------------------------------------------------
def define_loci(df, pcol, window_kb=WINDOW_KB, thresh=P_THRESH):
    sig = df[df[pcol] < thresh].sort_values(pcol)
    leads = []
    w = window_kb * 1000
    for chrom, g in sig.groupby("chr"):
        remaining = g.copy()
        while len(remaining):
            top = remaining.iloc[0]
            leads.append((chrom, int(top["pos"]), top[pcol]))
            remaining = remaining[(remaining["pos"] - top["pos"]).abs() > w]
    return pd.DataFrame(leads, columns=["chr", "pos", "p"])

# ----------------------------------------------------------------------------
# Merges the results from the previous step into combined loci, if it contains a lead SNP from each trait.
# ----------------------------------------------------------------------------

def classify_loci(leads_a, leads_b, window_kb=WINDOW_KB):
    w = window_kb * 1000
    a = leads_a.assign(trait="T2D")
    b = leads_b.assign(trait="CAD")
    allv = pd.concat([a, b]).sort_values(["chr", "pos"]).reset_index(drop=True)
    rows = []
    for chrom, g in allv.groupby("chr"):
        cur = None
        for _, r in g.iterrows():
            if cur is not None and r["pos"] - cur["end"] <= w:
                cur["end"] = r["pos"]
                cur["traits"].add(r["trait"])
            else:
                if cur is not None:
                    rows.append(cur)
                cur = dict(chr=chrom, start=r["pos"], end=r["pos"], traits={r["trait"]})
        if cur is not None:
            rows.append(cur)
    loci = pd.DataFrame(rows)
    loci["class"] = loci["traits"].map(
        lambda s: "shared" if len(s) == 2 else ("T2D only" if "T2D" in s else "CAD only"))
    return loci


# ----------------------------------------------------------------------------
# Creates a venn diagram of loci exclusive to T2D and CAD, and loci shared between them.
# ----------------------------------------------------------------------------
def draw_venn(ax, n_t2d_only, n_shared, n_cad_only):
    c1 = Circle((-0.55, 0), 1.0, alpha=0.45, color="#d95f02", lw=0)
    c2 = Circle((0.55, 0), 1.0, alpha=0.45, color="#1b9e77", lw=0)
    ax.add_patch(c1)
    ax.add_patch(c2)
    ax.text(-1.0, 0, str(n_t2d_only), ha="center", va="center", fontsize=20)
    ax.text(0.0, 0, str(n_shared), ha="center", va="center", fontsize=20, weight="bold")
    ax.text(1.0, 0, str(n_cad_only), ha="center", va="center", fontsize=20)
    ax.text(-0.8, 1.2, "T2D loci", ha="center", fontsize=12, color="#d95f02")
    ax.text(0.8, 1.2, "CAD loci", ha="center", fontsize=12, color="#1b9e77")
    ax.text(0, -1.35, "shared", ha="center", fontsize=11)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"A. Genome-wide significant loci (P<{P_THRESH:g}, ±{WINDOW_KB} kb)",
                 fontsize=10)

# ----------------------------------------------------------------------------
# Creates a scatter plot of the T2D z-score vs. CAD z-score for each locus
# ----------------------------------------------------------------------------
def draw_scatter(ax, m):
    sig_t = m["p_t2d"] < P_THRESH
    sig_c = m["p_cad"] < P_THRESH
    bg = m[~(sig_t | sig_c)]
    if len(bg) > 200_000:
        bg = bg.sample(200_000, random_state=1)
    ax.scatter(bg["z_t2d"], bg["z_cad"], s=1, c="lightgrey", alpha=0.4, rasterized=True)
    ax.scatter(m.loc[sig_t & ~sig_c, "z_t2d"], m.loc[sig_t & ~sig_c, "z_cad"],
               s=10, c="#d95f02", label="T2D sig.")
    ax.scatter(m.loc[sig_c & ~sig_t, "z_t2d"], m.loc[sig_c & ~sig_t, "z_cad"],
               s=10, c="#1b9e77", label="CAD sig.")
    ax.scatter(m.loc[sig_t & sig_c, "z_t2d"], m.loc[sig_t & sig_c, "z_cad"],
               s=18, c="#7570b3", edgecolor="k", lw=0.4, label="both sig.")
    ax.axhline(0, c="k", lw=0.5)
    ax.axvline(0, c="k", lw=0.5)
    r = np.corrcoef(m["z_t2d"], m["z_cad"])[0, 1]
    ax.set_xlabel("T2D Z-score")
    ax.set_ylabel("CAD Z-score (aligned to T2D effect allele)")
    ax.set_title(f"B. Effect concordance (Pearson r of Z = {r:.3f})", fontsize=10)
    ax.legend(frameon=False, fontsize=8, markerscale=1.5)

# ----------------------------------------------------------------------------
# Creates a bar graph of loci present on each chromosome
# ----------------------------------------------------------------------------
def draw_by_chrom(ax, loci):
    ct = pd.crosstab(loci["chr"], loci["class"]).reindex(range(1, 23), fill_value=0)
    for col in ["T2D only", "shared", "CAD only"]:
        if col not in ct:
            ct[col] = 0
    bottom = np.zeros(len(ct))
    for col, color in [("T2D only", "#d95f02"), ("shared", "#7570b3"), ("CAD only", "#1b9e77")]:
        ax.bar(ct.index, ct[col], bottom=bottom, color=color, label=col)
        bottom += ct[col].values
    ax.set_xticks(range(1, 23))
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("Number of loci")
    ax.set_title("C. Loci per chromosome", fontsize=10)
    ax.legend(frameon=False, fontsize=8)


# ----------------------------------------------------------------------------
# Demo data that the algorithm was tested on
# ----------------------------------------------------------------------------
def simulate(n=300_000, seed=0):
    rng = np.random.default_rng(seed)
    chrom = rng.integers(1, 23, n)
    pos = rng.integers(1_000_000, 200_000_000, n)
    a = np.array(list("ACGT"))
    a1 = rng.choice(a, n)
    a2 = np.array([rng.choice([x for x in a if x != y and COMPLEMENT[x] != y]) for y in a1])
    shared = rng.normal(0, 1, n)
    zt = rng.normal(0, 1, n) + 0.35 * shared
    zc = rng.normal(0, 1, n) + 0.35 * shared
    # Plant causal loci: some T2D-only, some CAD-only, some shared
    for i in rng.choice(n, 40, replace=False):
        zt[i] += rng.choice([-1, 1]) * 8
    for i in rng.choice(n, 40, replace=False):
        zc[i] += rng.choice([-1, 1]) * 8
    for i in rng.choice(n, 8, replace=False):
        s = rng.choice([-1, 1])
        zt[i] += s * 8
        zc[i] += s * 8
    from math import erf, sqrt
    pv = lambda z: np.array([max(1 - erf(abs(x) / sqrt(2)), 1e-300) for x in z])
    se = np.full(n, 0.02)
    t = pd.DataFrame(dict(CHROM=chrom, POS=pos, SNP=[f"rs{i}" for i in range(n)],
                          EFFECT_ALLELE=a1, OTHER_ALLELE=a2, BETA=zt * se, SE=se, P=pv(zt)))
    c = pd.DataFrame(dict(chr=chrom, bp_hg19=pos, markername=[f"rs{i}" for i in range(n)],
                          effect_allele=a1, noneffect_allele=a2, beta=zc * se, se_dgc=se,
                          p_dgc=pv(zc)))
    return t, c


# ----------------------------------------------------------------------------
# Outputs the three graphs encoded above and 
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2d")
    ap.add_argument("--cad")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="t2d_cad_overlap.png")
    args = ap.parse_args()

    if args.demo:
        t_raw, c_raw = simulate()
        t_raw.to_csv("demo_t2d.tsv", sep="\t", index=False)
        c_raw.to_csv("demo_cad.tsv", sep="\t", index=False)
        args.t2d, args.cad = "demo_t2d.tsv", "demo_cad.tsv"
    if not (args.t2d and args.cad):
        ap.error("provide --t2d and --cad, or use --demo")

    t2d = load_sumstats(args.t2d, COLUMNS["t2d"])
    cad = load_sumstats(args.cad, COLUMNS["cad"])
    print(f"T2D variants: {len(t2d):,} | CAD variants: {len(cad):,}")

    m = harmonize(t2d, cad)
    print(f"Harmonized variants in common: {len(m):,}")

    leads_t = define_loci(m.rename(columns={"p_t2d": "p"}), "p")
    leads_c = define_loci(m.rename(columns={"p_cad": "p"}), "p")
    loci = classify_loci(leads_t, leads_c)
    counts = loci["class"].value_counts()
    n_t, n_s, n_c = (counts.get(k, 0) for k in ("T2D only", "shared", "CAD only"))
    print(f"Loci -> T2D only: {n_t} | shared: {n_s} | CAD only: {n_c}")
    loci.drop(columns="traits").to_csv("locus_overlap.tsv", sep="\t", index=False)

    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.2])
    draw_venn(fig.add_subplot(gs[0]), n_t, n_s, n_c)
    draw_scatter(fig.add_subplot(gs[1]), m)
    draw_by_chrom(fig.add_subplot(gs[2]), loci)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out} and locus_overlap.tsv")


if __name__ == "__main__":
    main()
