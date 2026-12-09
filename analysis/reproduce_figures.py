#!/usr/bin/env python3
"""Reproduce the four main manuscript figures and numerical summaries from Figshare supporting records.

Reads `scRL3-supporting-records.zip` (Figshare doi:10.6084/m9.figshare.35203708) either from a
local archive (`--records-zip`) or by downloading it from the Figshare API, verifies the core
record files, exports `reproduced_summary.json`, and renders the four 178 mm main figures.

Example
-------
    python analysis/reproduce_figures.py --records-zip scRL3-supporting-records.zip --output-dir reproduced_figures
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

FIGSHARE_ARTICLE_ID = 35203708
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
ARCHIVE_FILENAME = "scRL3-supporting-records.zip"

REQUIRED_MEMBERS = (
    "results/protocol/confirmation/analysis.json",
    "results/prep/analysis.json",
    "results/prep/E18/analysis.json",
    "results/prep/E26/analysis.json",
    "results/prep/e10.json",
    "results/prep/e10_full.json",
)

DATASET_LABELS = {
    "invivo": "In vivo\n(LARRY)",
    "cytokine": "Cytokine\n(LARRY)",
    "ctm_lsk": "CellTag\nLSK",
    "ctm_iep": "CellTag\niEP",
    "crest": "CREST",
    "cordblood": "Cord\nblood",
}
TIER1_ORDER = ("invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood")
FULLSIZE_CELLS = {
    "cordblood": 24_885,
    "crest": 47_893,
    "ctm_lsk": 61_695,
    "cytokine": 65_075,
    "invivo": 182_173,
    "ctm_iep": 226_614,
}


def download_figshare_archive(dest_path: Path) -> Path:
    """Download `scRL3-supporting-records.zip` from Figshare article 35203708."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(FIGSHARE_API_URL, headers={"User-Agent": "fateweight-reproduce/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files = meta.get("files", [])
    match = next((f for f in files if f.get("name") == ARCHIVE_FILENAME), None)
    if match is None:
        raise RuntimeError(
            f"Could not find {ARCHIVE_FILENAME!r} in Figshare article {FIGSHARE_ARTICLE_ID}. "
            "If the deposit is still private prior to publication, pass --records-zip <local-path>."
        )
    dl_url = match["download_url"]
    print(f"Downloading {ARCHIVE_FILENAME} from {dl_url} ...", flush=True)
    urllib.request.urlretrieve(dl_url, dest_path)
    return dest_path


def load_records(zip_path: Path) -> dict[str, Any]:
    """Read required JSON records from `scRL3-supporting-records.zip`."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Supporting records archive not found: {zip_path}")
    out: dict[str, Any] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        missing = [m for m in REQUIRED_MEMBERS if m not in names]
        if missing:
            raise KeyError(f"Archive {zip_path} is missing expected record(s): {missing}")
        for member in REQUIRED_MEMBERS:
            out[member] = json.loads(zf.read(member).decode("utf-8"))
    return out


def extract_summary(records: dict[str, Any]) -> dict[str, Any]:
    """Extract all headline numbers plotted across Figures 1-4 into a clean dictionary."""
    conf = records["results/protocol/confirmation/analysis.json"]
    prep = records["results/prep/analysis.json"]["analyses"]
    e18 = records["results/prep/E18/analysis.json"]["settings"]["nominal"]["common_fates"]["datasets"]
    e26 = records["results/prep/E26/analysis.json"]["settings"]["nominal"]["common_fates"]["datasets"]
    e10 = records["results/prep/e10.json"]
    e10_full = records["results/prep/e10_full.json"]

    fullsize = {}
    for ds, rec in {**e18, **e26}.items():
        fullsize[ds] = {
            "cells": FULLSIZE_CELLS.get(ds),
            "e_S": float(rec["e_S"]["value"]),
            "q": float(rec["q"]["value"]),
        }

    per_ds_locked = {}
    for ds in TIER1_ORDER:
        d = conf["datasets"][ds]["A"]
        per_ds_locked[ds] = {
            "guard_holds": bool(d["guard"]["holds"]),
            "C_GA": float(d["means"]["GA"]["C"]),
            "C_GA_w": float(d["means"]["GA-w"]["C"]),
            "C_twin": float(d["means"]["twin"]["C"]),
            "e_S": float(d["GA-w"]["e_S"]["value"]),
            "q": float(d["GA-w"]["q"]["value"]),
            "skill_loss": float(d["GA-w"]["loss"]["value"]),
            "skill_loss_ci95": [float(x) for x in d["GA-w"]["loss"]["ci95"]],
        }

    return {
        "locked_across_design_A": {
            "counted_datasets": conf["across_design_A"]["datasets"],
            "S": conf["across_design_A"]["S"],
            "P": conf["across_design_A"]["P"],
            "K": conf["across_design_A"]["K"],
            "output_rescaling_S": conf["correction_of_the_output"]["rules"]["S"],
        },
        "per_dataset_locked": per_ds_locked,
        "fullsize_snapshots": fullsize,
        "mechanism_ablation_exact": {
            "all_three": prep["E1|GA"]["across"]["S"],
            "transitions_only": prep["E9_walk|GA"]["across"]["S"],
            "pca_only": prep["E9_pca|GA"]["across"]["S"],
            "lists_only": prep["E9_lists|GA"]["across"]["S"],
            "pca_and_lists_only": prep["E12_pca_lists|GA"]["across"]["S"],
        },
        "cellrank2_exact": {
            "CR_CK": prep["E1|CR-CK"]["across"],
            "CR_PT": prep["E1|CR-PT"]["across"],
        },
        "robustness_exact": {
            "weight_0.5x": prep["E2_0.5|GA"]["across"]["S"],
            "weight_0.75x": prep["E2_0.75|GA"]["across"]["S"],
            "weight_1.0x": prep["E1|GA"]["across"]["S"],
            "weight_1.25x": prep["E2_1.25|GA"]["across"]["S"],
            "weight_1.5x": prep["E2_1.5|GA"]["across"]["S"],
            "purity_90pct": prep["E4_0.9|GA"]["across"]["S"],
            "purity_80pct": prep["E4_0.8|GA"]["across"]["S"],
        },
        "clonal_calibration": {
            "ctm_iep_reprogramming": {
                "full_bias": float(e10_full["ctm_iep"]["bias_by_fate"]["reprogramming"]),
                "unweighted_bias": float(e10["ctm_iep"]["reprogramming"]["GA"]["bias_by_fate"]["reprogramming"]),
                "weighted_bias": float(e10["ctm_iep"]["reprogramming"]["GA-w"]["bias_by_fate"]["reprogramming"]),
                "full_skill": float(e10_full["ctm_iep"]["skill"]),
                "unweighted_skill": float(e10["ctm_iep"]["reprogramming"]["skill"]["GA"]),
                "weighted_skill": float(e10["ctm_iep"]["reprogramming"]["skill"]["GA-w"]),
            },
            "cordblood_mast": {
                "full_bias": float(e10_full["cordblood"]["bias_by_fate"]["Mast cell"]),
                "unweighted_bias": float(e10["cordblood"]["Mast cell"]["GA"]["bias_by_fate"]["Mast cell"]),
                "weighted_bias": float(e10["cordblood"]["Mast cell"]["GA-w"]["bias_by_fate"]["Mast cell"]),
                "full_skill": float(e10_full["cordblood"]["skill"]),
                "unweighted_skill": float(e10["cordblood"]["Mast cell"]["skill"]["GA"]),
                "weighted_skill": float(e10["cordblood"]["Mast cell"]["skill"]["GA-w"]),
            },
        },
    }


def _save_fig(fig: Any, out_dir: Path, stem: str, formats: list[str]) -> list[Path]:
    paths: list[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        kwargs = {"dpi": 350, "bbox_inches": "tight", "facecolor": "white"} if fmt == "png" else {"bbox_inches": "tight"}
        fig.savefig(p, **kwargs)
        paths.append(p)
    return paths


def render_figures(summary: dict[str, Any], out_dir: Path, formats: list[str], which: set[int]) -> list[Path]:
    """Render the four 178 mm main figures using matplotlib with white background and teal-led theme."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    teal = "#00798C"
    teal_light = "#66B2BD"
    slate = "#4D4D4D"
    coral = "#C44536"
    grey = "#9E9E9E"
    width_in = 178.0 / 25.4  # 178 mm double-column Bioinformatics figure width
    written: list[Path] = []

    # Figure 1: Method pipeline & synthetic recovery summary
    if 1 in which:
        fig, axes = plt.subplots(1, 3, figsize=(width_in, 2.7))
        # (a) Weighting map
        fs = np.linspace(0.1, 1.0, 100)
        axes[0].plot(fs, 1.0 / fs, color=teal, lw=2.0)
        axes[0].scatter([0.2, 0.5, 1.0], [5.0, 2.0, 1.0], color=coral, zorder=4)
        axes[0].set_xlabel("Inclusion fraction $f$")
        axes[0].set_ylabel("Design weight $m = 1/f$")
        axes[0].set_title("a  Inverse-probability weights", loc="left")

        # (b) Where weights enter (summary from mechanism ablation)
        mech = summary["mechanism_ablation_exact"]
        labels_b = ["All three\n(fateweight)", "Transitions\nonly", "PCA +\nlists only", "Output\nrescaled"]
        vals_b = [
            mech["all_three"]["mean"] * 100.0,
            mech["transitions_only"]["mean"] * 100.0,
            mech["pca_and_lists_only"]["mean"] * 100.0,
            summary["locked_across_design_A"]["output_rescaling_S"]["mean"] * 100.0,
        ]
        colors_b = [teal, teal_light, grey, coral]
        axes[1].bar(range(len(labels_b)), vals_b, color=colors_b, width=0.6)
        axes[1].axhline(100.0, color=slate, ls="--", lw=1.0)
        axes[1].set_xticks(range(len(labels_b)), labels_b)
        axes[1].set_ylabel("Residual shift $e_S$ (%)")
        axes[1].set_title("b  Where weights must enter", loc="left")

        # (c) Locked recovery headline vs uniform baseline
        ax_c = axes[2]
        lk = summary["locked_across_design_A"]
        bars_c = [100.0, lk["S"]["mean"] * 100.0, lk["P"]["mean"] * 100.0]
        errs_c = [0.0, (lk["S"]["upper"] - lk["S"]["mean"]) * 100.0, (lk["P"]["upper"] - lk["P"]["mean"]) * 100.0]
        ax_c.bar([0, 1, 2], bars_c, yerr=errs_c, capsize=3, color=[grey, teal, teal_light], width=0.55)
        ax_c.set_xticks([0, 1, 2], ["Unweighted\n(reference)", "Residual\nshift $e_S$", "Noise\ncost $q$"])
        ax_c.set_ylabel("Percentage (%)")
        ax_c.set_title("c  Recovery vs uniform baseline", loc="left")

        fig.tight_layout()
        written.extend(_save_fig(fig, out_dir, "Fig1_method", formats))
        plt.close(fig)

    # Figure 2: Recovery on real data & full-size snapshots
    if 2 in which:
        fig, axes = plt.subplots(1, 3, figsize=(width_in, 2.9))
        pd_lk = summary["per_dataset_locked"]
        x = np.arange(len(TIER1_ORDER))
        w_bar = 0.26
        axes[0].bar(x - w_bar, [np.sqrt(max(pd_lk[d]["C_GA"], 0.0)) for d in TIER1_ORDER], w_bar, label="Unweighted", color=grey)
        axes[0].bar(x, [np.sqrt(max(pd_lk[d]["C_GA_w"], 0.0)) for d in TIER1_ORDER], w_bar, label="fateweight", color=teal)
        axes[0].bar(x + w_bar, [np.sqrt(max(pd_lk[d]["C_twin"], 0.0)) for d in TIER1_ORDER], w_bar, label="Uniform", color=slate)
        axes[0].set_xticks(x, [DATASET_LABELS[d] for d in TIER1_ORDER])
        axes[0].set_ylabel("RMS shift $\\sqrt{C}$")
        axes[0].set_title("a  Shift per cohort (12k)", loc="left")
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)

        lk = summary["locked_across_design_A"]
        axes[1].errorbar([0], [lk["S"]["mean"]], yerr=[[0.0], [lk["S"]["upper"] - lk["S"]["mean"]]], fmt="o", color=teal, capsize=4, label="Residual shift $e_S$")
        axes[1].errorbar([1], [lk["P"]["mean"]], yerr=[[0.0], [lk["P"]["upper"] - lk["P"]["mean"]]], fmt="s", color=slate, capsize=4, label="Noise cost $q$")
        axes[1].axhline(0.25, color=teal, ls=":", lw=1.0)
        axes[1].axhline(1.0, color=coral, ls="--", lw=1.0)
        axes[1].set_xticks([0, 1], ["Residual shift $e_S$", "Noise cost $q$"])
        axes[1].set_xlim(-0.5, 1.5)
        axes[1].set_ylabel("Ratio (point + 95% UL)")
        axes[1].set_title("b  Locked across-cohort summary", loc="left")

        fs_data = summary["fullsize_snapshots"]
        fs_order = [d for d in sorted(fs_data, key=lambda k: fs_data[k]["cells"] or 0)]
        xf = np.arange(len(fs_order))
        axes[2].bar(xf - 0.18, [fs_data[d]["e_S"] for d in fs_order], 0.35, color=teal, label="$e_S$")
        axes[2].bar(xf + 0.18, [fs_data[d]["q"] for d in fs_order], 0.35, color=teal_light, label="$q$")
        axes[2].set_xticks(xf, [f"{d}\n({(fs_data[d]['cells'] or 0) // 1000}k)" for d in fs_order], fontsize=7.5)
        axes[2].set_ylabel("Ratio")
        axes[2].set_title("c  Full-size snapshots (AMG)", loc="left")
        axes[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

        fig.tight_layout()
        written.extend(_save_fig(fig, out_dir, "Fig2_recovery", formats))
        plt.close(fig)

    # Figure 3: Mechanism, CellRank 2 kernels, and robustness
    if 3 in which:
        fig, axes = plt.subplots(1, 3, figsize=(width_in, 2.9))
        mech = summary["mechanism_ablation_exact"]
        m_keys = ["all_three", "transitions_only", "pca_only", "lists_only", "pca_and_lists_only"]
        m_lbls = ["All three", "Walk\nonly", "PCA\nonly", "Lists\nonly", "PCA +\nlists"]
        axes[0].bar(range(len(m_keys)), [mech[k]["mean"] for k in m_keys], color=[teal, teal_light, grey, grey, slate], width=0.6)
        axes[0].axhline(1.0, color=coral, ls="--", lw=1.0)
        axes[0].set_xticks(range(len(m_keys)), m_lbls, fontsize=8.0)
        axes[0].set_ylabel("Residual shift $e_S$")
        axes[0].set_title("a  Component ablation", loc="left")

        cr = summary["cellrank2_exact"]
        axes[1].bar(
            [0, 1, 2],
            [mech["all_three"]["mean"], cr["CR_CK"]["S"]["mean"], cr["CR_PT"]["S"]["mean"]],
            color=[teal, teal_light, slate],
            width=0.55,
        )
        axes[1].axhline(0.25, color=coral, ls=":", lw=1.0)
        axes[1].set_xticks([0, 1, 2], ["fateweight\n(GA)", "CellRank 2\nConnectivity", "CellRank 2\nPseudotime"])
        axes[1].set_ylabel("Residual shift $e_S$")
        axes[1].set_title("b  CellRank 2 weighted kernels", loc="left")

        rob = summary["robustness_exact"]
        r_keys = ["weight_0.5x", "weight_0.75x", "weight_1.0x", "weight_1.25x", "weight_1.5x", "purity_90pct", "purity_80pct"]
        r_lbls = ["0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "90%\npur.", "80%\npur."]
        axes[2].bar(range(len(r_keys)), [rob[k]["mean"] for k in r_keys], color=[teal_light, teal_light, teal, teal_light, teal_light, slate, slate], width=0.6)
        axes[2].axhline(0.25, color=coral, ls=":", lw=1.0)
        axes[2].set_xticks(range(len(r_keys)), r_lbls, fontsize=7.5)
        axes[2].set_ylabel("Residual shift $e_S$")
        axes[2].set_title("c  Weight error & sort purity", loc="left")

        fig.tight_layout()
        written.extend(_save_fig(fig, out_dir, "Fig3_mechanism_robustness", formats))
        plt.close(fig)

    # Figure 4: Clonal calibration and skill change
    if 4 in which:
        fig, axes = plt.subplots(1, 2, figsize=(width_in, 2.9))
        cal = summary["clonal_calibration"]
        x4 = np.array([0, 1])
        wb = 0.25
        axes[0].bar(x4 - wb, [cal["ctm_iep_reprogramming"]["unweighted_bias"], cal["cordblood_mast"]["unweighted_bias"]], wb, color=grey, label="Unweighted (thinned)")
        axes[0].bar(x4, [cal["ctm_iep_reprogramming"]["weighted_bias"], cal["cordblood_mast"]["weighted_bias"]], wb, color=teal, label="fateweight (thinned)")
        axes[0].bar(x4 + wb, [cal["ctm_iep_reprogramming"]["full_bias"], cal["cordblood_mast"]["full_bias"]], wb, color=slate, label="Unthinned reference")
        axes[0].axhline(0.0, color="black", lw=0.8)
        axes[0].set_xticks(x4, ["iEP\n(reprogramming)", "Cord blood\n(mast cell)"])
        axes[0].set_ylabel("Estimated minus observed share")
        axes[0].set_title("a  Clonal calibration follows unthinned graph", loc="left")
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

        pd_lk = summary["per_dataset_locked"]
        counted = summary["locked_across_design_A"]["counted_datasets"]
        xs = np.arange(len(counted))
        losses = [pd_lk[d]["skill_loss"] for d in counted]
        yerr_lo = [pd_lk[d]["skill_loss"] - pd_lk[d]["skill_loss_ci95"][0] for d in counted]
        yerr_hi = [pd_lk[d]["skill_loss_ci95"][1] - pd_lk[d]["skill_loss"] for d in counted]
        axes[1].errorbar(xs, losses, yerr=[yerr_lo, yerr_hi], fmt="o", color=teal, capsize=3)
        axes[1].axhline(0.0, color="black", lw=0.8)
        axes[1].axhline(0.02, color=coral, ls="--", lw=1.0, label="Margin (0.020)")
        axes[1].set_xticks(xs, [DATASET_LABELS[d] for d in counted])
        axes[1].set_ylabel("Skill loss (unweighted minus fateweight)")
        axes[1].set_title("b  Clonal skill change per cohort", loc="left")
        axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))

        fig.tight_layout()
        written.extend(_save_fig(fig, out_dir, "Fig4_clonal_effect", formats))
        plt.close(fig)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce the four main manuscript figures and summaries from Figshare supporting records."
    )
    parser.add_argument(
        "--records-zip",
        type=Path,
        default=None,
        help="Path to local scRL3-supporting-records.zip (downloads from Figshare doi:10.6084/m9.figshare.35203708 if omitted).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reproduced_figures"),
        help="Output directory for figures and reproduced_summary.json (default: reproduced_figures).",
    )
    parser.add_argument(
        "--format",
        default="pdf,png",
        help="Comma-separated output image formats (default: pdf,png).",
    )
    parser.add_argument(
        "--figures",
        default="1,2,3,4",
        help="Comma-separated subset of main figures to render (default: 1,2,3,4).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify the supporting-records archive and write reproduced_summary.json without rendering plots.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = args.records_zip
    if zip_path is None:
        zip_path = args.output_dir / ARCHIVE_FILENAME
        if not zip_path.exists():
            download_figshare_archive(zip_path)

    records = load_records(zip_path)
    summary = extract_summary(records)

    summary_path = args.output_dir / "reproduced_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lk = summary["locked_across_design_A"]
    print(
        f"Verified {len(REQUIRED_MEMBERS)} supporting records from {zip_path.name}: "
        f"locked e_S={lk['S']['mean']:.3f} (UL {lk['S']['upper']:.3f}), "
        f"q={lk['P']['mean']:.3f} (UL {lk['P']['upper']:.3f}), "
        f"K_UL={lk['K']['upper']:.3f}, output_rescaling={lk['output_rescaling_S']['mean']:.2f}"
    )

    if args.verify_only:
        print(f"Wrote summary JSON to {summary_path}")
        return 0

    formats = [f.strip().lower() for f in args.format.split(",") if f.strip()]
    which = {int(x.strip()) for x in args.figures.split(",") if x.strip()}
    written = render_figures(summary, args.output_dir, formats, which)
    print(f"Wrote {len(written)} figure file(s) and {summary_path} to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
