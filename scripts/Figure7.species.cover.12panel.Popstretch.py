"""Plot mean species cover with ±1 SE. Run with Python or pass a CSV path."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_CSV = Path("/workspaces/glcyn.species.analysis/data/species.cover.site.csv")
OUTPUT = "Figure7_Species_Ageclass_11Panel.png"
DPI = 600
COTTONWOOD_WIDTH = 1.5
MEAN_COLUMNS = ["TAMRAM", "POPFRE", "SALEXI", "BACSALN", "BACSALF"]

# Insertion order sets the order of the panels, going across each row.
TITLES = {
    "BROTEC": ("Bromus tectorum", "cheatgrass"),
    "BRORUB": ("Bromus rubens", "compact brome"),
    "POLMON": ("Polypogon monspeliensis", "bearded rabbitsfoot grass"),
    "SACRAV": ("Saccharum ravennae", "ravenna grass"),
    "SALTRA": ("Salsola tragus", "tumbleweed"),
    "BACSALF": ("Baccharis salicifolia", "seepwillow"),
    "BACSALN": ("Baccharis salicina", "willow baccharis"),
    "SALEXI": ("Salix exigua", "coyote willow"),
    "TAMRAM": ("Tamarix ramosissima", "tamarisk"),
    "SALGOO": ("Salix gooddingii", "Goodding's willow"),
    "POPFRE": ("Populus fremontii", "Fremont cottonwood"),
}

SIG = {
    "BROTEC": {1:"a", 2:"b", 4:"b", 6:"c", 12:"bc", 25:"c", 40:"bc", 50:"bc"},
    "BRORUB": {1:"a", 4:"bc", 6:"ab", 25:"c", 40:"c", 50:"c"},
    "POLMON": {1:"a", 2:"ab", 4:"ab", 6:"bc", 12:"c", 25:"c", 40:"c", 50:"c"},
    "SALTRA": {1:"a", 2:"a", 4:"b", 6:"bc", 12:"bc", 25:"c", 40:"c", 50:"c"},
    "SALEXI": {1:"a", 2:"ab", 4:"bc", 6:"bc", 12:"bc", 25:"c"},
    "TAMRAM": {1:"a", 2:"a", 4:"ab", 12:"c", 25:"bc"},
    "POPFRE": {1:"a", 2:"a", 25:"b", 40:"b", 50:"b"},
}
BELOW = {"BROTEC": {1}, "BRORUB": {6}, "POLMON": {2, 6},
         "SALEXI": {2, 6, 12, 25}, "TAMRAM": {2}, "POPFRE": {2}}
OFFSETS = {
    ("BROTEC", 2): (-4, 0), ("BROTEC", 4): (-3, 0),
    ("BRORUB", 1): (-3, 0), ("BRORUB", 4): (1, 2),
    ("POLMON", 2): (-3, 0), ("POLMON", 4): (2, 0),
    ("SALTRA", 1): (-4, 2), ("SALTRA", 2): (3, 0),
    ("SALTRA", 4): (0, 2), ("SALTRA", 6): (3, 0),
    ("SALEXI", 1): (-3, 1), ("SALEXI", 4): (0, 5),
    ("SALEXI", 6): (3, -3), ("TAMRAM", 1): (-3, 0),
    ("TAMRAM", 4): (0, 3), ("POPFRE", 1): (-2, 0),
}


def main(path):
    df = pd.read_csv(path)
    df["ageclassn"] = pd.to_numeric(df["ageclassn"])
    # Include reed only in the original automatic y-limit calculation if available.
    columns = list(TITLES)
    if "PHRAUS" in df:
        columns.append("PHRAUS")
    grouped = df.groupby("ageclassn", sort=True)[columns]
    means = grouped.mean()
    errors = grouped.std() / np.sqrt(grouped.count())
    csv_out = "species_mean_cover_by_ageclassn.csv"
    means[MEAN_COLUMNS].to_csv(csv_out)
    print(f"Saved CSV to {Path(csv_out).resolve()}")

    x = means.index.to_numpy()
    ticks = [">50" if age == 50 else f"{age:g}" for age in x]
    plt.close("all")
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 11), sharex=True, sharey=True)
    axes[3, 2].remove()
    panels = dict(zip(TITLES, axes.flat))
    low = min(-4, (means - errors.fillna(0)).min().min() - 4)
    high = max(31, (means + errors.fillna(0)).max().max() + 2)
    axes[0, 0].set_ylim(low, high)
    axes[0, 0].set_yticks(np.arange(0, high + 0.01, 10))

    for code, ax in panels.items():
        scientific, common = TITLES[code]
        ax.errorbar(x, means[code], yerr=errors[code], color="black",
                    linewidth=1.5, marker="o", markersize=5, capsize=0)
        scientific_fmt = scientific.replace(" ", r"\ ")
        ax.set_title(rf"$\mathit{{{scientific_fmt}}}$" + "\n" + common,
                     fontsize=13, fontweight="bold", pad=6)
        ax.set_xticks(x, labels=ticks)
        ax.tick_params(axis="both", labelsize=12)
        for tick in ax.get_xticklabels():
            if tick.get_text() == "1":
                tick.set_ha("right")

        for age, text in SIG.get(code, {}).items():
            if age not in means.index or pd.isna(means.at[age, code]):
                continue
            below = age in BELOW.get(code, set())
            sign = -1 if below else 1
            se = errors.at[age, code]
            edge = means.at[age, code] + sign * (0 if pd.isna(se) else se)
            dx, dy = OFFSETS.get((code, age), (0, 0))
            ax.annotate(text, (age, edge), xytext=(dx, sign * 4 + dy),
                        textcoords="offset points", ha="center",
                        va="top" if below else "bottom", fontsize=8, fontweight="bold")

    for ax in axes[:, 0]:
        ax.set_ylabel("Cover (%)", fontsize=16)
    for ax in axes[-1, :2]:
        ax.set_xlabel("Landscape age (years)", fontsize=16)

    fig.tight_layout(h_pad=2.0, w_pad=1.5)
    # Center across the last two columns, including the gap between them.
    cottonwood = panels["POPFRE"]
    pos = cottonwood.get_position()
    width = COTTONWOOD_WIDTH * pos.width
    right_edge = axes[2, 2].get_position().x1
    center = (pos.x0 + right_edge) / 2
    cottonwood.set_position([center - width / 2, pos.y0, width, pos.height])

    fig.savefig(OUTPUT, dpi=DPI, bbox_inches="tight")
    print(f"Saved figure to {Path(OUTPUT).resolve()}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    main(parser.parse_args().csv)
