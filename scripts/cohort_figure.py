"""Build manuscript Fig 1 from the PIC source tables and the notebook 02 cohort."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sensitivity import linked_vitals
from plos_tiff import save_plos_tiff


def make_figure(directory, cohort_csv, output):
    admissions = pd.read_csv(directory / "ADMISSIONS.csv")
    stays = pd.read_csv(directory / "ICUSTAYS.csv")
    cohort = pd.read_csv(cohort_csv).merge(stays[["ICUSTAY_ID", "INTIME"]],
                                           validate="one_to_one")
    records = linked_vitals(directory, stays)
    assert set(records.ICUSTAY_ID) == set(cohort.ICUSTAY_ID)
    with (directory / "SURGERY_VITAL_SIGNS.csv").open() as source:
        raw_count = sum(1 for line in source) - 1
    index_stays = cohort.sort_values(["SUBJECT_ID", "HADM_ID", "INTIME"]).drop_duplicates(
        ["SUBJECT_ID", "HADM_ID"])
    deaths = index_stays.HOSPITAL_EXPIRE_FLAG
    _, mortality_test = train_test_split(np.arange(len(deaths)), test_size=0.2,
                                         random_state=42, stratify=deaths)
    prolonged = cohort.LOS.gt(3)
    grouped = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    _, los_test = next(grouped.split(cohort, prolonged, groups=cohort.SUBJECT_ID))

    ink, border = "#162e3b", "#4c6573"
    fig, ax = plt.subplots(figsize=(7.5, 5.3))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, width, height, title, lines):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.005",
                                    mutation_scale=1, facecolor="#f4f7f8", edgecolor=border))
        center = x + width / 2
        ax.text(center, y + height - 0.035, title, ha="center", va="center",
                fontsize=12, color=ink, weight="bold")
        for i, line in enumerate(lines):
            ax.text(center, y + height - 0.082 - i * 0.038, line, ha="center",
                    va="center", fontsize=9.8, color=ink)

    def arrow(x, y, bottom):
        ax.annotate("", (x, bottom), (x, y),
                    arrowprops={"arrowstyle": "->", "color": border, "lw": 1})

    box(.04, .846, .92, .135, "Source cohort", [
        f"{len(admissions):,} hospital admissions, {len(stays):,} ICU stays, "
        f"{admissions.HOSPITAL_EXPIRE_FLAG.sum():,} in-hospital deaths"])
    arrow(.5, .84, .79)
    box(.04, .608, .92, .177, "Intraoperative monitoring", [
        f"{raw_count:,} surgical vital-sign records linked by patient, admission and time",
        "Eligible window: six hours before ICU entry through ICU entry"])
    arrow(.5, .60, .555)
    box(.04, .37, .92, .18, "Eligible cohort", [
        f"{len(records):,} distinct measurements assigned to the nearest eligible ICU entry",
        f"{len(cohort):,} stays from {cohort.SUBJECT_ID.nunique():,} patients "
        f"and {cohort.HADM_ID.nunique():,} hospital admissions"])
    ax.plot([.5, .5], [.364, .325], color=border, lw=1)
    ax.plot([.25, .75], [.325, .325], color=border, lw=1)
    for x in [.25, .75]:
        arrow(x, .325, .277)
    box(.012, .023, .475, .245, "In-hospital mortality", [
        "First eligible ICU stay per admission",
        f"{len(deaths):,} admissions, {int(deaths.sum())} deaths ({deaths.mean():.2%})",
        f"Test: {int(deaths.iloc[mortality_test].sum())} deaths in {len(mortality_test):,} admissions"])
    box(.513, .023, .475, .245, "Prolonged ICU stay", [
        "All eligible stays, ICU stay >3 days",
        f"{prolonged.sum():,} of {len(cohort):,} stays ({prolonged.mean():.2%})",
        f"Test: {prolonged.iloc[los_test].sum()} events in {len(los_test):,} stays"])
    fig.savefig(output, metadata={"CreationDate": None})
    save_plos_tiff(fig, Path(output).with_suffix(".tif"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pic_directory", type=Path
    parser.add_argument("cohort_csv", type=Path)
    parser.add_argument("output_pdf", type=Path)
    args = parser.parse_args()
    make_figure(args.pic_directory, args.cohort_csv, args.output_pdf)
