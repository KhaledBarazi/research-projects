"""Two checks on the October 2004 smoking-ban comparison, from province-level rates only.

1. Permutation test. If the ban did nothing, any two of the seven provinces could have been "treated".
   Compare the real contrast with all 21 possible pairs.
2. Tobacco taxes. Several provinces raised cigarette taxes in 2002 and January 2003, inside the window
   used for the pre-ban check. If comparison provinces raised them more, the check cannot pass cleanly.

Tax changes are dollars per carton of 200, provincial share only. Source: Ontario Tobacco Research Unit,
"Tobacco Control Highlights: Ontario and Beyond" (2003).
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TAX_RISE = {"MB": 9.80, "NB": 5.00, "NS": 10.00, "QC": 5.00, "ON": 5.00, "AB": 18.00, "BC": 8.00}
TREATED = ("NB", "MB")


def contrast(change, pair):
    return change[list(pair)].mean() - change.drop(list(pair)).mean()


def permutation(change):
    actual = contrast(change, TREATED)
    every = np.array([contrast(change, p) for p in combinations(change.index, 2)])
    return actual, int((np.abs(every) >= abs(actual) - 1e-9).sum()), len(every)


def main():
    cells = pd.read_csv(Path(__file__).resolve().parent / "cells.csv")
    for period in ("policy", "placebo"):
        change = cells[cells.period == period].set_index("province").delta
        actual, extreme, total = permutation(change)
        print(f"{period}: contrast {actual:+.3f} points, {extreme} of {total} pairs at least as large, p = {extreme / total:.3f}")
    placebo = cells[cells.period == "placebo"].set_index("province").delta
    tax = pd.Series(TAX_RISE)[placebo.index]
    print(f"Tax rise per carton: treated {tax[list(TREATED)].mean():.2f}, comparison {tax.drop(list(TREATED)).mean():.2f}")
    fit = stats.linregress(tax, placebo)
    print(f"Smoking change per extra dollar {fit.slope:+.3f} (SE {fit.stderr:.3f}, p = {fit.pvalue:.2f}, seven provinces)")


if __name__ == "__main__":
    main()
