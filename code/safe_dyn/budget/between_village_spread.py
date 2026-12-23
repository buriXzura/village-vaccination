"""How the hierarchy was chosen (Appendix A). Each village is fitted alone on its 20% survey (survey_share.py fit).
Spread across villages = sqrt(variance of posterior means - mean posterior variance), using villages where the
posterior sd is below 0.6 (caste pairs absent from a village just return the prior).
Run: python between_village_spread.py"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for rep in (0, 1):
    z = np.load(os.path.join(HERE, "results/survey_share/alone_fits_20.npz"))   # extract of fits_rep*.npz
    for name, key in (("features beta", f"rep{rep}_beta"), ("caste mixing B", f"rep{rep}_B")):
        m, s = z[key].mean(1), z[key].std(1, ddof=1)      # villages x parameters
        print(f"survey {rep}, {name}  (spread, villages used)")
        for j in range(m.shape[1]):
            ok = s[:, j] < 0.6
            if ok.sum() >= 10:
                tau = np.sqrt(max(0.0, m[ok, j].var(ddof=1) - (s[ok, j] ** 2).mean()))
                print(f"   {j:2d}  {tau:.2f}  {ok.sum()}")
