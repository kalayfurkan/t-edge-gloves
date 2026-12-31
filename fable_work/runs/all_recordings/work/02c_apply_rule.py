"""Step 2c - keep Fable's recipe or change it?  Applies the rule written at the top of 02_dev_experiments.py to its two result tables.

An alternative replaces the recipe only if it names at least as many recordings right for "known person, new session" AND is right more often over both
measures together with p < 0.05 / number of alternatives (exact sign test on the recordings where it and the recipe differ).
"""
import os
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
R = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in ("dev_experiments_AB.csv", "dev_experiments_C.csv")], ignore_index=True)
# the same comparison can be in two stages: count it once
R["features"] = R.features.replace("base", "flex+tilt+heading traj + stats")
R["model"] = R.model.replace("extratrees seed 0", "extratrees")
key = ["features", "model", "flex_mode", "k"]
same = R.groupby(key)[["right_new_session", "right_never_seen", "better", "worse"]].nunique()
assert (same == 1).all().all(), "the same comparison gave different results in two stages:\n%s" % same[(same > 1).any(axis=1)]
R = R.drop_duplicates(key)
is_recipe = (R.features == "flex+tilt+heading traj + stats") & (R.model == "lda_shrink") & (R.flex_mode == "ratio") & (R.k == 8)
assert is_recipe.sum() == 1
base, alt = R[is_recipe].iloc[0], R[~is_recipe].copy()
assert base.better == base.worse == 0
limit = 0.05 / len(alt)
alt["right"] = alt.right_new_session + alt.right_never_seen
alt["passes"] = (alt.right_new_session >= base.right_new_session) & (alt.better > alt.worse) & (alt.p_value < limit)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
show = ["features", "model", "flex_mode", "k", "p1_new_session", "p2_new_session", "p1_never_seen", "p2_never_seen", "right_new_session", "right_never_seen", "better", "worse", "p_value"]
print("the recipe: right %d (known person, new session) and %d (person never seen)" % (base.right_new_session, base.right_never_seen))
print("alternatives compared: %d -> p must be below %.5f" % (len(alt), limit))
print("at least as many right for known person, new session: %d alternatives" % (alt.right_new_session >= base.right_new_session).sum())
print("\nmost right over both measures:"); print(alt.sort_values("right", ascending=False)[show].head(12).to_string(index=False))
print("\nmost right for known person, new session:"); print(alt.sort_values(["right_new_session", "right"], ascending=False)[show].head(12).to_string(index=False))
print("\nalternatives that pass the rule: %d" % alt.passes.sum())
if alt.passes.any(): print(alt[alt.passes].sort_values(["right_new_session", "right"], ascending=False)[show].to_string(index=False))
else: print("-> the recipe stays as it is")
