"""Checks the v1.4 loader options (named feature sets and the shuffled-feature control).
Run:  python check_v14.py [path to hustmotor_1024_v1.3.npz]      (default: hustmotor_1024_v1.3.npz next to this script)"""
import sys
import numpy as np
from preprocess_hustmotor import load_dg_task, SHAPE_FEATURES, VOLUME_FEATURES

f = sys.argv[1] if len(sys.argv) > 1 else "hustmotor_1024_v1.3.npz"
d = np.load(f)
ok = []
def check(name, cond, extra=""):
    ok.append(bool(cond)); print(("PASS  " if cond else "FAIL  ") + name + (("   " + extra) if extra else ""))

T = 3  # Task 12 (unseen 30 Hz)
base = load_dg_task(f, T)
allf = load_dg_task(f, T, features=True)
shp = load_dg_task(f, T, features="shape")
vol = load_dg_task(f, T, features="volume")
lst = load_dg_task(f, T, features=["crest", "kurtosis"])

check("default call has no feature keys", "train_feat" not in base)
check("signals identical with and without features", np.array_equal(base["train"][0], shp["train"][0]) and np.array_equal(base["target"][0], shp["target"][0]))
check("features=True gives 11 columns", allf["train_feat"][0].shape == (14400, 11) and len(allf["feat_names"]) == 11, str(allf["train_feat"][0].shape))
check("features='shape' gives the 6 shape columns", sorted(shp["feat_names"]) == sorted(SHAPE_FEATURES) and shp["train_feat"][1].shape == (14400, 6), str(shp["feat_names"]))
check("features='volume' gives the 5 strength columns", sorted(vol["feat_names"]) == sorted(VOLUME_FEATURES) and vol["train_feat"][0].shape == (14400, 5), str(vol["feat_names"]))
check("list of names works", lst["feat_names"] == [n for n in allf["feat_names"] if n in ("crest", "kurtosis")] and lst["train_feat"][0].shape == (14400, 2))
try:
    load_dg_task(f, T, features=["nope"]); check("unknown name raises", False)
except ValueError:
    check("unknown name raises", True)
cols = [allf["feat_names"].index(n) for n in shp["feat_names"]]
check("'shape' columns equal the same columns of the 11", np.allclose(shp["train_feat"][0], allf["train_feat"][0][:, cols]) and np.allclose(shp["target_feat"][1], allf["target_feat"][1][:, cols]))

# leak-free: recompute the standardisation by hand from the source-train windows only
src = d["domain"] != T
tr = src & (d["split"] == 0)
names = [str(n) for n in d["feat_names"]]
ix = [names.index(n) for n in shp["feat_names"]]
fv = d["feat_v"][:, ix].astype(np.float64)
manual = ((fv - fv[tr].mean(0)) / (fv[tr].std(0) + 1e-12))[tr].astype(np.float32)
check("standardised with source-train statistics only (recomputed by hand)", np.allclose(manual, shp["train_feat"][0], atol=1e-5))
check("train features have mean 0 and std 1", abs(shp["train_feat"][0].mean(0)).max() < 1e-3 and abs(shp["train_feat"][0].std(0) - 1).max() < 1e-3)
check("target features are NOT re-standardised (different mean from 0)", abs(shp["target_feat"][0].mean(0)).max() > 0.01)

# shuffled control
s1 = load_dg_task(f, T, features="shape", feature_shuffle_seed=0)
s1b = load_dg_task(f, T, features="shape", feature_shuffle_seed=0)
s2 = load_dg_task(f, T, features="shape", feature_shuffle_seed=1)
check("shuffle is reproducible for the same seed", np.array_equal(s1["train_feat"][0], s1b["train_feat"][0]))
check("different seeds give different shuffles", not np.array_equal(s1["train_feat"][0], s2["train_feat"][0]))
check("shuffled values are the same numbers, only moved (train)", np.allclose(np.sort(s1["train_feat"][0], 0), np.sort(shp["train_feat"][0], 0)))
check("labels and signals untouched by the shuffle", np.array_equal(s1["train"][2], shp["train"][2]) and np.array_equal(s1["train"][0], shp["train"][0]))

def eta2(F, y):
    """share of each feature's variance explained by the class (0 = unrelated, 1 = fully explained)"""
    tot = F.var(0) + 1e-12
    between = sum((y == c).mean() * (F[y == c].mean(0) - F.mean(0)) ** 2 for c in np.unique(y))
    return (between / tot).mean()
real, shuf = eta2(shp["train_feat"][0], shp["train"][2]), eta2(s1["train_feat"][0], s1["train"][2])
check("real features relate to the class, shuffled ones do not", real > 5 * shuf and shuf < 0.01, f"class-explained variance real={real:.3f} shuffled={shuf:.4f}")

print("\nALL CHECKS PASSED" if all(ok) else f"\n{ok.count(False)} CHECK(S) FAILED")
sys.exit(0 if all(ok) else 1)
