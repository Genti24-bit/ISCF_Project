"""Checks hustmotor_stft_v2.0.npz.  Run: python check_v20.py [path to hustmotor_stft_v2.0.npz] [path to Raw data folder]"""
import sys
import numpy as np
from preprocess_stft_hustmotor import stft_logmag, load_stft_task
from preprocess_hustmotor import BLOCK

f = sys.argv[1] if len(sys.argv) > 1 else "hustmotor_stft_v2.0.npz"
d = np.load(f); ok = []
def check(n, c, e=""):
    ok.append(bool(c)); print(("PASS  " if c else "FAIL  ") + n + (("   " + e) if e else ""))

N = len(d["y"])
check("840 samples, 6 classes x 4 speeds x 35", N == 840 and all((d["y"] == c).sum() == 140 for c in range(6)) and all((d["domain"] == k).sum() == 210 for k in range(4)))
check("wave and spectrogram shapes", d["wav_v"].shape == (N, 8192) and d["spec_v"].shape == (N, 30, 321) and d["spec_a"].shape == (N, 30, 321), str(d["spec_v"].shape))
check("no window crosses a block boundary", ((d["start"] % BLOCK) + d["wav_v"].shape[1] <= BLOCK).all() and (d["start"] // BLOCK == d["block"]).all())
check("split = block 4 is test, 7 windows per block", (d["split"] == (d["block"] == 4)).all() and all(((d["block"] == b).sum() == 168) for b in range(5)))
check("spectrograms finite", np.isfinite(d["spec_v"].astype(np.float32)).all() and np.isfinite(d["spec_a"].astype(np.float32)).all())
re = stft_logmag(d["wav_v"][:5])
check("stored spectrogram = recomputed from stored wave (float16 rounding)", np.allclose(re, d["spec_v"][:5].astype(np.float32), atol=0.02))
# a pure 1 kHz tone must peak at bin 1000/40 = 25
t = np.arange(8192) / 25600; tone = stft_logmag(np.sin(2 * np.pi * 1000 * t)[None])[0]
check("STFT axis: 1 kHz tone peaks at bin 25 (40 Hz per bin)", tone.mean(0).argmax() == 25, f"bin {tone.mean(0).argmax()}")
for T in range(4):
    r = load_stft_task(f, T)
    ok_shape = r["train"][0].shape == (504, 30, 321) and r["val"][0].shape[0] == 126 and r["target"][0].shape[0] == 42
    check(f"task target={T}: shapes train/val/target", ok_shape, f'{r["train"][0].shape} {r["val"][0].shape} {r["target"][0].shape}')
r = load_stft_task(f, 3)
check("train standardised per bin (mean 0, std 1), target is not", abs(r["train"][0].mean((0, 1))).max() < 1e-3 and abs(r["train"][0].std((0, 1)) - 1).max() < 1e-2 and abs(r["target"][0].mean((0, 1))).max() > 0.01)
print("\nALL CHECKS PASSED" if all(ok) else f"\n{ok.count(False)} CHECK(S) FAILED"); sys.exit(0 if all(ok) else 1)
