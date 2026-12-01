"""
HUSTmotor v2.0: LONG windows + STFT time-frequency maps (for FISHER-tiny and other spectrogram models).

Why: the v1.x windows are 1024 points = 40 ms at 25.6 kHz. FISHER's STFT uses a 25 ms frame with a 10 ms hop and cuts the
spectrogram into 16x16 patches, so a 40 ms window gives only 2 frames (less than one patch). Here each sample is a long
window cut from the same recordings, same speeds, same 6 health states, same block structure.

  * recordings: 24 files (6 states x 4 speeds), 163840 rows = 5 blocks of 32768 samples (1.28 s), fs = 25.6 kHz
  * windows are cut INSIDE a block (never across a block boundary), vibration and sound at the SAME indices
  * default: --win 8192 (320 ms), --hop 4096 (50 % overlap) -> 7 windows per block, 35 per file, 840 samples in total
  * STFT (FISHER-style): Hann frame 25 ms = 640 samples, hop 10 ms = 256 samples, n_fft = 640 -> 321 bins, 40 Hz resolution,
    0-12.8 kHz, 30 frames for 8192 samples; value = ln(|STFT| + 1e-8), computed on the DC-removed raw window (amplitude kept)
  * split: blocks 0-3 = train, block 4 = test (same rule as v1.x; overlap only happens inside one block, so no leakage)

    python preprocess_stft_hustmotor.py --raw_dir "Raw data" --out hustmotor_stft_v2.0.npz
"""
import argparse
from pathlib import Path
import numpy as np
from preprocess_hustmotor import (CLASSES, SPEEDS, FS, BLOCK, N_BLOCKS, CHAN, SOUND_COL, read_raw, find_raw_dir)

FRAME_MS, HOP_MS = 25, 10


def stft_logmag(w: np.ndarray, fs: int = FS, frame_ms: int = FRAME_MS, hop_ms: int = HOP_MS) -> np.ndarray:
    """w: (n, L) -> (n, T, F) float32.  Hann (periodic) frame, n_fft = frame length, ln(|X| + 1e-8)."""
    n_fft = int(round(fs * frame_ms / 1000))
    hop = int(round(fs * hop_ms / 1000))
    T = 1 + (w.shape[1] - n_fft) // hop
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(T)[:, None]          # (T, n_fft)
    fr = w[:, idx] * win                                                   # (n, T, n_fft)
    return np.log(np.abs(np.fft.rfft(fr, axis=-1)) + 1e-8).astype(np.float32)


def long_windows(sig: np.ndarray, win: int, hop: int):
    starts = np.arange(0, BLOCK - win + 1, hop)
    out, st, blk = [], [], []
    for b in range(N_BLOCKS):
        seg = sig[b * BLOCK:(b + 1) * BLOCK]
        out += [seg[s:s + win] for s in starts]
        st += [b * BLOCK + s for s in starts]
        blk += [b] * len(starts)
    return np.stack(out), np.array(st), np.array(blk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, type=Path)
    ap.add_argument("--out", default="hustmotor_stft_v2.0.npz", type=Path)
    ap.add_argument("--win", type=int, default=8192, help="window length in samples (<= 32768)")
    ap.add_argument("--hop", type=int, default=4096, help="distance between window starts inside a block")
    ap.add_argument("--vib_channel", default="X", choices=["X", "Y", "Z"])
    a = ap.parse_args()
    if not (640 <= a.win <= BLOCK):
        raise SystemExit("--win must be between 640 and 32768")
    raw_dir = find_raw_dir(a.raw_dir)
    WV, WA, SV, SA, Y, D, B, ST = [], [], [], [], [], [], [], []
    for c, cname in enumerate(CLASSES):
        for hz, dom in SPEEDS.items():
            f = raw_dir / f"{cname}_{hz}HZ.txt"
            raw = read_raw(f)
            v, st, blk = long_windows(raw[:, CHAN[a.vib_channel]], a.win, a.hop)
            s, _, _ = long_windows(raw[:, SOUND_COL], a.win, a.hop)
            v = v - v.mean(1, keepdims=True); s = s - s.mean(1, keepdims=True)    # remove DC only, keep amplitude
            WV.append(v.astype(np.float32)); WA.append(s.astype(np.float32))
            SV.append(stft_logmag(v)); SA.append(stft_logmag(s))
            n = len(v); Y.append(np.full(n, c)); D.append(np.full(n, dom)); B.append(blk); ST.append(st)
            print(f"{f.name:16s} -> {n} windows, spec {SV[-1].shape[1:]}")
    blk = np.concatenate(B)
    np.savez_compressed(a.out,
        wav_v=np.concatenate(WV), wav_a=np.concatenate(WA),
        spec_v=np.concatenate(SV).astype(np.float16), spec_a=np.concatenate(SA).astype(np.float16),
        y=np.concatenate(Y).astype(np.int64), domain=np.concatenate(D).astype(np.int64), block=blk.astype(np.int64),
        split=(blk == N_BLOCKS - 1).astype(np.int64), start=np.concatenate(ST).astype(np.int32),
        meta=np.array([f"win={a.win}", f"hop={a.hop}", f"vib={a.vib_channel}", f"fs={FS}",
                       f"stft=hann{FRAME_MS}ms_hop{HOP_MS}ms_nfft640_ln|X|", "norm=none(DC removed)", "split=block(0-3 train,4 test)"]))
    print("saved", a.out)


# ------------------------------------------------------------------------------------------------ loader
def load_stft_task(npz_path, target_domain: int, eval_on: str = "test", standardise: bool = True):
    """Leave-one-speed-out task on the long-window STFT data (domain 0..3 = 5/10/20/30 Hz).
    Returns dict: train / val / target = (spec_vib, spec_ac, y), each spec (n, T, F) float32.
    train = source speeds blocks 0-3, val = source speeds block 4, target = unseen speed (block 4 if eval_on='test', else all).
    standardise: per-frequency-bin mean/std from the source-TRAIN windows only (leak-free); target uses the same numbers."""
    d = np.load(npz_path)
    dom, spl = d["domain"], d["split"]
    src = dom != target_domain
    tr, va = src & (spl == 0), src & (spl == 1)
    tg = (~src) & (spl == 1) if eval_on == "test" else ~src
    out = {}
    stats = {}
    for m in ("v", "a"):
        X = d[f"spec_{m}"].astype(np.float32)
        if standardise:
            mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
            X = (X - mu) / sd
        stats[m] = X
    y = d["y"]
    for k, msk in (("train", tr), ("val", va), ("target", tg)):
        out[k] = (stats["v"][msk], stats["a"][msk], y[msk])
    return out


if __name__ == "__main__":
    main()
