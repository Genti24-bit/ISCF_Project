# HUSTmotor v2.0: long windows + STFT (for FISHER-tiny and other spectrogram models)

Separate from the v1.x pipeline (1024-point windows). **Results are not comparable with v1.x numbers or with the paper**:
different window length, 840 samples instead of 24000, different test set size (42 per task).

Why: FISHER's STFT uses a 25 ms frame and 10 ms hop and cuts the map into 16x16 patches. A 1024-point window (40 ms)
gives only 2 frames. 8192 points (320 ms) give 30 frames x 321 bins (40 Hz per bin, 0-12.8 kHz).

```
python preprocess_stft_hustmotor.py --raw_dir "Raw data" --out hustmotor_stft_v2.0.npz     # about 10 s
python check_v20.py hustmotor_stft_v2.0.npz
```
```python
from preprocess_stft_hustmotor import load_stft_task
t = load_stft_task("hustmotor_stft_v2.0.npz", target_domain=3)      # Task 12-like: train 5/10/20 Hz, test unseen 30 Hz
Xv, Xa, y = t["train"]      # (504, 30, 321) each, standardised per frequency bin with source-train statistics only
```
Options: `--win` (<= 32768; 16384 gives 15 windows per file, 32768 = the whole 1.28 s block), `--hop` (distance between window starts).

Rules: windows never cross a block; overlap only exists inside a block; blocks 0-3 train, block 4 test (same as v1.x).
Amplitude is kept (only DC removed), so the log-spectrogram still carries loudness; standardising per frequency bin uses source-train windows only.
The file also contains the raw long windows (`wav_v`, `wav_a`) so you can make a different STFT (e.g. FISHER's exact settings, resampling).
Only 1.28 s per block is available, far less than the 10 s segments FISHER used for its own benchmark, so treat this as a feasibility test.
