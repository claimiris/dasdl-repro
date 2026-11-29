# dasdl-repro

Reproduction and extension of

> Saad, O. M., Ravasi, M., & Alkhalifah, T. (2024). **Noise attenuation in distributed acoustic sensing data using a guided unsupervised deep learning network.** *Geophysics*, 89(6). (arXiv: [2405.07660](https://arxiv.org/abs/2405.07660), preprint title "Signal Enhancement in DAS Data Using a Guided Unsupervised Deep Learning Network")

built on the authors' official code, [DeepWave-KAUST/DLDAS_Denoising-pub](https://github.com/DeepWave-KAUST/DLDAS_Denoising-pub) (commit `0d59ae4`, MIT).
The upstream repository only covers one FORGE event (EQ68). This repo has two parts:

1. **Reproduction** (`notebooks/`, `results/`): runs **every field example in the paper** (5 FORGE events + 2 SAFOD events), its **benchmarks** (SOMF, FCDenseNet, MRR), the **training-ratio**, **block-output**, **weight** and **timing** studies, and adds **quantitative signal-leakage metrics**, which the paper does not report.
2. **Extension to seven new datasets** (`seismic_extension/`): the unchanged network applied to two synthetic models (Marmousi2 stack, 2004 BP pre-stack shots) and five field datasets the authors did not use: urban DAS (FORESEE, PubDAS), 2-D land, 2-D marine, 3-D land and 3-D marine seismic data. See [Seismic extensions](#seismic-extensions-seven-new-datasets).

**Run the reproduction:** open [`notebooks/Reproduce_All_Colab.ipynb`](notebooks/Reproduce_All_Colab.ipynb) in Google Colab with a T4 GPU and run all cells (about 2.5–3 h in total), or run it locally (see [Setup](#setup)).

**Run the extensions:** open any notebook in [`seismic_extension/notebooks/`](seismic_extension/notebooks) in Google Colab (T4) or Kaggle (GPU T4) and run all cells (details [below](#how-to-run)). The same notebooks also run on a local or server GPU such as the NVIDIA RTX 6000.

## Hardware and platforms

| Platform | GPU | Used for |
|---|---|---|
| Google Colab | Tesla T4 | Reproduction (`Reproduce_All_Colab.ipynb`), FORESEE Colab notebooks, and the six original extension notebooks (BP 2004 has so far run only on the RTX 6000 server). Reference platform for the timings in [Training and timing](#training-and-timing-paper-sec-44) |
| Kaggle | GPU T4 ×2 (one GPU is used) | The six original extension notebooks (*Save & Run All* for long runs, resumable from per-epoch checkpoints) |
| Local / server | NVIDIA RTX 6000 | The same code, unchanged: `run_experiments.py`, `run_foresee.py` and the extension notebooks (Marmousi2, BP 2004, FORESEE/PubDAS, Poland, USGS, Utah FORGE, F3). BP 2004 ran on an RTX 6000 Ada node through SLURM |
| Paper (for reference) | RTX 2080 Ti | Timings in paper Sec. 4.4 |

Some server runs of the extensions also record the GPU they used in `seismic_extension/results/<dataset>/run_status.json` (for example A100-PCIE-40GB for Marmousi2 and H100 NVL for Poland and PubDAS). Fit times therefore depend on the GPU; compare timings only with the paper's RTX 2080 Ti figures using the T4 column.

## Setup

**Colab / Kaggle.** Nothing to install: TensorFlow, NumPy, SciPy and Matplotlib are pre-installed, and the notebooks clone this repository, set `TF_USE_LEGACY_KERAS=1` and install what is missing (`tf_keras`, `h5py`). Kaggle needs *Internet → On* for the `git clone`.

**Local machine or RTX 6000 server (Linux, or Windows through WSL2).**

```bash
git clone https://github.com/claimiris/dasdl-repro.git
cd dasdl-repro
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt              # TensorFlow, tf_keras, NumPy, SciPy, h5py, Matplotlib
# GPU on Linux/WSL2: pip install "tensorflow[and-cuda]"   (needs a recent NVIDIA driver)
export TF_USE_LEGACY_KERAS=1                 # required on TensorFlow >= 2.16 (see Edit E1)

cd notebooks
python -m tests.test_fastops                 # checks the fast helpers against the original code
python run_experiments.py --exp all          # or: --exp ex1 ex2 ratio limitA limitB ex3 ex4
```

Run the scripts from `notebooks/`, because the upstream code imports `Utils.*` relative to it. Data are downloaded automatically into `data/` on the first run (about 100 MB for SAFOD and 15 MB per FORGE event, so allow a few hundred MB of disk space). Native Windows TensorFlow (≥ 2.11) has no GPU support, so use WSL2 for a GPU or accept a CPU run. Optional packages for recomputing the benchmarks (`pyseistr`, `pydrr`) are listed at the bottom of `requirements.txt`.

**Upstream conda environment.** `DASDL.yml` and `install_env.sh` come from the original authors (Python 3.8, TensorFlow 2.4.1, CUDA 10.1, NumPy 1.21). They are kept for the upstream notebook `notebooks/DASDL_Main.ipynb` only. The `prefix:` line in `DASDL.yml` is the authors' own path and can be ignored, CUDA 10.1 does not support Ampere or newer GPUs (A100, H100, RTX 40-series), and `install_env.sh` activates the environment only inside its own shell, so run `conda activate DASDL` afterwards. For everything in this repository use `requirements.txt`.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/DASDL_Main.ipynb`, `notebooks/Utils/`, `notebooks/py_cwt2d/`, `Matlab_CWT_Version/` | Upstream code (with the edits listed below) |
| `notebooks/Utils/fastops.py` | Vectorised, output-identical versions of `patch`, `mf` and the single-scale CWT (needed for the 800 × 14,999 SAFOD records) |
| `notebooks/repro/data.py` | Downloads and loads FORGE/SAFOD events and the published benchmark outputs |
| `notebooks/repro/pipeline.py` | The upstream notebook's workflow as a function (BP → MF → CWT → DL → f-k dip filter) |
| `notebooks/repro/benchmarks.py` | SOMF, MRR (recompute options) and the FCDenseNet re-implementation |
| `notebooks/repro/analysis.py` | Figure layouts of the paper and leakage metrics |
| `notebooks/run_experiments.py` | One entry point per experiment |
| `notebooks/make_results_table.py` | Builds the results tables from `results/*/metrics.json` |
| `notebooks/Reproduce_All_Colab.ipynb` | Colab driver for all experiments of the reproduction |
| `notebooks/FORESEE_201904_Colab.ipynb`, `notebooks/FORESEE_PubDAS_Colab.ipynb`, `notebooks/run_foresee.py`, `notebooks/repro/foresee.py` | PubDAS FORESEE workflow (Mode A and Mode B), Colab versions and script |
| `dldas_seismic.py` | Shared module of the seismic extensions (SEG-Y reader, preprocessing, checkpointed training); the notebooks also write it to disk themselves |
| `DASDL.yml`, `install_env.sh` | Upstream conda environment (see [Setup](#setup)) |
| `requirements.txt` | Dependencies for this repository |
| `notebooks/tests/test_fastops.py` | Equivalence tests |
| `results/<exp>/` | Figures (`.png`) and `metrics.json` from the Colab T4 run |
| `seismic_extension/notebooks/` | Seven training notebooks, one per new dataset (Colab, Kaggle or a GPU server) |
| `seismic_extension/results/<dataset>/` | Figures, metrics, training logs and denoised sections for each new dataset |

## Data

The paper cites Lellouch et al. (2021) for both datasets and gives no download link. The exact windows it uses are published (GPL-3) by Y. Chen, author of the benchmark papers:

* **FORGE** (well 78-32, 2019, 1 m channel spacing, 10 m gauge, dt = 0.5 ms, 2000 samples × 960 channels starting 50 samples before the P arrival): [chenyk1990/dasdenoising-dataonly](https://github.com/chenyk1990/dasdenoising-dataonly), `mat_raw/eq-N.mat`. The upstream `data/eq-68.mat` is identical to `mat_raw/eq-68.mat`, and the tests check this.
* **SAFOD** (2017, 1 m spacing, dt = 4 ms, 800 channels × 14,999 samples): [chenyk1990/dasmrrcoh-dataonly](https://github.com/chenyk1990/dasmrrcoh-dataonly), `raw/<UTC>_mag<M>.mat`. Event numbers follow `processed/EQNO2RawFileName.txt`.

| Paper example | Paper file / event | Data used here | Mapping |
|---|---|---|---|
| Ex. 1 (Figs 3–5) | FORGE `UTC190502024438`, ML 0.065, "EQ68" | FORGE `eq-68` | verified (figure label, upstream repo) |
| Ex. 2 (Figs 6–8) | FORGE `UTC190428175708`, ML −0.087, "EQ44" | FORGE `eq-44` | verified (figure label) |
| Ex. 3 (Figs 9–11) | SAFOD `2017-06-23T22:03:22.38_mag2.17`, "EQ3" | SAFOD EQ3 | verified (file name) |
| Ex. 4 (Figs 12–14) | SAFOD `2017-07-02T03:17:32.30_mag2.86`, "EQ18" | SAFOD EQ18 | verified (file name) |
| Limitation A (Fig 18) | FORGE `UTC190423213209`, M 0.91 | FORGE `eq-3` | verified (`test_oneevent.m`: "ii=3: …UTC190423213209.sgy") |
| Limitation B (Fig 19) | FORGE `UTC190428180038`, M 1.07 | FORGE `eq-45` | **inferred**: no public index; the catalogue is chronological and this file is 3.5 min after EQ44 |
| Block outputs (Fig 15) | FORGE `UTC190426080738`, ML −0.957 | FORGE `eq-68` | **substituted**: no public index for this file |
| Training ratio (Fig 16), weights (Fig 17), timing (Sec 4.4) | "first field data" | FORGE `eq-68` | as in the paper |

## Benchmarks

| Method | Paper reference | What is used here |
|---|---|---|
| SOMF (BP + structure-oriented median filter + f-k) | Chen et al., 2023a, SRL 94(1) | The authors' published output, `dasdenoising-dataonly/mat_bpsomffk/eq-N.mat`. `benchmarks.somf_recompute` re-runs it with `pyseistr`, using the parameters from the authors' demo. |
| MRR (BP 0–20 Hz + MF + moving rank reduction) | Chen et al., 2023b, Geophysics 88(6) | The authors' published output, `dasmrrcoh-dataonly/processed/eqN.mat`. `benchmarks.mrr_recompute` re-runs it with `pydrr.drr3d_win`, using the parameters of `test_fig9.m`. |
| FCDenseNet (unsupervised) | Yang et al., 2023, Geophysics 88(4) | **Re-implementation.** No public code exists, the article is pay-walled, and the reproduced paper gives no settings. This version is a fully connected network on 48 × 48 patches with dense blocks (each FC layer sees all previous outputs) and encoder–decoder skip connections. It is trained without labels to reconstruct band-passed patches (MSE, Adam 1e-3, ≤100 epochs, early stopping 5). Treat its results as indicative only. |

## Settings of the proposed method

The settings are exactly those of the upstream notebook: band-pass (FORGE 1e-3–250 Hz), 5-point median filter along time, 19 Mexican-hat CWT scales `arange(1, 10.5, 0.5)` with the 19th (the largest, a = 10) as the guide, 48 × 48 patches with an 8-sample shift, D1 = 1024 (encoder 1024/512/256, decoder 512/1024/1024), LogCosh loss, Adam, batch 128, 100 epochs, early stopping (patience 5) and the upstream learning-rate schedule, followed by the f-k dip filter (w = 0.02).

The paper does not give the SAFOD band-pass. **0–20 Hz** is used, the same band as the MRR benchmark, so both methods start from the same band.

SAFOD amplitudes are about 1e-10 (99th-percentile |x| = 1.4e-10), against about 1e2 for FORGE (99th percentile = 94). The upstream code feeds un-normalised band-passed data to a LogCosh loss, and LogCosh is scale dependent. SAFOD is therefore multiplied by one constant gain *k* (about 7e11), matching its 99th-percentile amplitude to FORGE EQ68's. The output is divided by *k* afterwards, so the result is linear in the input. *k* is stored in `metrics.json`. The paper does not say how SAFOD was scaled.

## Edits to the original code

| # | File | Change | Why |
|---|---|---|---|
| E1 | `notebooks/Utils/DLModel.py` | `from keras.layers import Lambda` → `from tensorflow.keras.layers import Lambda`; `from keras import backend as K` → `from tensorflow.keras import backend as K`; run with `TF_USE_LEGACY_KERAS=1` | On TF ≥ 2.16, `keras` is Keras 3 while `tensorflow.keras` (legacy) is Keras 2, and mixing them breaks the model. |
| E2 | `notebooks/Utils/fk.py:62` | `dtype=np.complex_` → `dtype=np.complex128` | `np.complex_` was removed in NumPy 2.0. The dtype is identical. |
| E3 | `notebooks/Utils/DLModel.py` `Train()` | New **optional** keyword arguments: `train_ratio`, `patch_fn`, `dtype`, `seed`, `model_dir`, `verbose`, `return_extras` | Needed for the training-ratio study, the SAFOD memory footprint, timing and the weight figure. With the defaults, `Train()` runs the original computation. |
| A1 | `notebooks/Utils/fastops.py` (new) | Vectorised `patch_fast`, `mf_fast`, `cwt_scale` | The original Python loops take about 5 min per FORGE event and run out of memory on SAFOD (about 180k float64 patches, built from a list). They produce identical output; see `tests/test_fastops.py`. |

No model, loss, hyper-parameter or algorithm was changed.

## Extension: quantitative leakage metrics

The paper's evaluation is only visual. For every method and event, `metrics.json` reports:
* the mean and 99th-percentile |local similarity| between the denoised section and the removed noise (Chen & Fomel, 2015; triangle-smoothing approximation of the shaping-regularised form, 20 × 20 radius). Lower values mean less signal leakage;
* the global correlation between the denoised data and the removed noise;
* the fraction of energy removed.

These measures must be read together. A network that outputs values close to zero removes all the energy (energy removed ≈ 1) and has almost no similarity with what it removed, so a very low leakage next to energy removed ≈ 1 describes a low-amplitude output plateau and should be read with the energy column, not as the best result.

## Results (Google Colab, Tesla T4, TF 2.21 + tf_keras, NumPy 2.4)

Status: **FORGE and SAFOD experiments executed.** SAFOD Ex. 3 and Ex. 4 ran on a Colab T4 with batch-fed training and amplitude gain. For SAFOD the network settles on a low-amplitude output plateau under the unchanged upstream settings, so the SAFOD results are reported as an open item with the published MRR output as reference (see the SAFOD note below). Limitation B was rerun using the currently inferred EQ45 mapping; its event identity remains unverified.

Figures are in [`results/`](results). Tables are generated by `notebooks/make_results_table.py`.

### Figures

| Paper | This repo | Result |
|---|---|---|
| Figs 3–5 (Ex. 1, EQ68) | [`results/ex1/fig3-5_ex1_eq68.png`](results/ex1/fig3-5_ex1_eq68.png) | **Reproduced.** The proposed method gives the cleanest section. SOMF leaves blocky residuals. FCDenseNet leaves horizontal and vertical stripes. The f-k spectra show the same pattern. |
| Figs 6–8 (Ex. 2, EQ44) | [`results/ex2/fig6-8_ex2_eq44.png`](results/ex2/fig6-8_ex2_eq44.png) | **Reproduced.** The proposed method shows less leakage than SOMF. |
| Fig 15 (block outputs) | [`results/ex1/fig15_blocks_eq68.png`](results/ex1/fig15_blocks_eq68.png) | Shown on EQ68 instead of `UTC190426080738`. Band-pass and median filtering leave the vertical (channel) noise. The DL step removes most of it. On this event, the dip filter changes very little at the displayed scale. |
| Fig 16 (training ratio) | [`results/ratio/fig16_training_ratio.png`](results/ratio/fig16_training_ratio.png) | **Reproduced.** Leakage is clearly higher at 10–30 % and levels off from 50 %. |
| Fig 17 (weights) | [`results/ex1/fig17_weights.png`](results/ex1/fig17_weights.png) | Reproduced (random neurons). |
| Fig 18 (limitation A, EQ3) | [`results/limitA/fig18_limitA_eq3.png`](results/limitA/fig18_limitA_eq3.png) | Both methods leak part of the strong first arrival (M 0.91), which is the limitation the paper describes. Unlike the FCDenseNet re-implementation, the proposed method also removes the strong vertical noise band at channel ~780. |
| Fig 19 (limitation B) | [`results/limitB/fig19_limitB_eq45.png`](results/limitB/fig19_limitB_eq45.png) | **Not reproduced.** The inferred index `eq-45` holds a weak event, not the M 1.07 event of the paper, so the `eq-45` ↔ `UTC190428180038` guess is very likely wrong. |
| Figs 9–11 (Ex. 3, SAFOD EQ3) | [`results/ex3/fig_ex3_safod_eq3.png`](results/ex3/fig_ex3_safod_eq3.png) | **Open item (SAFOD scope).** Under the unchanged upstream settings, training reached an early-stopping plateau after 15 epochs and the network output stays at low amplitude (see the SAFOD note below). The published MRR output is the reference for this event. |
| Figs 12–14 (Ex. 4, SAFOD EQ18) | [`results/ex4/fig_ex4_safod_eq18.png`](results/ex4/fig_ex4_safod_eq18.png) | **Open item (SAFOD scope).** Same behaviour as Ex. 3: early-stopping plateau after 13 epochs, low-amplitude output. |

### Signal leakage (extension; lower = less signal in the removed noise)

| Experiment | Method | mean \|LS\| ↓ | p99 \|LS\| ↓ | corr(signal, noise) ↓ | energy removed |
|---|---|---|---|---|---|
| ex1 (EQ68) | **Proposed** | **0.0471** | 0.196 | **0.0264** | 0.867 |
| ex1 (EQ68) | SOMF | 0.0473 | **0.194** | 0.0324 | 0.856 |
| ex1 (EQ68) | FCDenseNet (re-impl.) | 0.0593 | 0.216 | 0.0486 | 0.782 |
| ex2 (EQ44) | **Proposed** | **0.0254** | **0.108** | **0.0158** | 0.944 |
| ex2 (EQ44) | SOMF | 0.0301 | 0.155 | 0.0273 | 0.944 |
| ex3 (SAFOD EQ3) | Proposed† | 0.0066 | 0.028 | 0.0000 | 1.000 |
| ex3 (SAFOD EQ3) | MRR | 0.0117 | 0.050 | 0.0001 | 1.000 |
| ex4 (SAFOD EQ18) | Proposed† | 0.0096 | 0.051 | -0.0000 | 1.000 |
| ex4 (SAFOD EQ18) | MRR | 0.0101 | 0.044 | 0.0001 | 1.000 |
| limitA (EQ3) | Proposed | 0.1516 | 0.491 | 0.0728 | 0.570 |
| limitA (EQ3) | FCDenseNet (re-impl.) | **0.0884** | **0.338** | **0.0566** | 0.472 |
| limitB (EQ45*) | Proposed | 0.0236 | 0.146 | 0.0124 | 0.949 |
| limitB (EQ45*) | SOMF | 0.0286 | 0.181 | 0.0277 | 0.948 |
| ratio | Proposed, 10 % patches | 0.0786 | 0.389 | 0.0654 | 0.904 |
| ratio | Proposed, 30 % patches | 0.0644 | 0.281 | 0.0415 | 0.881 |
| ratio | Proposed, 50 % patches | 0.0541 | 0.245 | 0.0355 | 0.873 |
| ratio | Proposed, 70 % patches | 0.0527 | 0.232 | 0.0314 | 0.872 |
| ratio | Proposed, 90 % patches | 0.0488 | 0.206 | 0.0278 | 0.869 |
| ratio | Proposed, 100 % (= ex1) | 0.0471 | 0.196 | 0.0264 | 0.867 |

† SAFOD run at the low-amplitude output plateau (flat loss, near-zero output). The low leakage values follow from the small output amplitude, so they are not marked as best and should be read together with the energy column.

On the paper's two main FORGE examples, the proposed method has the lowest or equal-lowest leakage, which agrees with the paper's visual claims. On the strong event of limitation A it leaks more than the FCDenseNet re-implementation. This is consistent with the paper's own discussion of limitations, but the paper does not compare the two methods numerically.

### Training and timing (paper Sec. 4.4)

| Run | Training patches | Epochs | Final LogCosh | Fit time, T4 (this repo) | Paper, RTX 2080 Ti |
|---|---|---|---|---|---|
| EQ68, all patches | 28,175 | 100 | 3.662 | **449 s** | 456 s |
| EQ68, 90 % | 25,358 | 100 | 3.880 | **409 s** | 425 s |
| EQ68, 50 % | 14,088 | 100 | 3.876 | **245 s** | 242 s |
| EQ68, 30 % | 8,452 | 100 | 4.550 | 162 s | – |
| EQ68, 10 % | 2,818 | 48 (early stop) | 5.665 | 88 s | – |
| EQ44, all patches | – | 100 | 3.238 | 449 s | – |
| SAFOD EQ3 | 177,650 | 15 (early stop) | 0.4320 | 536 s | – |
| SAFOD EQ18 | 177,650 | 13 (early stop) | 0.3243 | 454 s | – |
| FCDenseNet re-impl., EQ68 | 28,175 | 25 (early stop) | 27.4 (MSE) | 82 s | 1300 s (original) |

**SAFOD note (scope and next steps).** Both SAFOD runs reached early stopping on a loss that changed only in the fifth decimal place (0.43205 → 0.43202 for EQ3), with a low-amplitude network output. Energy removed ≈ 1.0 and near-zero correlation follow from this. The records (800 × 14,999 samples) are dominated by strong vertical stripes, and the paper does not state how SAFOD was scaled or band-passed, so the SAFOD input conditioning is the main open point. Natural next steps that keep the method unchanged are a SAFOD-specific amplitude and band choice, a minimum number of epochs before early stopping, and monitoring the removed energy during training. The same low-amplitude plateau appears in some of the seismic extension runs (see below).

The timings of the proposed method match the paper within 2–4 %. The FCDenseNet timing is not comparable because the original architecture is unknown.

## Not reproducible from public material

* FCDenseNet: no code and no settings (re-implemented, see above). The paper also says FCDenseNet "did not converge" on Ex. 2, which a re-implementation cannot confirm.
* Fig. 15 (`UTC190426080738`) and the zoom rectangles of Figs 4, 7, 10, 13: not identifiable. EQ68 and automatically chosen windows are used instead.
* Exact timings: the paper used an RTX 2080 Ti, and this run used a Colab T4. Batch size is not stated in the paper, so the upstream value of 128 is used.

---

## Seismic extensions: seven new datasets

`seismic_extension/` applies the method, **with the architecture, loss, optimiser, learning-rate schedule and early stopping unchanged**, to seven open datasets that the original authors did not use. Only data handling and preprocessing parameters are adapted per dataset.

| # | Dataset | Type | Source data | Sections used |
|---|---|---|---|---|
| 1 | Marmousi2 | Synthetic (clean reference known) | `SYNTHETIC_time.segy` (elastic Marmousi2, processed data): 2721 traces, 6.25 m, 4 ms, 4 s, IBM float | Traces 880–1839 (1001 × 960); three noise cases added |
| 2 | 2004 BP velocity benchmark | Synthetic pre-stack shot gathers (clean reference known) | 1348 modelled shots in 7 gzipped SEG-Y parts; 1201 receivers at 12.5 m on one side of the source (15 km to 0 offset), 50 m shot interval, 6 ms, 12 s, IBM float | Shot 701 (`shots0601_0800`, source at x = 35.05 km), channels 121–1080 (offsets about 13.5–1.5 km), full 12 s (2000 × 960); three noise cases added |
| 3 | FORESEE (PubDAS) | Field DAS, urban telecom fibre | 2137 channels, 125 Hz, ten 600-s HDF5 files, 5–14 April 2019 | One active + one quiet window per day (2000 × 960, channels 100–1059) |
| 4 | Poland vibroseis line | 2-D land, shot gathers | 251 records, 282 data + 2 aux channels, 25 m, 8–95 Hz sweep, 2 ms, 3 s | Shots 293, 356, 419 (1501 × 284) |
| 5 | USGS a75_604 | 2-D marine, Uniboom 1975 (scanned paper record) | 3360 traces, 80 µs, 0.25 s | Traces 600–1559 and 1200–2159 (125 × 960 after ×25 decimation) |
| 6 | Utah FORGE seismic volume | 3-D land, 5-D interpolated time stack | 170 inlines × 213 crosslines, 25 m bins, 1 ms, 4 s, IBM float | Inlines 43, 85; crosslines 107, 160 (decimated to 2 ms) |
| 7 | Netherlands F3 | 3-D marine, post-stack | Inlines 100–700, crosslines 300–1200, 5 ms, 1.27 s | Inlines 250, 400; crossline 750 |

### Layout

| Path | Content |
|---|---|
| `seismic_extension/notebooks/` | Seven notebooks, one per dataset: Marmousi2 and BP 2004 (synthetic), FORESEE/PubDAS (DAS), Poland (2-D land), USGS (2-D marine), Utah FORGE (3-D land), F3 (3-D marine) |
| `seismic_extension/report_figures/` | All 21 figures used in the report, as included there: synthetic tests (Marmousi2 `marm_*`, BP 2004 `bp_*`, SNR bars of both `synth_snr.png`), FORESEE/PubDAS (`pubdas_*`, `foresee_*`), field sections (`poland_*`, `usgs_*`, `forge_*`, `f3_*`), and summaries (`loss_curves.png`, `field_metrics.png`) |
| `seismic_extension/download_bp2004.py` | Downloads the BP 2004 shots and velocity model from the SEG open-data bucket (public, no login; parallel resumable ranged requests, gzip CRC check, header preview) |
| `seismic_extension/results/<dataset>/` | One folder per dataset: figures (`.png`), `metrics.json`, `summary.txt`, SEG-Y header inspection, training logs (`epochs.csv`, `train_state.json`), selected input sections and denoised outputs (`.npz` / `.sgy`) |

Each SEG-Y notebook is self-contained. It clones this repository, writes the shared module `dldas_seismic.py` (in its `%%writefile` cell) and imports the unchanged model and preprocessing code from `notebooks/Utils` and `notebooks/repro`. The module adds:

* a dependency-free SEG-Y reader (IBM/IEEE/integer formats, big/little endian), checked against `segyio` (maximum difference 0);
* data acquisition on Colab (Google Drive) and Kaggle (`/kaggle/input`), extracting only the required members of (nested) archives, decompressing single gzipped SEG-Y files (`.segy.gz`), and resumable HTTP downloads;
* geometry detection (shot gathers, 2-D lines, 3-D cubes with inline/crossline byte detection) and selection of representative 2-D sections;
* dataset-specific preprocessing: anti-aliased decimation, time window, band chosen from the spectrum (−20 dB edges, widened 20 %, f_hi ≤ 40 % of the sampling rate), dead-trace zeroing, and an invertible AGC for land shot gathers;
* training with a **checkpoint after every epoch** plus a full resume state (weights, Adam moments, early-stopping counter), so interrupted Colab/Kaggle sessions continue at the last finished epoch;
* evaluation: SNR against the clean section for Marmousi2 and BP 2004, and the leakage metrics above for field data. Every run stores both the network output (`DLDAS`) and the paper's final output after the f-k dip filter (`DLDAS+f-k`).

Two training modes are used. **Mode A** trains one model per section, as in the paper. **Mode B** applies a model without retraining: for FORESEE, a single model pooled over the eight training days (5–12 April) is applied to the two unseen test days (13–14 April); for the seismic surveys, the model of the first section is applied to the other sections.

### How to run

* **Colab:** select a T4 GPU and run all cells (first cell mounts Google Drive). The data files must be in *My Drive*; the notebook searches for them by name. Outputs are written to `MyDrive/dldas_seismic/<dataset>/`.
* **Kaggle:** select GPU T4 ×2 (one GPU is used) and turn *Internet* on (needed for `git clone`). Add the data as an input dataset and use *Save & Run All* for long runs. To resume, attach the previous version's output as an input.
* **RTX 6000 / local GPU:** run the same notebook in Jupyter, or set up the environment as in [Setup](#setup). The notebooks use Drive or `/kaggle/input` only when those exist, otherwise point `CFG['search_roots']` at the folder holding the data.
* **SLURM GPU server:** `seismic_extension/slurm/bp2004.sbatch` runs a notebook as a batch job through `seismic_extension/slurm/run_nb.py`, which executes the cells in one IPython shell and prints output live. On Python 3.13 use `tensorflow[and-cuda]==2.21.0` with `tf-keras~=2.21.0`, and add the pip `nvidia/*/lib` folders to `LD_LIBRARY_PATH`; otherwise TensorFlow does not find the GPU. Set `BP2004_DIR` (data folder) and `DLDAS_ROOT` (output folder) for the BP 2004 notebook.
* Rerunning all cells after a disconnect reuses the cached sections, skips finished runs and resumes unfinished ones.
* Per-dataset settings (sections, band, gain, f-k use, epochs, checkpoint budget) are in the configuration cell of each notebook.

### Results

**Marmousi2: SNR (dB) against the clean section**

| | Random 0 dB | Random −5 dB | Random 0 dB + erratic |
|---|---|---|---|
| Noisy input | −0.00 | −5.00 | −2.43 |
| BP | **2.63** | −2.37 | 0.20 |
| BP + MF | 0.48 | −0.95 | −0.09 |
| DLDAS | 2.49 | **2.01** | **2.52** |
| DLDAS + f-k | 1.02 | 0.67 | 1.02 |

The network output saturates at about 2.0–2.5 dB: a 7 dB gain at −5 dB input and a clear advantage with erratic noise, but no gain over band-pass filtering at 0 dB. On this stacked section the paper's f-k dip filter costs 1.3–1.5 dB, because flat reflectors lie inside its cone around k = 0.

**2004 BP velocity benchmark: SNR (dB) against the clean shot gather** (shot 701, 2000 × 960, band 5.6–66.7 Hz, invertible t¹ gain; RTX 6000 Ada, SLURM job 10547; results in `seismic_extension/results/bp2004/`)

| | Random 0 dB | Random −5 dB | Random 0 dB + erratic |
|---|---|---|---|
| Noisy input | 0.00 | −5.00 | −2.45 |
| BP | **1.66** | −3.33 | −0.79 |
| BP + MF | 0.77 | −0.94 | 0.10 |
| DLDAS | 1.10 | **1.08** | **0.70** |
| DLDAS + f-k | 1.11 | 1.08 | 0.70 |

The pattern matches Marmousi2 at a lower level. DLDAS gains 6.1 dB at −5 dB input and 3.2 dB with erratic noise, and is the best method in both cases. At 0 dB, band-pass filtering alone (1.66 dB) beats it. The output SNR stays near 1 dB whatever the input, about 1.4 dB below Marmousi2, so the remaining error is signal loss, not residual noise. The figures show this directly: the removed-noise panels contain the main reflections and diffractions (energy removed 0.88–0.94, mean |LS| 0.17–0.20), the output keeps the strongest events at reduced amplitude (trace 480: peaks about one fifth of the clean ones), and in f-k it keeps only the 15–40 Hz core of the dominant dip while the weaker events of opposite dip are removed. Most of the deficit is lost amplitude, not wrong waveforms: a single least-squares factor fitted to the clean gather (3.2–4.5; a diagnostic that needs the clean data, not a processing step) raises the DLDAS SNR to 2.0–2.4 dB, the Marmousi2 level, where the same factor is only 1.2–1.3. On trace 360 of the −5 dB case the DLDAS waveform correlates with the clean trace at 0.73, against 0.32 for BP+MF. On shot gathers the f-k dip filter changes the result by at most 0.01 dB. All three runs reached the 100-epoch limit with the loss still decreasing (as for Marmousi2), at about 4 s per epoch (221 batches, 7 min per run).

**FORESEE: held-out test days, self-trained (A) vs. pooled eight-day model (B)**

| Window | mean \|LS\| A | mean \|LS\| B | corr A | corr B | energy removed A | energy removed B |
|---|---|---|---|---|---|---|
| 13 Apr, active | 0.250 | **0.231** | 0.351 | 0.309 | 0.688 | 0.529 |
| 13 Apr, quiet | 0.283 | **0.237** | 0.315 | 0.262 | 0.674 | 0.675 |
| 14 Apr, active | 0.247 | **0.225** | 0.262 | 0.237 | 0.701 | 0.649 |
| 14 Apr, quiet | 0.276 | **0.232** | 0.333 | 0.258 | 0.594 | 0.674 |

All runs trained 100 epochs. Mode A took 307–348 s per window and Mode B took 2123 s once, followed by prediction only. These times are from the server run (H100 NVL, XLA-compiled graph, see `seismic_extension/results/pubdas/run_status.json`); the Colab notebooks quote about 7–8 min per window on a T4. The pooled model leaks 7–16 % less on the unseen days.

**Overview of all seven datasets (self-trained runs, Mode A)**

| Dataset | Runs | Plateau runs | Energy removed | Main finding |
|---|---|---|---|---|
| Marmousi2 | 3 | 0 | 0.77–0.90 | SNR 2.0–2.5 dB in all cases; +7 dB at −5 dB input |
| BP 2004 | 3 | 0 | 0.88–0.94 | SNR 0.7–1.1 dB; +6.1 dB at −5 dB input; weak events and amplitude lost; band-pass better at 0 dB |
| FORESEE (PubDAS) | 4 | 0 | 0.59–0.70 | Pooled 8-day model leaks 7–16 % less on unseen days |
| Poland | 3 | 1 | 0.87–1.00 | Keeps only the strongest coherent events (ground roll included) |
| USGS a75_604 | 2 | 0 | 0.16–0.20 | Mild denoising; scan bands removed only by the f-k filter |
| Utah FORGE | 4 | 2 | 0.84–1.00 | Least successful; only crossline 160 trained normally |
| F3 | 3 | 0 | 0.26–0.43 | Best field result; keeps reflectors, clinoforms and faults |

Three of the eighteen self-trained seismic runs (Poland shot 293, Utah FORGE inline 85 and crossline 107) ended on the same low-amplitude plateau as SAFOD: the loss stays within 1 % of its first value, early stopping ends training before epoch 30, and the output is close to zero. Simple options that keep the method unchanged are to monitor the removed energy during training and restart such runs, to require a minimum number of epochs before early stopping, or to train a pooled model over several sections, as for FORESEE.

### Notes and limitations

* **Learning-rate callback.** Passing a schedule function with two arguments (`upstream_lr(epoch, A=50, lr0=1e-3)`) directly to `LearningRateScheduler` makes Keras call it as `schedule(epoch, current_lr)`, which silently changes the schedule. The extension code wraps it as `lambda epoch: upstream_lr(epoch)`; the FORESEE pooled (Mode B) run uses the corrected callback.
* **USGS sampling.** The 80 µs record was decimated to the default 2 ms target (×25, 125 samples per trace), which removes most of the Uniboom bandwidth. Keeping the native or a 0.5 ms interval would be more representative.
* **Seeds.** The plateau runs (SAFOD and three seismic sections) were not repeated with other random seeds; this is the first follow-up planned.
* **BP 2004 headers.** The offset field (bytes 37–40) is 0 on every trace, so automatic geometry detection would treat the file as a stack; the notebook sets `geometry='shot'`. Shots are selected by FFID (bytes 9–12).
* **Server runs outside SLURM.** On the RTX 6000 server, training started directly from a shell was killed after a few minutes without an error message; the BP 2004 run was therefore submitted with `sbatch` (see *How to run*).

### Data sources (extensions)

* Marmousi2: SEG wiki open data (Martin et al., 2006).
* 2004 BP velocity benchmark: SEG open data, courtesy of BP; acknowledgement to BP and Frederic Billette (Billette & Brandsberg-Dahl, 2005). BP's terms of use (in the SEG-Y textual header) require this acknowledgement and that the original documentation accompany any shared copy.
* FORESEE: PubDAS repository (Spica et al., 2023; Zhu et al., 2021).
* Poland 2-D vibroseis line: SEG wiki open data.
* USGS a75_604: U.S. Geological Survey Open-File Report 2009-1003 (McMullen et al., 2009).
* Utah FORGE 3-D seismic: Utah FORGE project (processed time stack, 2018).
* Netherlands F3: dGB Earth Sciences (via TerraNubis / Kaggle).

The data are not redistributed here.

## Licences and credit

* Upstream code: MIT, © 2024 DeepWave-KAUST (see `LICENSE`). `Utils/mf.py`, `bp.py` and `fk.py` are GPL-3 ports by Y. Chen, as stated in their headers.
* The data are not redistributed here; they are downloaded at run time from the GPL-3 repositories above, or obtained from the sources listed under the extensions.
* Please cite the original paper, Lellouch et al. (2021) for the data, and Chen et al. (2023a, 2023b) and Yang et al. (2023) for the benchmarks. For the extensions, also cite the dataset sources listed above.
