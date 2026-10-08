# FundusAI FPGA Precision Study: plan and status

**Research question.** How far can FundusAI's arithmetic precision be cut (8 → 6 → 4 bits;
integer vs posit vs small float) before it loses diagnostic sensitivity, and does the loss
differ by disease (glaucoma vs diabetic retinopathy)?

This file has the steps in order, what is already built and verified, and the analysis rules,
fixed *before* any real result exists so the data can't steer them.

---

## Where things are

| Thing | Location |
|---|---|
| Fine-tuned weights | Hugging Face model repo **`ACH2026/fundus-ai-weights`** (CREST deck, slide 1). Not in GitHub. |
| Deployed backend (model class, class order, CLAHE settings) | Hugging Face Space **`ACH2026/fundus-ai`** (`static/config.js` → `https://ACH2026-fundus-ai.hf.space`) |
| Dataset | Kaggle `gunavenkatdoddi/preprocessed-eye-diseases-fundus-images` |
| Published baseline to reproduce | 633 test images, 95.42 % accuracy, confusion matrix in `python/fundus/common.py` (copied from the deck figure) |

The five images attached to the request were the original project's **result figures**
(confusion matrix, per-class metrics, Grad-CAM, calibration). They are not training or test
images. The confusion matrix from them is now the reference the baseline must match. You
still need to copy the 633 test images into `data/test/<class>/`.

---

## Status

**Built and verified (no weights needed):**

| Part | Check | Result |
|---|---|---|
| Number formats: int4/6/8, posit4/6/8 (es=2, Posit Standard 2022), OCP FP8 E4M3/E5M2, FP6 E3M2/E2M3, FP4 E2M1 | posit decode and rounding vs the reference **SoftPosit** C library (all codes plus ~50k values incl. every rounding boundary); FP8 vs **PyTorch** `float8_e4m3fn`/`float8_e5m2` | bit-exact, 18 unit tests pass |
| Verilog multipliers: int8, posit8, FP8 E4M3, FP8 E5M2 | all 65,536 input pairs vs Python golden model (Icarus Verilog) | 0 mismatches, all 4 formats |
| Full self-test design (`rtl/selftest_top.v`) | simulated end to end, including real-network-shaped dot products (K = 9 … 960, depthwise, classifier) | GREEN, all 4 formats |
| Negative controls | fault-injected multiplier, corrupted expected value | both turn the LED RED, all 4 formats |
| Tang Nano 1K builds (yosys → nextpnr → gowin_pack) | fit, route, meet 27 MHz timing | all 4 fit: int8 1055/1152 LUT, posit8 737, E4M3 542, E5M2 531; Fmax 43–88 MHz |
| Emulation + statistics pipeline | end-to-end smoke run with a random-weight stand-in model | runs; BN folding exact per block (unit test) |
| Emulation vs hardware arithmetic | FP32-emulated dot products vs exact quire/Kulisch/int32 sum | max relative difference ~1e-7 (random-weight run; repeat on real weights) |

**First hardware observation** (`results/resources_components.csv`): on this FPGA the int8
multiplier is the most expensive (**333 LUT**), about twice posit8 (**165**) and FP8 (**~138**),
because posit/FP8 only multiply 4-bit significands. The ranking holds with a second synthesis
mapping (Booth). Small differences (±15 LUT) move between synthesis runs and should not be
read as real.

**Blocked here:** this cloud environment's network policy blocks `huggingface.co` and
`kaggle.com`, so the weights and images could not be downloaded in this session. Step 1 is a
single command on your machine or in Colab (or allow those domains in the environment's
network settings).

---

## Steps

Every command runs from the repo root. Install once:
`pip install -r requirements.txt` (Python 3.10–3.13).

### Step 1: get the model and prove it is the right one (gate; nothing else counts until it passes)
1. `python python/scripts/download_weights.py`: downloads the weights repo and the Space's
   source code into `weights/` (git-ignored) and prints the architecture name, class order,
   CLAHE call and weights file it finds in the deployed code.
   (`huggingface-cli login` first if either repo is private.)
2. Compare what it prints with the defaults in `python/fundus/model.py` (`DEFAULT_ARCH`,
   `CLASSES`, head layout) and `python/fundus/data.py` (CLAHE clip/grid). Fix any difference,
   **from the code, not by trial and error on the test set**.
3. `python python/scripts/inspect_checkpoint.py weights/hf_weights/<file>`: shows the tensors
   and confirms the checkpoint loads.
4. Copy the 633 test images into `data/test/Normal|Diabetic_Retinopathy|Cataract|Glaucoma/`.
5. `python python/scripts/baseline.py`. **Pass = confusion matrix identical to the published
   one** (or within 3 images, with the cause written down). It also checks that BatchNorm
   folding leaves every prediction unchanged.
   If it fails: the script hints at a class-order permutation; other causes are the CLAHE
   settings, `--arch tf_efficientnetv2_s` vs `efficientnetv2_s`, `--ema`, or a different test split.

### Step 2: calibration set (no test images)
`python python/scripts/make_calibration_set.py --dataset-root <kaggle folder>`
Takes 32 images per class from the Kaggle data, excluding exact copies **and** near-duplicates
of test images. It also reports how many test images have a near-duplicate elsewhere in the
dataset. Write that number down: it is a leakage check on the published accuracy.

### Step 3: software emulation (the headline result)
`python python/scripts/emulate.py` (CPU ≈ 1 h; Colab GPU much faster)
then `python python/scripts/emulate.py --ablations` and `python python/scripts/analyze.py`.
Outputs: `results/emulation.csv`, per-image probabilities in `results/probs/`, figures in
`results/figures/`, `results/summary.txt`.

### Step 4: hardware, simulation first
1. `python python/scripts/run_sim.py`: must print `ALL PASS` (4 checks × 4 formats).
2. `python fpga/build.py` then `python fpga/component_report.py` → bitstreams + resource CSVs.

### Step 5: flash and look at the LED, one format at a time (int8 → posit8 → FP8)
`openFPGALoader -b tangnano1k build/int8/selftest_int8.fs` (loads to SRAM; power-cycle clears it).
- You should see **red, green, blue** once (≈0.6 s each). If the order differs, swap the pin
  numbers in `fpga/tangnano1k.cst`. This proves the LED wiring before you trust it.
- Then **steady green** = both tests passed. **Red blinks** in groups: 1 = multiplier CRC wrong,
  2 = layer data wrong, 3 = both. **Blue that stays on** = design stuck.
- **Negative control, once per format:** `python fpga/build.py --fmt int8 --fault`, flash
  `build/int8_fault/selftest_int8_fault.fs` → must blink red ×1. A green LED only means
  something if you have seen the same design go red.
- Photograph/video each result for the write-up.

### Step 6: real FundusAI layer data on the chip
`python python/scripts/extract_layers.py --seed 0` then
`python fpga/build.py --layers results/layer_data/<fmt>.npz`, simulate (`run_sim.py --fmt <fmt> --layers …`), flash.
Repeat with `--seed 1, 2, …` for more batches (one ROM image holds ~9 dot products from 7
layers: stem, early fused conv, middle 1×1, depthwise 3×3, squeeze-excite, conv_head, classifier).
`results/layer_data/emulation_vs_exact.json` records how close the emulation's FP32 sum is to
the exact hardware sum on real data.

### Step 7: write-up
Results tables/figures, LED photos, resource tables, and the limitations below. Cite and
contrast with Deep Positron (Carmichael et al., 2019) and PACoGen (Jaiswal & So).

### Suggested schedule (short timeline)
| Day | Work |
|---|---|
| 1 | Step 1 (gate) + Step 2 |
| 2 | Step 3 runs (Colab), Step 4 locally |
| 3 | Step 5: flash all formats, negative controls, photos |
| 4 | Step 6: real layer batches |
| 5–6 | Analysis + write-up |

---

## Analysis rules (fixed before seeing any result)

**Never tuned on the test set:** formats, scaling rules, calibration images, layer choices,
seeds and the margin below are all fixed now. Calibration uses non-test images only.

**Configurations** (`python/fundus/quantsim.py`, `default_configs`): FP32; int8/6/4 (per-channel
weights, per-tensor activations); posit8/6/4 native and with a power-of-two per-tensor scale;
FP8 E4M3/E5M2, FP6 E3M2/E2M3, FP4 E2M1, native (saturating) and amax-scaled. Weights **and**
activations of every conv/linear layer are quantized; BatchNorm is folded first. All are
reported; none is singled out as "best" using test data.

**Primary outcome:** per-disease sensitivity change vs FP32 on the same images, with a 95 %
stratified paired bootstrap CI (10,000 resamples, seed 0) and an exact McNemar test (Holm-corrected
across the 4 classes).

**Decision rule:** a configuration *preserves diagnostic sensitivity* if, for **every** disease,
the lower CI bound of the sensitivity change is above **−3 percentage points** (about 5 of
~150 images per class). The *precision floor* of a family is the smallest bit width that
still passes.

**Disease question:** for each configuration, the CI of (Δ sensitivity glaucoma − Δ sensitivity DR),
and the same for the true-class probability (a continuous measure, more sensitive with only
~150 images per class). "Glaucoma is more fragile" is claimed only if that CI excludes 0.

**Secondary:** accuracy, macro F1, specificity, agreement with FP32, KL divergence, DR→Normal
and Glaucoma→Normal miss counts; ablations (weights only / activations only / first and last
layers kept FP32) to explain *where* any loss comes from.

**Statistical power, stated up front:** ~150 images per class means one image ≈ 0.7 points of
sensitivity. Small differences between formats will not be distinguishable, and the write-up
must say "no detectable difference" rather than "no difference".

---

## Limitations to state in the write-up
- One public dataset, one model, ~633 test images; no external validation.
- Emulation computes the quantized dot products in FP32. The FPGA proves the exact sum, and
  `extract_layers.py` measures the gap (~1e-7 relative). Nonlinearities (SiLU, sigmoid),
  pooling and residual adds stay FP32 in the emulation.
- FPGA LUT counts compare formats *relative to each other on this chip*; they are not ASIC
  costs and support no absolute claims about AI hardware. Only the multipliers are compared
  like-for-like: the int8 accumulator is a parallel 32-bit adder, the posit/FP8 accumulators
  are bit-serial (chosen to fit the 1,152-LUT device), so accumulator costs are not comparable.
- No energy or speed claims (board power is dominated by the USB chip and regulators; the
  self-test is deliberately serial).
- Synthesis results vary by ±~15 LUT between runs/contexts.
- If the baseline reproduces "within 3 images" rather than exactly, say so and why.

## Repository layout
```
CLAUDE.md, PLAN.md      brief and this plan
python/fundus/          formats, golden models, model loading, preprocessing, emulation, metrics, hex writer
python/scripts/         download_weights, inspect_checkpoint, baseline, make_calibration_set,
                        emulate, analyze, extract_layers, gen_selftest, run_sim
python/tests/           unit tests (pytest), SoftPosit cross-check harness
rtl/                    Verilog: multipliers, decoders, accumulators, CRC, self-test top
sim/                    testbenches (exhaustive multiplier, full design)
fpga/                   pin constraints, build script, component resource report
results/                CSVs and figures (FPGA resource tables already filled in)
data/, weights/, build/ git-ignored
```
The website files (`index.html`, `app.html`, `static/`, `vercel.json`) are untouched;
`.vercelignore` keeps the study folders out of the Vercel deployment.

## Running the tests
```
cd python && python -m pytest -q tests          # format + model unit tests
SOFTPOSIT_DIR=<SoftPosit source with libsoftposit.a> python -m pytest -q tests   # + SoftPosit cross-check
python python/scripts/run_sim.py                # hardware simulation, needs Icarus Verilog
```
The `softposit` pip package does not build on Python 3.13; the cross-check compiles the
SoftPosit C sources directly (see `python/tests/softposit_harness.c`).
