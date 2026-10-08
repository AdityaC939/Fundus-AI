# FundusAI FPGA Precision Study — Project Brief

## What this project is
A hardware extension of **FundusAI**, my retinal disease screening tool. It tests how far the model's
arithmetic can be reduced (8-bit, 6-bit, 4-bit; posit vs integer vs FP8) before it starts missing disease,
and verifies the low-precision arithmetic on a real FPGA.

**Research question:** How far can FundusAI's arithmetic precision be cut before it loses diagnostic
sensitivity, and does that loss differ by disease (e.g. glaucoma vs DR)?

The answer is not known in advance. That is the point. Report whatever the data shows.

## The model
- EfficientNetV2-S, 4 classes: Normal / Diabetic Retinopathy / Cataract / Glaucoma.
- Imported from **Hugging Face**. The fine-tuned weights are NOT in the GitHub repo.
- **Found:** weights repo `ACH2026/fundus-ai-weights`; backend Space `ACH2026/fundus-ai`
  (`static/config.js`). `python/scripts/download_weights.py` fetches both. See PLAN.md for status.
- GitHub repo (AdityaC939) is only the static website deployed on Vercel:
  `index.html`, `app.html`, `static/`, `vercel.json`. No backend, no weights file.
- **First task:** search `app.html` and `static/` for the Hugging Face model ID
  (a string like `username/model-name`), an API URL, `model.json`, `loadLayersModel`,
  `onnx`, or `fetch(`. Then download the weights (`model.safetensors` / `pytorch_model.bin` /
  TF.js files) with `huggingface_hub` and load the model in Python.
- Confirm the model is the fine-tuned 4-class fundus model (not a generic ImageNet backbone)
  by reproducing the baseline accuracy on the test set.
- Test images are on my desktop. Copy them into `data/test/` in this folder.
  Never use the test set for tuning.

## Hardware (budget ₹1,000, no soldering iron)
- **Sipeed Tang Nano 1K** (Gowin GW1NZ-LV1): 1,152 LUT4, 864 flip-flops, ~72 Kbit block RAM,
  27 MHz clock, onboard RGB LED, USB-C for programming only (USB-JTAG, **no USB-UART**).
- Pin headers ship unsoldered and I cannot solder, so the design must **not** need any external
  wiring or a data link. Everything is checked on-chip and reported by the LED.
- Only other item: a USB-C data cable.

## FPGA design (no-solder, self-checking)
One multiply-accumulate (MAC) unit per number format, each built as a **separate bitstream**
(1,152 LUTs cannot hold all of them; separate builds also give clean per-format resource reports):
- int8, 32-bit accumulator
- posit8 (es = 2, Posit Standard 2022), 128-bit quire
- FP8 E4M3 (and E5M2 if it fits), wider accumulator

Two self-tests per bitstream:
1. **Exhaustive multiplier test:** counter sweeps all 65,536 (256×256) input pairs; results folded
   into a CRC. Python computes the same CRC from the golden reference. Match = every multiply proven correct.
2. **Real FundusAI layer data:** Python extracts activations + weights from several conv layers
   (early / middle / late), quantizes them, writes `.hex` files with expected dot-product results.
   Verilog loads them with `$readmemh`. A script rebuilds/reflashes with new batches.

Output: RGB LED green = all match, red = mismatch (optionally blink the mismatch count).
Debug in simulation using the exact same `.hex` files.

## Software emulation (the headline result)
- Run the full test set with weights/activations in: FP32 baseline, int8, int6, int4,
  posit8, FP8 E4M3, FP8 E5M2.
- Record overall accuracy AND per-disease sensitivity/specificity for each.
- Plots: sensitivity per disease vs bit-width/format; LUT/FF cost per format.

## Tools (all free)
- FPGA: Gowin EDA (education edition) OR Yosys + nextpnr-himbaechel + Apicula;
  flash with Gowin Programmer or `openFPGALoader -b tangnano1k file.fs`.
- Simulation: Icarus Verilog or Verilator, GTKWave.
- Python: PyTorch (+ timm or transformers, whichever matches the HF model), huggingface_hub,
  SoftPosit (posit golden model), PyTorch float8 dtypes (`float8_e4m3fn`, `float8_e5m2`),
  qtorch or custom fake-quantization for low-bit ints, NumPy, Matplotlib.
- Google Colab free GPU is fine for the emulation runs.

## Suggested folder layout
```
data/test/          test images (Normal, DR, Cataract, Glaucoma)
python/             model loading, emulation, layer extraction, hex generation, CRC golden model
rtl/                Verilog: mac_int8.v, mac_posit8.v, mac_fp8.v, crc.v, top.v
sim/                testbenches
results/            CSVs, plots, resource reports
```

## Order of work
1. Find and download the HF weights; reproduce baseline accuracy.
2. Software emulation across all formats → per-disease results.
3. Python golden models + CRC for each format.
4. Verilog: start with an LED blink, then int8 MAC + exhaustive CRC test, in simulation first.
5. Flash, confirm green LED. Then posit8, then FP8.
6. Real layer data via `$readmemh`.
7. Collect resource reports; write up.

## Constraints and honesty rules
- Never image real people's eyes. Only dataset images.
- FPGA LUT costs are not the same as custom-chip (ASIC) costs. Compare formats *relative to each
  other on the same chip*; don't make absolute claims about AI hardware.
- No energy measurements (board power is dominated by the USB chip and regulators).
- Prior work to cite and differ from: Deep Positron (Carmichael et al., 2019), PACoGen (Jaiswal & So).
- If something fails or surprises, record it. That is part of the result.
- I am new to Verilog: explain hardware concepts as we go and keep modules small and testable.
