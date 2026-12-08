# ECE1512 Project B: Instruction for report experiments reproduction

This project contains JPEG artifact restoration and a compact RDVQ-inspired learned image codec. This guide describes the files 

## Environment setup

The working environment of the report uses Windows, Python 3.13.7, PyTorch 2.9.0+cu128, torchvision 0.24.0+cu128, and an NVIDIA RTX 5070. The package snapshot is `requirements.txt`.

From the submission root in PowerShell:

From this folder, create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```
Open each notebook **from its own module folder**

## Dataset installation

Open each notebook from its module directory. Both expect `data_1um_bicubic` one directory above it. Set `PROJECT_DIR` or `DATA_ROOT` explicitly if necessary.
Download images from https://huggingface.co/datasets/LeonYe/ADPPatches and extract data to folder `data_1um_bicubic`

## Reproduce JPEG restoration results

1. Open `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` and run setup/configuration and the function-definition cells in order.
2. For evaluation of supplied weights, set `TRAIN_MODELS = False`. Retain `runs/spatial_only/best.pt` and `history.json`.
3. Match the report's crop sizes, quality factors, and architecture. The currently saved configuration uses 256x256 crops, batch size 16, 32 channels, five convolution layers, seed 42, and training/test qualities `[10, 20, 30, 40, 50]`. Verify the submitted run's `config.json` if reproducing a different experiment.
4. Execute the correctness checks, training-driver definitions, and the experiment cell. With `TRAIN_MODELS = False`, this loads history rather than retraining.
5. Run checkpoint loading, evaluation, plots, and qualitative comparisons. Results are written under `runs/results/`; rerunning can replace existing result files, so evaluate a working copy if retaining the submitted outputs.
6. To retrain, set `TRAIN_MODELS = True` and run in order. The supplied configuration uses three epochs, L1 reconstruction loss, AdamW with learning rate 0.0002 and weight decay 0.0001, and cosine annealing. The checkpoint is selected by highest restored validation PSNR. Use a separate output folder to retain previous results.

## Reproduce a DNN run without retraining

1. Open `dnn_compression_notebook/DNN_Compression_Student.ipynb`. Run setup and configuration. Match `MODEL_CONFIG` to the intended checkpoint; the saved notebook currently uses width 64, latent dimension 16, one level, codebook size 64, and straight-through quantization. Other saved runs can differ.
2. Run the completed soft-quantization definition, Step 3 checks, PSNR/SSIM definitions, and metric-binding/check cell.
3. In Step 5 set `REUSE_CHECKPOINT` to the desired run's `best.pt`, using a portable path, for example `OUTPUT_ROOT / 'YOUR_RUN_DIRECTORY' / 'best.pt'`. Run the cell. It loads the model and history rather than training. Its model-configuration assertion must pass. This cell rewrites `data_protocol.json`, so use a working copy if preserving original files.
4. Keep `RUN_SWEEP = False` unless intentionally retraining ablations. The supplied Step 5 recreates the loaders; reproduce the exact subset recorded in the run's protocol.
5. Run Step 7 with `SELECTED_CHECKPOINT = RUN_DIR / 'best.pt'`. It reports hard-quantized test metrics.
6. Run Step 8 to encode/decode actual streams and regenerate JPEG comparison tables and plots. Run the following codeword-distribution cell to count assignments across the entire test loader. These operations write into the selected run's comparison directory.

## Retraining and controlled ablations

Set `REUSE_CHECKPOINT = None` to train a fresh model. Match the architecture, seed, sample budget, epochs, learning rate, rate weight, and warm-start policy for the chosen experiment. Step 5 writes a new timestamped run directory. The checkpoint is selected by lowest hard-validation `MSE + rate_weight * estimated_bpp`.

For rate-weight and codebook-size ablations, change one factor per study and keep the remaining experimental policy fixed. Run each selected checkpoint through the same validation/test protocol and Step 8. Combine each run's DNN entry from `jpeg_comparison/summary.json` into PSNR-versus-BPP and SSIM-versus-BPP plots. The existing comparison function plots one DNN checkpoint at a time, not all ablation checkpoints automatically.

The seed helper seeds Python, NumPy, PyTorch, and CUDA, but does not enforce deterministic GPU algorithms. Fresh training can differ numerically between runs or environments; reproducing saved-checkpoint evaluation is the preferred way to verify reported results.
