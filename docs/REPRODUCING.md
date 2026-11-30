# Reproducing model development

## Environment

Use Python 3.12, install the root `requirements.txt`, and set `PYTHONUTF8=1`. Run module commands from the repository root so `backend` and `model_dev` resolve correctly. GPU training/export dependencies are separate from the desktop evaluation environment. Install them using the notebook cells, not by assuming the desktop environment can export/train YOLO.

## Model A: detector

Open `model_dev/LabelLens_Project2_Training.ipynb` in Colab. Mount the authorized project Drive and inspect its configuration cell before running it. The saved run is `detector_20261109_221929_824895`: YOLOv8n pretrained initialization; Ultralytics 8.4.171; image size 640; batch 8; AdamW initial learning rate 0.001; seed 663; planned 70 epochs; patience 20; completed 52 epochs; selected epoch 32. The saved notebook records the 320px LiteRT export. Re-running training creates a new experiment; it does not reproduce the exact checkpoint bytes automatically.

To collect an existing saved run without retraining, use `model_dev/collect_yolo_results_colab.py` in the mounted Colab environment. Read its arguments with `--help`; its optional legacy test remains off by default.

For the separately evaluated exported app detector, obtain the dataset ZIP and exact model identified in `DATA_AND_ARTIFACTS.md`, then use a new output directory:

```powershell
python -m model_dev.evaluate_yolo_tflite --archive "external_data/dataset.zip" --model "artifacts/best.tflite" --output "local_runs/yolo_export_check"
```

The evaluator audits splits and freezes a protocol before inference. Its model checksum guard identifies the current app export. App metrics use confidence 0.25, NMS IoU 0.45, maximum 20 predictions, and matching IoU 0.50. COCO AP retains scores from 0.001 with maximum 100 predictions and averages IoUs 0.50:0.05:0.95. The legacy test has already been consumed; do not tune its threshold and then present it as a new held-out result. The saved PR arrays and figures avoid repeated inference just to plot the run.

## Gemini data preparation

The preparation stages and reviews are preserved, including historical variants:

1. `prepare_examples.py`: make reviewed example records from source metadata.
2. `prepare_product_run.py`: stage compact archived train/validation data and apply the saved evidence review.
3. `prepare_product_v4.py`: prepare the reviewed v4 candidate and split/hash audit.
4. `prepare_expanded_product_run.py`: add reviewed held-training examples, using the saved fixes and approvals.
5. `export_sft.py`: export image/structured-target examples to tuning JSONL and an upload manifest.

Use `python -m model_dev.<script_name> --help` for exact CLI options. Inputs are external dataset archives or reviewed records, not embedded credentials. Keep train, validation, and held-out products distinct. The historical plans and review JSON files document what was used; do not silently recreate the split from a new random seed.

## Gemini tuning

The controlled v4 runs use the same base `gemini-3.5-flash`, two epochs, adapter size 4, learning-rate multiplier 1.0, and 155 validation records. They differ in reviewed training size: 287 versus 399 examples. Earlier v3 used 400 examples and one epoch; keep that experiment separate.

Authenticate Google Application Default Credentials with your authorized student/project account using the official Google Cloud tools. Upload reviewed tuning JSONL and images to a bucket you control. Then, for a **new paid run**, substitute your actual project and URIs:

```powershell
python -m model_dev.tune_gemini --project YOUR_PROJECT --location us --base-model gemini-3.5-flash --train-uri gs://YOUR_BUCKET/train.jsonl --validation-uri gs://YOUR_BUCKET/validation.jsonl --epochs 2 --adapter-size 4 --learning-rate-multiplier 1.0 --display-name LabelLens-reviewed-v4 --output local_runs/new_tuning_job.json
```

To inspect an existing job instead, pass `--job` with the full saved job resource and a separate output path. Saved completed job responses, actual plans, and loss metrics are under `runs/`. These are historical configurations; current service/model availability depends on authorized cloud access.

## Evaluation

Validation CLI:

```powershell
python -m model_dev.evaluate_gemini --help
```

Use the same reviewed validation inputs, original noisy OCR, v4 policy, and fixed generation settings for base and tuned variants. The saved three-model comparison is under `runs/gemini_product_v4_comparison_20261117/`.

The final evaluation script preserves the historical run directory `runs/gemini_final_evaluation_20261129/` and its frozen code/input hashes. After restoring external crops to the paths in the protocol, `--run` resumes only missing cases and may incur charges. Do not use it to replace saved answers after seeing scores. `--report` recomputes metrics locally from saved predictions and historical validation/loss metadata:

```powershell
$env:PYTHONUTF8 = "1"
python -m model_dev.evaluate_product_final --report
```

Work on a disposable checkout if comparing regenerated summary files with committed summaries. `--prepare` creates a new protocol only when one does not already exist. See the script and frozen protocol for the required November 13 nested archive layout. Never delete the historical protocol just to rerun a more favorable evaluation. Direct model responses in this comparison exclude the deployed evidence-recheck repair.

For the P1/P2/P3 OCR benchmark, use `docs/OCR_BENCHMARK.md` and `python -m model_dev.benchmark_ocr --help`. Its scorer exists, but standardized real-phone benchmark exports have not been supplied.

## Software checks

`python -m unittest discover -s tests` checks data preparation, contracts, recovery, and metric implementation. These tests are software evidence; their pass count is not model accuracy. No phone study or training job runs as part of the unit suite.
