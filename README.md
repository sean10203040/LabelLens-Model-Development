# LabelLens — Model Development (CS663 Project 2)

Repository 2 for model training, Gemini fine-tuning, data preparation, and evaluation.

- **Demonstration video:** https://youtu.be/J9z6X9FVjBY
- **Final presentation:** https://github.com/sean10203040/Cs663Project2/blob/main/docs/LabelLens_Project2_Final_Presentation.pptx
- **Application / backend repository:** https://github.com/sean10203040/Cs663Project2
- **Documentation report:** [LabelLens_Project2_Report.pdf](reports/LabelLens_Project2_Report.pdf)
- **Original student Drive project folder:** https://drive.google.com/drive/u/1/folders/1aDG-5gREDsrugp5lgaCS4MANB8DqN6J3
- **Detector dataset folder:** https://drive.google.com/drive/u/1/folders/1ALEb1gnrclOmfTMLrXr44kWtCZAZMRHp

Drive links retain their existing permissions; the instructor needs authorized access to restricted files. Code and compact saved results are included here. Dataset photos are distributed separately through the project Drive. The supplied best checkpoint and the exact evaluated LiteRT export are included in `artifacts/`.

## Contents

| Path | Purpose |
| --- | --- |
| `model_dev/LabelLens_Project2_Training.ipynb` | Original Colab detector training, validation, and LiteRT export notebook with saved outputs |
| `model_dev/prepare_*.py`, `export_sft.py` | Data staging, reviewed examples, split checks, and supervised fine-tuning JSONL export |
| `model_dev/tune_gemini.py` | Submit or inspect an actual Gemini tuning job |
| `model_dev/product_policy_v4.py` | Frozen v4 extraction policy used for controlled comparisons |
| `model_dev/evaluate_gemini.py` | Paired validation of base and tuned Gemini |
| `model_dev/evaluate_product_final.py` | Three-model archived held-out and OCR-stress evaluation |
| `model_dev/evaluate_yolo_tflite.py` | Audit and evaluate the exact exported detector with COCO and app-threshold metrics |
| `model_dev/benchmark_ocr.py` | P1/P2/P3 OCR scoring; real phone benchmark remains unmeasured |
| `model_dev/*review*.json`, `held_training_fixes_*.json` | Annotation review provenance and applied fixes |
| `backend/` | Shared response contracts, prompts, and gateway modules imported by evaluators and tests |
| `runs/` | Saved plans, job configurations, manifests, predictions, metrics, and figures; original detector CSV/config/provenance included |
| `archive/drive_gemini_snapshot/` | Original Gemini code/configuration snapshot recovered from student Drive; historical, separate from the current scripts |
| `artifacts/` | Verified original `best.pt` checkpoint and exact evaluated app `best.tflite` export |
| `tests/` | Automated contract, preparation, scoring, and evaluator checks |
| `docs/` | Detailed experiment, data review, deployment, and OCR protocol notes |
| `docs/REPRODUCING.md` | Setup, historical configurations, and exact commands |
| `docs/DATA_AND_ARTIFACTS.md` | External datasets, model hashes, provenance, and access requirements |

## Setup and local checks

Use Python 3.12 and run commands from this repository's root:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
python -m unittest discover -s tests
```

The detector training notebook runs separately in Colab with its recorded dependencies. No training is performed by the test command. The backend is included to keep evaluation imports self-contained; the mobile app stays in repository 1.

## Recorded results

| Experiment | Saved result |
| --- | --- |
| YOLO selected checkpoint validation, 62 images / 65 regions, 640px | mAP50 74.7%; mAP50-95 36.2% |
| Exported app detector legacy test, 53 images / 64 regions, 320px | COCO mAP50 54.2%; mAP50-95 18.9% |
| Exported detector at app confidence 0.25, matching IoU 0.50 | Precision 74.1%; recall 31.3%; 20 matched / 7 false / 44 missed regions |
| Gemini paired validation, 155 inputs, all-four-field exact | Base 16.8%; tuned287 21.9%; tuned399 27.1% |
| Gemini archived held-out, 86 cases, all-four-field exact | Base 14.0%; tuned287 12.8%; tuned399 14.0% |

Validation and detector test use different cohorts and representations. The detector test is a legacy split, historical exposure and product-family independence are unverified, and desktop LiteRT/Pillow execution differs from Android. Gemini references have unresolved semantic uncertainty. These scores do not establish reliable end-to-end phone performance. Full protocols and limitations are in the report and run files.

## Reproducibility and project scope

Read [REPRODUCING.md](docs/REPRODUCING.md) and [DATA_AND_ARTIFACTS.md](docs/DATA_AND_ARTIFACTS.md) before running a model job. Cloud tuning or inference requires your own authorized Google Cloud access and may incur charges. Inspect existing jobs with `--job`; avoid submitting duplicates. Keep consumed held-out cohorts out of subsequent tuning.

Historical local/GCS paths are preserved in provenance files. Restore external inputs to the documented run layout, or pass the relevant CLI paths. Selected metadata/figures are committed, while large images and raw tensors are omitted; original full-run hash manifests therefore describe source artifacts, including some files obtained separately.

The demonstration video is linked above. Fresh-product testing, physical-phone timing, and the P1/P2/P3 OCR measurements are separate from the archived model evaluation; standardized results for those remain unreported.

## Recovered original Drive evidence

Both supplied archives were audited and incorporated. See [the import receipt](docs/DRIVE_ARCHIVE_IMPORT.json). The original detector archive adds the 52-row full-precision training CSV, exact configuration, environment listing, provenance, and original plots. Its `best.pt` hash matches the recorded provenance. The archived app export matches the current app TFLite hash. Neither check independently proves checkpoint-to-export lineage.

The included report now records the recovered original training evidence and the repository 2 URL. Model evaluation scores are unchanged.

The additional Drive notebook download has identical source cells to the included training notebook; both copies are preserved. See [supplied-model verification](docs/SUPPLIED_MODELS_VERIFICATION.json) for model checksums and notebook provenance.
