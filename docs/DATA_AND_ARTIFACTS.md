# Data, external artifacts, and provenance

## Access locations

Student Drive project folder: https://drive.google.com/drive/u/1/folders/1aDG-5gREDsrugp5lgaCS4MANB8DqN6J3

Observed files: `LabelLens_Project2_Existing_Gemini.zip`, `LabelLens_Project2_Training.ipynb`, `best.tflite`, `LabelLens_Detector_Training_Results.zip`, and `best.pt`.

Detector dataset folder: https://drive.google.com/drive/u/1/folders/1ALEb1gnrclOmfTMLrXr44kWtCZAZMRHp . Contains `train`, `valid`, `test`, and `data.yaml`. Drive ZIP download names include a timestamp; the folder name and contents matter more than the generated ZIP filename.

Both original ZIP files were downloaded manually by the user and inspected during repository assembly. Original Gemini source/configuration files are preserved under `archive/drive_gemini_snapshot/`; the current top-level scripts contain the newer project work. Original detector `args.yaml`, full-precision `results.csv`, environment listing, provenance, and seven plots are under `runs/yolo_original_training_20261109/`. The archive import receipt records every member hash and identifies imported files. Intermediate epoch weights and photo montage files remain external; no archive code or checkpoint pickle was executed. Existing sharing permissions were not changed.

## Detector dataset audit

The November 30 downloaded archive contains 431 images / 443 label files. Training has 316 images; the historical notebook excludes 48 reviewed package drawings, leaving 268 real training images. Validation has 62 images / 65 regions, plus 12 orphan labels. The legacy test has 53 images / 64 regions, including one background image. The new audit found no exact file/pixel overlap across splits; product-family separation and historical exposure remain unverified.

November 30 ZIP SHA-256: `ca6fa275939d2b3838da3f15bb7531d6e949187fcd9da43bfc0a2649015acf02`.

Original notebook source ZIP SHA-256: `0c452db139896e69896b1e1ef18bb22b04559f178f54783bb61028e10c74e332`. ZIP hashes differ. Structure/counts match; an original per-file manifest is unavailable, so full identity with the historical release is not established.

Exact supplied app export: 12,180,344 bytes; SHA-256 `aefab54aafa58abfab3383ec2ba26f77879973c03e4ec18d50698db1e94bfbd9`. It matches repository 1's app asset. The newly recovered original `weights/best.pt` checksum matches its saved training provenance (`aa8a290c00eee1aa1f2d4405b63f8504d00bd677fdce0d0da35d8756d0f970a8`). A cryptographic link proving that this checkpoint produced the current LiteRT export remains unavailable. Input float32 NCHW `[1,3,320,320]`; output `[1,5,2100]`. The supplied best checkpoint and evaluated export are included at `artifacts/best.pt` and `artifacts/best.tflite`; intermediate checkpoints remain on Drive.

## Gemini datasets and annotations

The November 13 LabelLens dataset archive is a separate input from the detector dataset. Its nested manifests/schema and crop archives feed the preparation scripts and final evaluation. The original compact training selection had 400 crops. Reviewed v4 runs use 287 and 399 training records with 155 validation inputs. The archived held-out cohort has 86 cases in 12 recorded families, including seven detector misses and 79 available crops. OCR stress uses 30 requests on 16 overlapping held-out photos, not 30 new independent photos.

Sources include FineGrainOCR, GroceryStoreDataset smartphone photographs, group phone captures, and shared project folders. Recorded original compact-selection counts: 87 FineGrainOCR, 31 public supplement, 22 GroceryStoreDataset, 95 group phone captures, and 165 shared-dataset/folder examples. These are source-selection counts, not the final reviewed training split. Preserve image notices and source-specific licenses when distributing photos. The repository does not assign a new license to third-party data or weights.

Structured targets include product name, brand, net size, and date, plus evidence and guidance. Review corrections and split/hash manifests are preserved in `model_dev/` and `runs/`. Assistant-assisted annotation review is not independent human ground truth. Some archived references remain uncertain; strict field matching is reported with that limitation.

## Saved artifact policy

The repository contains code, the original local detector notebook with saved outputs, small run metadata, original predictions, metrics, plots, and the report. Large source images, intermediate checkpoint weights, and raw detector tensors are external. Selected best model files are included under `artifacts/`. Existing full-run `artifact_hashes.json` files may reference omitted files; they remain original provenance receipts. `REPOSITORY_MANIFEST.json` lists exactly the files assembled in this repository with checksums and source information.

No service-account keys, live application tokens, private credential files, Android local settings, or virtual environments belong in this repository. `.env.example` is a placeholder template only.
