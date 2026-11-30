"""Run inside the existing Colab notebook to download its saved YOLO evidence.

Does not train. Test inference is disabled by default. Preserve the original
training run; missing artifacts are reported rather than manufactured.
"""
from pathlib import Path
import hashlib
import json
import zipfile

RUN_LEGACY_TEST = False
RUN_DIR = Path('/content/drive/MyDrive/LabelLens_Project2/detector_20261109_221929_824895')
if not RUN_DIR.exists():
    from google.colab import drive
    drive.mount('/content/drive')
checkpoint = RUN_DIR/'weights/best.pt'
if not checkpoint.is_file():
    raise FileNotFoundError(f'Matching checkpoint not found: {checkpoint}. Select the actual completed run folder.')
provenance_path = RUN_DIR/'labellens_provenance.json'
if provenance_path.is_file():
    expected = json.loads(provenance_path.read_text(encoding='utf-8')).get('best_sha256')
    if expected and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError('Checkpoint differs from the original run provenance; do not evaluate it as the same model.')
if RUN_LEGACY_TEST:
    from ultralytics import YOLO
    dataset = Path('/content/LabelLensTraining/data/baseline/real_data.yaml')
    if not dataset.is_file():
        raise FileNotFoundError('Prepare the same audited dataset using the notebook before test inference; no retraining is required.')
    tested = YOLO(str(checkpoint)).val(data=str(dataset),split='test',imgsz=640,device=0,
                                     project=str(RUN_DIR.parent),name=RUN_DIR.name+'_legacy_test',exist_ok=False)
    print('Legacy test result, not certified unseen-product performance:',tested.results_dict)
destination=Path('/content/LabelLens_Completed_Detector_Evidence.zip')
included=[]
with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as bundle:
    for file in sorted(RUN_DIR.rglob('*')):
        if not file.is_file():continue
        if file.suffix.lower() not in {'.pt','.csv','.yaml','.yml','.json','.png','.jpg','.jpeg','.txt'}:continue
        if file.name.startswith('.') or file.name.lower() in {'credentials.json','token.json'}:continue
        relative=file.relative_to(RUN_DIR).as_posix()
        bundle.write(file,'training/'+relative)
        included.append({'path':'training/'+relative,'bytes':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
    exported=Path('/content/labellens_android_export/best.tflite')
    if exported.is_file():
        bundle.write(exported,'android_export/best.tflite')
        included.append({'path':'android_export/best.tflite','bytes':exported.stat().st_size,'sha256':hashlib.sha256(exported.read_bytes()).hexdigest()})
    if RUN_LEGACY_TEST:
        for file in sorted(Path(tested.save_dir).rglob('*')):
            if file.is_file():bundle.write(file,'legacy_test/'+file.relative_to(tested.save_dir).as_posix())
    bundle.writestr('collection_manifest.json',json.dumps({'original_run':str(RUN_DIR),'test_requested':RUN_LEGACY_TEST,'artifacts':included},indent=2))
print('Checkpoint SHA256:',hashlib.sha256(checkpoint.read_bytes()).hexdigest())
print('Created',destination)
from google.colab import files
files.download(str(destination))
