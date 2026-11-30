"""Audit a YOLO archive and evaluate the exact packaged 320px TFLite detector.

No training or cloud calls. Uses COCO AP and separately measures the app's fixed
confidence/NMS operating point. Desktop interpolation/runtime are documented.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import statistics
import time
import zipfile

import numpy as np
from PIL import Image

SIZE = 320
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp'}
ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def annotations(text, width, height):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(map(math.isfinite, values)):
            raise ValueError('Annotation must contain five finite values')
        cls, x, y, w, h = values
        if cls != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError('Expected class 0 and normalized, positive boxes')
        boxes.append([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
    return boxes


def ious(box, boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    left = np.maximum(np.asarray(box[:2]), boxes[:, :2])
    right = np.minimum(np.asarray(box[2:]), boxes[:, 2:])
    intersection = np.prod(np.maximum(0, right-left), axis=1)
    area = np.prod(np.maximum(0, np.asarray(box[2:])-box[:2]))
    other = np.prod(np.maximum(0, boxes[:, 2:]-boxes[:, :2]), axis=1)
    return intersection / np.maximum(area+other-intersection, 1e-12)


def letterbox(image):
    width, height = image.size
    # Android Math.round for positive sizes, rather than Python ties-to-even.
    gain = min(SIZE/width, SIZE/height)
    rw, rh = int(math.floor(width*gain+.5)), int(math.floor(height*gain+.5))
    left, top = (SIZE-rw)//2, (SIZE-rh)//2
    resized = np.asarray(image.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.uint8)
    pixels = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    pixels[top:top+rh, left:left+rw] = resized
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, (width, height, rw, rh, left, top)


def decode(raw, geometry, threshold, maximum, nms_iou=.45):
    width, height, rw, rh, left, top = geometry
    raw = np.asarray(raw)
    assert raw.shape == (5, 2100)
    scores = raw[4]
    keep = np.isfinite(raw).all(axis=0) & (scores >= threshold) & (scores <= 1) & (raw[2] > 0) & (raw[3] > 0)
    pred = raw[:, keep]
    cx, cy, bw, bh = pred[:4]*SIZE
    boxes = np.column_stack(((cx-bw/2-left)*width/rw, (cy-bh/2-top)*height/rh,
                             (cx+bw/2-left)*width/rw, (cy+bh/2-top)*height/rh))
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    adequate = (boxes[:, 2]-boxes[:, 0] >= 2) & (boxes[:, 3]-boxes[:, 1] >= 2)
    boxes, scores = boxes[adequate], pred[4, adequate]
    order = np.argsort(-scores, kind='stable')
    selected = []
    while len(order) and len(selected) < maximum:
        index = int(order[0]);selected.append(index)
        remaining = order[1:]
        order = remaining[ious(boxes[index], boxes[remaining]) <= nms_iou]
    return [{'box_xyxy': boxes[i].astype(float).tolist(), 'score': float(scores[i])} for i in selected]


def fixed_match(predictions, truth, threshold=.5):
    unmatched = set(range(len(truth)))
    matches = []
    for i, pred in enumerate(predictions):
        if not unmatched:
            break
        candidates = sorted(unmatched)
        overlap = ious(pred['box_xyxy'], [truth[j] for j in candidates])
        at = int(np.argmax(overlap))
        if overlap[at] >= threshold:
            gt = candidates[at];unmatched.remove(gt)
            matches.append({'prediction': i, 'ground_truth': gt, 'iou': float(overlap[at])})
    return {'tp': len(matches), 'fp': len(predictions)-len(matches), 'fn': len(truth)-len(matches), 'matches': matches}


def prepare(archive, model, output):
    output.mkdir(parents=True, exist_ok=True)
    audit = {'archive': str(archive.resolve()), 'archive_sha256': sha(archive.read_bytes()),
             'scope': 'Current Drive folder release; matches notebook counts but the re-created ZIP hash differs from the historical ZIP. Historical per-file manifest unavailable.',
             'splits': {}, 'orphans': [], 'orientation_tags': Counter(), 'test_bounds_warnings': []}
    manifests = [];pixel_hashes = defaultdict(lambda: defaultdict(list));byte_hashes = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        assert len(names) == len(set(names)), 'Duplicate archive members'
        image_names = [n for n in names if Path(n).suffix.lower() in IMAGE_EXT]
        assert len(image_names) == 431, 'Unexpected dataset release'
        print('Auditing 431 images and their annotations...', flush=True)
        for number, name in enumerate(sorted(image_names), 1):
            parts = PurePosixPath(name).parts
            assert len(parts) == 4 and parts[0] == 'dataset' and parts[1] in ('train','valid','test') and parts[2] == 'images'
            assert '..' not in parts
            split = parts[1];label = str(PurePosixPath('dataset')/split/'labels'/(Path(name).stem+'.txt'))
            assert label in names, name
            data = z.read(name);label_data = z.read(label)
            with Image.open(io.BytesIO(data)) as source:
                orientation = source.getexif().get(274, 1)
                audit['orientation_tags'][str(orientation)] += 1
                image = source.convert('RGB')
                width, height = image.size
                pixel = sha(f'{width},{height}:'.encode()+image.tobytes())
            truth = annotations(label_data.decode('utf-8-sig'), width, height)
            byte = sha(data)
            byte_hashes[split][byte].append(name);pixel_hashes[split][pixel].append(name)
            row = {'archive_path': name, 'label_path': label, 'split': split, 'width': width, 'height': height,
                   'image_sha256': byte, 'pixel_sha256': pixel, 'label_sha256': sha(label_data), 'gt_boxes_xyxy': truth,
                   'exif_orientation': orientation}
            manifests.append(row)
            if split == 'test':
                for dest, content in [(name, data), (label, label_data)]:
                    path = output/dest;path.parent.mkdir(parents=True, exist_ok=True);path.write_bytes(content)
                for b in truth:
                    if b[0] < 0 or b[1] < 0 or b[2] > width or b[3] > height:
                        audit['test_bounds_warnings'].append({'image': name, 'box': b})
            if number % 75 == 0:print('Audited', number, '/431', flush=True)
        for split in ('train','valid','test'):
            rows = [r for r in manifests if r['split'] == split]
            orphan = [n for n in names if n.startswith('dataset/'+split+'/labels/') and n.endswith('.txt') and not any(Path(r['archive_path']).stem == Path(n).stem for r in rows)]
            audit['orphans'].extend(orphan)
            audit['splits'][split] = {'images': len(rows), 'matched_labels': len(rows), 'orphan_labels': len(orphan),
                                      'instances': sum(len(r['gt_boxes_xyxy']) for r in rows), 'background_images': sum(not r['gt_boxes_xyxy'] for r in rows)}
        audit['overlap_counts'] = {}
        for a,b in [('train','test'),('valid','test'),('train','valid')]:
            audit['overlap_counts'][a+'_vs_'+b] = {
                'identical_image_bytes': len(set(byte_hashes[a]) & set(byte_hashes[b])),
                'identical_rgb_pixels': len(set(pixel_hashes[a]) & set(pixel_hashes[b]))}
        save(output/'dataset_audit.json', audit)
        assert all(not value for comparison in audit['overlap_counts'].values() for value in comparison.values()), 'Exact split leakage detected'
        assert audit['splits']['test']['images'] == 53
        assert len(audit['orphans']) == 12 and all('/valid/labels/grocery_aug_' in n for n in audit['orphans'])
        assert audit['orientation_tags'] == {'1':431}, 'EXIF orientation needs an explicit annotation-coordinate review'
    save(output/'image_manifest.json', manifests)
    frozen = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'archive_sha256': audit['archive_sha256'],
              'model': str(model.resolve()), 'model_sha256': sha(model.read_bytes()), 'model_bytes': model.stat().st_size,
              'script_sha256': sha(Path(__file__).read_bytes()), 'test_images':53, 'legacy_test':True,
              'input':'FP32 RGB NCHW [1,3,320,320], 114 letterbox padding, normalized /255',
              'preprocessing':'Stored image-pixel coordinates; Pillow bilinear resize; Android positive half-up rounding and exact integer padding/scaling. Not bit-identical Android Canvas rendering.',
              'app_operating_point':{'score_threshold':.25,'nms_iou':.45,'max_detections':20,'match_iou':.5},
              'ap_operating_point':{'score_floor':.001,'nms_iou':.45,'max_detections':100,'iou_thresholds':[round(.5+.05*i,2) for i in range(10)],'recall_points':101,'scorer':'pycocotools COCOeval'},
              'independence_limit':'Legacy split with possible prior historical exposure; exact image/pixel disjointness does not establish product-family independence.',
              'runtime':{'python':platform.python_version(),'system':platform.platform(),'ai_edge_litert':importlib.metadata.version('ai-edge-litert'),'pycocotools':importlib.metadata.version('pycocotools'),'numpy':np.__version__,'threads':2},
              'device_timing':False,'training_performed':False,
              'references':['https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py','https://developers.google.com/edge/litert']}
    save(output/'protocol.json', frozen)
    return audit, [r for r in manifests if r['split']=='test']


def evaluate(archive, model, output):
    from ai_edge_litert.interpreter import Interpreter
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if (output/'predictions.jsonl').exists():
        raise ValueError('Results already exist; use a new output directory rather than overwrite test evidence')
    audit, records = prepare(archive, model, output)
    interpreter = Interpreter(model_path=str(model), num_threads=2)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    assert inp['shape'].tolist()==[1,3,320,320] and out['shape'].tolist()==[1,5,2100]
    assert inp['dtype']==out['dtype']==np.float32
    # One zero-valued warmup is excluded from measured inference durations.
    interpreter.set_tensor(inp['index'], np.zeros((1,3,320,320), dtype=np.float32));interpreter.invoke()
    rows=[];coco_gt={'info':{},'images':[],'annotations':[],'categories':[{'id':1,'name':'product_name'}]};coco_pred=[];annotation_id=0
    raw_folder=output/'raw_outputs';raw_folder.mkdir(exist_ok=True)
    for image_id, record in enumerate(records, 1):
        started=time.perf_counter()
        image=Image.open(output/record['archive_path']).convert('RGB')
        tensor,geometry=letterbox(image)
        interpreter.set_tensor(inp['index'], tensor)
        inference_started=time.perf_counter();interpreter.invoke()
        inference_ms=(time.perf_counter()-inference_started)*1000
        raw=interpreter.get_tensor(out['index'])[0]
        assert np.isfinite(raw).all()
        np.savez_compressed(raw_folder/(Path(record['archive_path']).stem+'.npz'),prediction=raw)
        app=decode(raw, geometry, .25, 20)
        ap=decode(raw, geometry, .001, 100)
        matched=fixed_match(app, record['gt_boxes_xyxy'])
        row={'image_id':image_id,**record,'app_predictions':app,'ap_predictions':ap,'app_iou50':matched,
             'inference_ms':inference_ms,'desktop_total_ms':(time.perf_counter()-started)*1000}
        rows.append(row)
        with (output/'predictions.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
        width,height=image.size
        coco_gt['images'].append({'id':image_id,'width':width,'height':height,'file_name':record['archive_path']})
        for box in record['gt_boxes_xyxy']:
            x,y,x2,y2=box;annotation_id+=1
            coco_gt['annotations'].append({'id':annotation_id,'image_id':image_id,'category_id':1,'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':0})
        for pred in ap:
            x,y,x2,y2=pred['box_xyxy'];coco_pred.append({'image_id':image_id,'category_id':1,'bbox':[x,y,x2-x,y2-y],'score':pred['score']})
        if image_id%10==0 or image_id==53:print('Inferred',image_id,'/53',flush=True)
    save(output/'coco_ground_truth.json',coco_gt);save(output/'coco_predictions.json',coco_pred)
    coco=COCO();coco.dataset=coco_gt;coco.createIndex()
    predictions=coco.loadRes(coco_pred) if coco_pred else COCO()
    if not coco_pred:predictions.dataset={'images':coco_gt['images'],'categories':coco_gt['categories'],'annotations':[]};predictions.createIndex()
    evaluation=COCOeval(coco,predictions,'bbox');evaluation.evaluate();evaluation.accumulate();evaluation.summarize()
    tp,fp,fn=[sum(r['app_iou50'][key] for r in rows) for key in ('tp','fp','fn')]
    precision=tp/(tp+fp) if tp+fp else 0.0;recall=tp/(tp+fn) if tp+fn else 0.0
    metrics={'images':len(rows),'gt_instances':annotation_id,'background_images':sum(not r['gt_boxes_xyxy'] for r in rows),
             'coco_ap':{'map50_95':float(evaluation.stats[0]),'map50':float(evaluation.stats[1]),'ap75':float(evaluation.stats[2]),'ar100':float(evaluation.stats[8])},
             'app_threshold_iou50':{'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0,
                                   'positive_images_with_any_match':sum(bool(r['app_iou50']['tp']) for r in rows),
                                   'images_with_no_detection':sum(not r['app_predictions'] for r in rows)},
             'desktop_timing':{'median_inference_ms':statistics.median(r['inference_ms'] for r in rows),'median_total_ms':statistics.median(r['desktop_total_ms'] for r in rows),'phone_measurement':False},
             'audit':audit,'limitations':['Legacy split; historical exposure cannot be ruled out.','No verified product-family grouping for the detector split.','Desktop Pillow/LiteRT runtime differs from Android Canvas and app runtime.','640px checkpoint validation and 320px TFLite legacy-test scores are different settings and cohorts.','No physical-phone OCR or accessibility benchmark is implied.']}
    # Save full 101-point precision arrays so PR plots require no repeated inference.
    np.savez_compressed(output/'coco_precision_recall.npz',precision=evaluation.eval['precision'],recall_thresholds=evaluation.params.recThrs,iou_thresholds=evaluation.params.iouThrs)
    save(output/'metrics.json',metrics)
    save(output/'artifact_hashes.json',{str(p.relative_to(output)):sha(p.read_bytes()) for p in output.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps({k:v for k,v in metrics.items() if k not in ('audit','limitations')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=ROOT/'app/src/main/assets/best.tflite')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/yolo_tflite_legacy_test_20261130')
    args=parser.parse_args();evaluate(args.archive,args.model,args.output)
