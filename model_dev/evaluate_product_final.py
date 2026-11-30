"""Freeze and evaluate the three existing Gemini variants on archived held-out cases.

Uses original references, never sends targets to a model, and never tunes or deploys.
The OCR stress cohort reuses held-out photos and is reported separately.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import mimetypes
from pathlib import Path
import time
import zipfile

from backend.contracts import parse_reading
from backend.product_tools import api_base_url, generation_settings
from model_dev.evaluate_gemini import summarize, values, normalized
from model_dev.product_policy_v4 import PROMPT_VERSION, make_prompt
from model_dev.report_product_run import paired

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/gemini_final_evaluation_20261129'
MODELS = {
    'base': 'gemini-3.5-flash',
    'tuned287': 'projects/1056598944825/locations/us/endpoints/1005182326205841408',
    'tuned399': 'projects/1056598944825/locations/us/endpoints/2142341232116891648',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def target(flat):
    assert set(flat) == {'product_name', 'brand', 'size', 'best_by'}
    assert all(v is None or isinstance(v, str) for v in flat.values())
    return {'product_name': flat['product_name'], 'brand': flat['brand'],
            'key_attributes': {'size': flat['size'], 'best_by': flat['best_by']}}


def prepare(archive):
    if (RUN / 'protocol.json').exists():
        raise ValueError('Frozen protocol already exists; use --run or --report, without preparing again')
    with zipfile.ZipFile(archive) as outer:
        name = next(n for n in outer.namelist() if n.endswith('00_LabelLens_Manifests_and_Schema.zip'))
        with zipfile.ZipFile(io.BytesIO(outer.read(name))) as meta:
            splits = {s: [json.loads(l) for l in meta.read('manifests/' + s + '.jsonl').decode('utf-8-sig').splitlines() if l.strip()]
                      for s in ('train', 'validation', 'held_out', 'ocr_stress')}
        overlaps = {}
        for left, right in [('train', 'held_out'), ('validation', 'held_out')]:
            overlaps[left + '_vs_' + right] = {}
            for key in ('product_family', 'image_sha256', 'source_photo_sha256'):
                common = {r[key] for r in splits[left] if r.get(key)} & {r[key] for r in splits[right] if r.get(key)}
                overlaps[left + '_vs_' + right][key] = len(common)
                assert not common, (left, right, key)
        images = {}
        image_zip = next(n for n in outer.namelist() if n.endswith('LabelLens_Images_held_out_01.zip'))
        with zipfile.ZipFile(io.BytesIO(outer.read(image_zip))) as payload:
            for rows in (splits['held_out'], splits['ocr_stress']):
                for row in rows:
                    if not row.get('image'):
                        assert row.get('stage_failure'), row
                        continue
                    name = row['image']
                    assert name.startswith('images/held_out/') and '..' not in Path(name).parts
                    data = payload.read(name)
                    assert digest(data) == row['image_sha256'], name
                    images[name] = data
        for name, data in images.items():
            path = RUN / 'dataset' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        hashes = {}
        counts = {}
        for source, cohort in [('held_out', 'test'), ('ocr_stress', 'ocr_stress')]:
            rows = []
            for r in splits[source]:
                row = {'example_id': r['request_id'], 'source_id': r['id'], 'product_group': r['product_family'],
                       'condition': r['condition'], 'crop': r['image'], 'image_sha256': r.get('image_sha256'),
                       'ocr_text': r['ocr_text'], 'target': target(r['target']), 'stage_failure': r.get('stage_failure'),
                       'stress_field': r.get('stress_field'), 'split': cohort}
                rows.append(row)
            assert len(rows) == len({r['example_id'] for r in rows})
            path = RUN / 'dataset' / (cohort + '.jsonl')
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            hashes[cohort] = digest(path.read_bytes())
            counts[cohort] = {'cases': len(rows), 'images_available': sum(bool(r['crop']) for r in rows),
                              'families': len({r['product_group'] for r in rows}), 'conditions': dict(Counter(r['condition'] for r in rows))}
    assert counts['test']['cases'] == 86 and counts['test']['images_available'] == 79
    assert counts['ocr_stress']['cases'] == 30
    protocol = {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'project': 'spatial-thinker-512218-b0',
        'models': MODELS, 'selected_before_test': 'tuned399',
        'selection_basis': 'Existing deployed selection and November 17 paired validation; no selection based on this test.',
        'prompt_version': PROMPT_VERSION, 'instruction_sha256': digest(make_prompt('').encode()),
        'generation_settings': generation_settings('gemini-3.5-flash'), 'records_sha256': hashes,
        'counts': counts, 'overlap_counts': overlaps,
        'source_archive': str(archive), 'source_archive_sha256': digest(archive.read_bytes()),
        'processing': 'One direct model response; common strict JSON/evidence validator; no image recheck or field recovery.',
        'scoring': 'Case and whitespace normalized exact match, original frozen references. Invalid and no-crop cases fail accuracy.',
        'primary_cohort': '86 archived held-out cases including seven detector misses; 79 available crops reported separately.',
        'secondary_cohort': '30 OCR stress requests reusing held-out photos; never pooled as independent new test photos.',
        'reference_review': 'Archived references retained; no independent human adjudication is claimed. Validation sensitivity excludes previously flagged cases without changing labels.',
        'retries': 'At most two retries for HTTP 429/500/502/503/504 or connection/timeouts, identical input. No retries for incorrect answers or contract rejection.',
        'max_workers': 3, 'planned_initial_model_calls': 327, 'max_calls_with_transient_retries': 981,
        'code_sha256': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in [Path(__file__), ROOT/'backend/contracts.py', ROOT/'backend/product_tools.py', ROOT/'model_dev/product_policy_v4.py']},
        'app_or_training_changes': False,
    }
    save(RUN / 'protocol.json', protocol)
    print(json.dumps({'frozen_protocol': str(RUN/'protocol.json'), 'counts': counts, 'overlaps': overlaps}, indent=2))


def transient(error):
    code = getattr(error, 'code', None)
    return code in {429, 500, 502, 503, 504} or any(s in type(error).__name__.lower() for s in ('timeout', 'connection', 'connecterror', 'readerror', 'remoteprotocolerror'))


def evaluate():
    from google import genai
    from google.genai import types
    protocol = json.loads((RUN/'protocol.json').read_text())
    assert protocol['models'] == MODELS
    assert protocol['instruction_sha256'] == digest(make_prompt('').encode())
    assert protocol['generation_settings'] == generation_settings('gemini-3.5-flash')
    for file, expected in protocol['code_sha256'].items():
        assert digest((ROOT/file).read_bytes()) == expected, ('Changed frozen code', file)
    clients = {}
    for label in MODELS:
        region = 'global' if label == 'base' else 'us'
        options = {'api_version': 'v1', 'timeout': 60000, 'retry_options': types.HttpRetryOptions(attempts=1)}
        if api_base_url(region): options['base_url'] = api_base_url(region)
        clients[label] = genai.Client(vertexai=True, project=protocol['project'], location=region, http_options=types.HttpOptions(**options))

    def predict(cohort, label, r):
        started = time.perf_counter()
        row = {k: r[k] for k in ('example_id', 'source_id', 'product_group', 'condition', 'target', 'stage_failure', 'stress_field')}
        row.update({'cohort': cohort, 'model': MODELS[label], 'variant': label, 'prediction': None, 'attempts': []})
        data = (RUN/'dataset'/r['crop']).read_bytes() if r['crop'] else None
        if data: assert digest(data) == r['image_sha256']
        prompt = make_prompt(r['ocr_text'])
        row['input_sha256'] = digest(json.dumps({'image_sha256': digest(data) if data else None, 'prompt': prompt}, sort_keys=True).encode())
        if not data:
            row['error_category'] = 'upstream_no_crop'
            row['error'] = r['stage_failure']
            row['elapsed_ms'] = 0
            return row
        parts = [types.Part.from_bytes(data=data, mime_type=mimetypes.guess_type(r['crop'])[0]), types.Part.from_text(text=prompt)]
        for attempt in range(3):
            call_started = time.perf_counter()
            try:
                response = clients[label].models.generate_content(model=MODELS[label], contents=[types.Content(role='user', parts=parts)], config=types.GenerateContentConfig(**protocol['generation_settings']))
                row['attempts'].append({'attempt': attempt+1, 'status': 'response', 'elapsed_ms': (time.perf_counter()-call_started)*1000})
                row['raw_response'] = response.text or ''
                if response.usage_metadata: row['usage_metadata'] = response.usage_metadata.model_dump(mode='json', exclude_none=True)
                try:
                    row['prediction'] = parse_reading(row['raw_response'], r['ocr_text']).model_dump()
                except Exception as error:
                    row['error'] = str(error)
                    row['error_category'] = 'response_contract'
                break
            except Exception as error:
                retryable = transient(error)
                row['attempts'].append({'attempt': attempt+1, 'status': 'api_error', 'retryable': retryable, 'error': str(error)[:2000], 'elapsed_ms': (time.perf_counter()-call_started)*1000})
                if retryable and attempt < 2:
                    time.sleep(2*(attempt+1))
                    continue
                row['error'] = str(error)[:2000]
                row['error_category'] = 'api_error'
                break
        row['elapsed_ms'] = (time.perf_counter()-started)*1000
        return row

    try:
        for cohort in ('test', 'ocr_stress'):
            path = RUN/'dataset'/(cohort+'.jsonl')
            assert digest(path.read_bytes()) == protocol['records_sha256'][cohort]
            records = read_rows(path)
            existing = {label: read_rows(RUN/cohort/(label+'_predictions.jsonl')) if (RUN/cohort/(label+'_predictions.jsonl')).exists() else [] for label in MODELS}
            tasks = []
            for r in records:
                for label in MODELS:
                    done = {x['example_id'] for x in existing[label]}
                    assert len(done) == len(existing[label])
                    assert done.issubset({x['example_id'] for x in records})
                    if r['example_id'] not in done: tasks.append((cohort, label, r))
            completed = sum(map(len, existing.values()))
            print(f'{cohort}: {completed}/{len(records)*3} saved; {len(tasks)} cases pending', flush=True)
            (RUN/cohort).mkdir(exist_ok=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(predict, *task) for task in tasks]
                for future in as_completed(futures):
                    row = future.result()
                    with (RUN/cohort/(row['variant']+'_predictions.jsonl')).open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row, ensure_ascii=False)+'\n')
                    completed += 1
                    if completed % 15 == 0 or completed == len(records)*3: print(f'{cohort}: {completed}/{len(records)*3}', flush=True)
    finally:
        for client in clients.values(): client.close()


def metrics(rows):
    result = summarize(rows)
    for field in result['fields'].values():
        p, r = field['precision'], field['recall']
        field['f1'] = 2*p*r/(p+r) if p is not None and r is not None and p+r else 0.0
    result['error_categories'] = dict(Counter(r['error_category'] for r in rows if r.get('error_category')))
    result['model_calls'] = sum(len(r.get('attempts', [])) for r in rows)
    result['additional_calls'] = sum(max(0, len(r.get('attempts', []))-1) for r in rows)
    return result


def report():
    protocol = json.loads((RUN/'protocol.json').read_text())
    result = {'protocol': protocol, 'cohorts': {}}
    for cohort in ('test', 'ocr_stress'):
        count = protocol['counts'][cohort]['cases']
        data = {label: sorted(read_rows(RUN/cohort/(label+'_predictions.jsonl')), key=lambda r:r['example_id']) for label in MODELS}
        for label, rows in data.items():
            assert len(rows) == len({r['example_id'] for r in rows}) == count, (cohort, label)
        block = {'all_cases': {label: metrics(rows) for label, rows in data.items()},
                 'available_crops': {label: metrics([r for r in rows if r.get('error_category') != 'upstream_no_crop']) for label, rows in data.items()},
                 'paired_all_cases': {a+'_vs_'+b: paired(data[b], data[a]) for a, b in [('tuned287','base'), ('tuned399','base'), ('tuned399','tuned287')]},
                 'by_condition': {c: {label: metrics([r for r in rows if r['condition'] == c]) for label, rows in data.items()} for c in sorted({r['condition'] for r in data['base']})}}
        result['cohorts'][cohort] = block
    # Re-score saved validation uniformly with today's frozen validator. Original results remain untouched.
    old = ROOT/'runs/gemini_product_v4_comparison_20261117'
    refs = {r['example_id']: r for r in read_rows(ROOT/'runs/gemini_product_v4_reviewed287_e2_20261117/validation_inputs/examples.jsonl')}
    review = json.loads((ROOT/'model_dev/product_error_review_20261115.json').read_text())
    flagged = {c['example_id'] for c in review['cases'] if any(d['category'] in ('reference_review', 'uncertain', 'wording_or_scope', 'formatting') for d in c['field_disagreements'])}
    rescored = {}
    for label in MODELS:
        rows = read_rows(old/label/'effective_predictions.jsonl')
        for r in rows:
            assert r['target'] == refs[r['example_id']]['target']
            r['prediction'] = None
            try:
                r['prediction'] = parse_reading(r.get('raw_response', ''), refs[r['example_id']]['ocr_text']).model_dump()
                r.pop('error', None)
            except Exception as error:
                r['error'] = str(error)
                r['error_category'] = 'response_contract' if r.get('raw_response') else 'api_error'
        rescored[label] = rows
        path = RUN/'validation_revalidated'/(label+'_predictions.jsonl')
        path.parent.mkdir(exist_ok=True)
        path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    result['validation'] = {
        'original_frozen_scores': json.loads((old/'three_model_comparison.json').read_text())['after_service_retries'],
        'current_validator_scores': {label: metrics(rows) for label, rows in rescored.items()},
        'reference_sensitivity': {'excluded_ids': sorted(flagged), 'rule': 'Exclude entire validation cases previously flagged for reference review, uncertainty, wording/scope, or formatting in the Nov 15 triage. No reference value changed; this is a sensitivity diagnostic, not an unbiased replacement benchmark.',
                                  'scores': {label: metrics([r for r in rows if r['example_id'] not in flagged]) for label, rows in rescored.items()}}}
    loss_path = ROOT/'runs/gemini_product_v4_reviewed399_e2_20261117/loss_metrics_check/metrics.json'
    losses = read_rows(loss_path)
    result['training_loss399'] = {name: [r for r in losses if r['metric_name'] == name] for name in ('/train_total_loss', '/eval_total_loss')}
    save(RUN/'results.json', result)
    artifacts = {str(p.relative_to(RUN)): digest(p.read_bytes()) for p in sorted(RUN.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'}
    save(RUN/'artifact_hashes.json', artifacts)
    for cohort, block in result['cohorts'].items():
        print(cohort, json.dumps({k: {'n': v['examples'], 'valid': v['valid_response_rate'], 'all_fields': v['all_field_accuracy'], 'calls': v['model_calls']} for k,v in block['all_cases'].items()}))
    print('Results saved:', RUN/'results.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.prepare: prepare(args.prepare)
    if args.run: evaluate()
    if args.report: report()
