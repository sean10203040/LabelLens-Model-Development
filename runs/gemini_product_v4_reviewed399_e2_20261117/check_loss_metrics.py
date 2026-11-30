import json
from pathlib import Path
from urllib.parse import quote

import google.auth
from google.auth.transport.requests import AuthorizedSession

credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
session = AuthorizedSession(credentials)
url = 'https://aiplatform.us.rep.googleapis.com/v1/projects/1056598944825/locations/us/tuningJobs/4968016846268661760'
response = session.get(url, timeout=60)
print('Tuning job HTTP:', response.status_code)
response.raise_for_status()
job = response.json()
folder = Path(__file__).parent / 'loss_metrics_check'
folder.mkdir(exist_ok=True)
(folder / 'job_api_response.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in job.items() if k not in ['tuningDataStats', 'supervisedTuningSpec']}, indent=2))
uri = job.get('gcsMetricsUri')
if uri:
    bucket, name = uri[5:].split('/', 1)
    response = session.get('https://storage.googleapis.com/storage/v1/b/' + bucket + '/o/' + quote(name, safe='') + '?alt=media', timeout=60)
    print('Metrics HTTP:', response.status_code)
    response.raise_for_status()
    (folder / 'metrics.json').write_text(response.text, encoding='utf-8')
    print('Metrics saved:', folder / 'metrics.json')
    print(response.text[:16000])
session.close()
