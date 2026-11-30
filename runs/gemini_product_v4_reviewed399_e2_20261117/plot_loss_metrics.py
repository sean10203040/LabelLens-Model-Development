import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(__file__).parent / 'loss_metrics_check'
rows = [json.loads(line) for line in (folder / 'metrics.json').read_text().splitlines() if line.strip()]
with (folder / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
    writer = csv.DictWriter(stream, fieldnames=['step', 'wall_time_seconds', 'metric_name', 'value'])
    writer.writeheader()
    writer.writerows(rows)
fig, ax = plt.subplots(figsize=(10, 5.8), layout='constrained')
for metric, label, color, marker in [('/train_total_loss', 'Training loss (27 measurements)', '#2563eb', '.'), ('/eval_total_loss', 'Validation loss (3 measurements)', '#d97706', 'o')]:
    points = sorted([r for r in rows if r['metric_name'] == metric], key=lambda r:r['step'])
    ax.plot([r['step'] for r in points], [r['value'] for r in points], label=label, color=color, marker=marker, linewidth=2)
ax.set(title='Gemini fine-tuning loss | 399 training examples, 2 epochs', xlabel='Training step', ylabel='Loss')
ax.set_xlim(1, 27)
ax.set_ylim(bottom=0)
ax.set_xticks([1, 5, 10, 15, 17, 20, 25, 27])
ax.grid(alpha=0.2)
ax.legend()
fig.supxlabel('Job 4968016846268661760 | Validation measured at steps 1, 17, 27; lines connect recorded points.', fontsize=9)
fig.savefig(folder / 'loss_curves.png', dpi=180)
fig.savefig(folder / 'loss_curves.pdf')
print(folder / 'loss_curves.png')
