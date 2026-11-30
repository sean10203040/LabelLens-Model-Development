import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from PIL import Image

run=Path('runs/yolo_tflite_legacy_test_20261130')
out=run/'figures';out.mkdir(exist_ok=True)
rows=[json.loads(line) for line in (run/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
m=json.loads((run/'metrics.json').read_text())
arrays=np.load(run/'coco_precision_recall.npz')
p=arrays['precision'][0,:,0,0,2]
plt.rcParams.update({'font.size':14})
fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
ax.plot(arrays['recall_thresholds'],np.maximum(0,p),label=f"COCO PR curve, AP50 {m['coco_ap']['map50']:.1%}",linewidth=2,color='#176859')
point=m['app_threshold_iou50']
ax.scatter([point['recall']],[point['precision']],color='#d97706',s=65,label='App threshold 0.25',zorder=4)
ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.04))
ax.grid(alpha=.2);ax.legend(fontsize=12)
fig.savefig(out/'test_precision_recall.png',dpi=180);plt.close(fig)
complete=[r for r in rows if r['app_iou50']['tp'] and not r['app_iou50']['fp'] and not r['app_iou50']['fn']]
complete.sort(key=lambda r:max(x['iou'] for x in r['app_iou50']['matches']),reverse=True)
misses=[r for r in rows if r['gt_boxes_xyxy'] and not r['app_predictions']]
misses.sort(key=lambda r:sum((b[2]-b[0])*(b[3]-b[1]) for b in r['gt_boxes_xyxy'])/(r['width']*r['height']),reverse=True)
false=[r for r in rows if r['app_iou50']['fp']]
false.sort(key=lambda r:max(p['score'] for p in r['app_predictions']),reverse=True)
chosen=[('Matched region',complete[0]),('Another matched region',complete[1]),('Missed region',misses[0]),('False positive or loose box',false[0])]
fig,axes=plt.subplots(2,2,figsize=(10,8.4),layout='constrained')
examples=[]
for i,((title,r),ax) in enumerate(zip(chosen,axes.flat),1):
    image=Image.open(run/r['archive_path']).convert('RGB')
    ax.imshow(image)
    for b in r['gt_boxes_xyxy']:
        ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='#0284c7',linewidth=2))
    for pred in r['app_predictions']:
        b=pred['box_xyxy'];ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='#ea580c',linewidth=2))
        ax.text(b[0],b[1],f"{pred['score']:.2f}",fontsize=9,color='white',backgroundcolor='#9a3412',va='bottom')
    c=r['app_iou50'];ax.set_title(f"{title}\n{Path(r['archive_path']).name}\nTP {c['tp']}  FP {c['fp']}  FN {c['fn']}",fontsize=12)
    ax.axis('off')
    examples.append({'title':title,'image':r['archive_path'],'counts':{k:c[k] for k in ('tp','fp','fn')}})
fig.legend(handles=[Patch(facecolor='none',edgecolor='#0284c7',label='Reference box'),Patch(facecolor='none',edgecolor='#ea580c',label='Prediction at score >= 0.25')],loc='outside lower center',ncol=2,fontsize=12)
fig.savefig(out/'test_success_failure_examples.png',dpi=180);plt.close(fig)
(out/'examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
print('Saved test PR curve and four annotated examples.')
