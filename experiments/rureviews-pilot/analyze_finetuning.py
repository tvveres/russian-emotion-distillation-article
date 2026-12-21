"""Independent checks and figures for the matched finetuning ablation."""
import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('results/finetuning');protocol=json.loads((p/'protocol.json').read_text());runs=json.loads((p/'metrics.json').read_text());preds=json.loads((p/'predictions.json').read_text());summary=json.loads((p/'summary.json').read_text());baseline=json.loads(Path('results/metrics.json').read_text())
labels=['joy','sadness','surprise','fear','anger'];seeds=protocol['seeds'];modes=['frozen_head','full_finetune'];names=['Только выходной слой','Дообучение энкодера и слоя']
rows=json.loads(Path('results/sample.json').read_text());teacher={r['id']:r for r in map(json.loads,Path('results/teacher.jsonl').read_text().splitlines())};test=[r for r in rows if r['split']=='test' and teacher[r['id']]['valid']];yy=np.array([[int(l in teacher[r['id']]['labels']) for l in labels] for r in test])
for file,key in [('results/sample.json','sample_sha256'),('results/teacher.jsonl','teacher_sha256')]:assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==protocol[key]
for run,pr in zip(runs,preds):
 assert (run['mode'],run['seed'])==(pr['mode'],pr['seed'])
 assert [r['id'] for r in pr['rows']]==[r['id'] for r in test]
 assert np.array_equal(np.array([r['reference'] for r in pr['rows']]),yy)
 pp=np.array([r['prediction'] for r in pr['rows']]);prob=np.array([r['probabilities'] for r in pr['rows']]);assert np.array_equal(pp,prob>=run['threshold'])
 for key,actual in [('macro_f1',f1_score(yy,pp,average='macro',zero_division=0)),('micro_f1',f1_score(yy,pp,average='micro',zero_division=0)),('exact_match',accuracy_score(yy,pp))]:assert abs(actual-run[key])<1e-12
 hist=json.loads((p/f"{run['mode']}-{run['seed']}-history.json").read_text());best=max(hist,key=lambda h:h['validation_macro_f1']);assert (best['epoch'],best['threshold'])==(run['best_epoch'],run['threshold'])
 assert (run['embedding_weight_l2_change']==0) if run['mode']=='frozen_head' else (run['embedding_weight_l2_change']>0)
# Paired bootstrap over test reviews; averaging fixed selected runs, NOT a CI over retraining.
allp={mode:[np.array([r['prediction'] for r in pr['rows']]) for pr in preds if pr['mode']==mode] for mode in modes};rng=np.random.default_rng(42);diffs=[]
for _ in range(2000):
 ids=rng.integers(0,len(yy),len(yy));scores={mode:np.mean([f1_score(yy[ids],v[ids],average='macro',zero_division=0) for v in allp[mode]]) for mode in modes};diffs.append(scores[modes[1]]-scores[modes[0]])
comparison={'delta_mean_macro_f1':summary[modes[1]]['macro_f1']['mean']-summary[modes[0]]['macro_f1']['mean'],'paired_object_bootstrap_mean_delta_95ci':np.quantile(diffs,[.025,.975]).tolist(),'note':'Fixed three selected models per variant; resampled 65 test objects. Training variability shown separately as sample SD, n=3.'};(p/'comparison.json').write_text(json.dumps(comparison,indent=2))
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13, 'legend.fontsize': 12,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.axisbelow': True, 'axes.edgecolor': '#a0a9b0',
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
    'xtick.major.pad': 7, 'ytick.major.pad': 7,
})
colors = ['#336896', '#27715e']


def save(fig, filename):
    for ax in fig.axes:
        ax.grid(axis='y', color='#e1e6ea')
        ax.yaxis.set_major_formatter(lambda y, pos: f'{y:g}'.replace('.', ','))
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(p / filename, dpi=210, bbox_inches='tight', pad_inches=.11)
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for mode, name, c in zip(modes, names, colors):
    histories = [json.loads((p/f'{mode}-{seed}-history.json').read_text()) for seed in seeds]
    x = np.arange(1, 9)
    for ax, key in zip(axes, ['train_loss', 'validation_macro_f1']):
        vals = np.array([[e[key] for e in h] for h in histories])
        ax.plot(x, vals.mean(0), marker='o', label=name, c=c, lw=2)
        ax.fill_between(x, vals.min(0), vals.max(0), alpha=.16, color=c)
        ax.set_xlabel('Эпоха')
        ax.set_xticks(x)
axes[0].set_title('Потери при обучении', fontsize=14)
axes[1].set_title('Макро-F1 на проверочной выборке', fontsize=13)
axes[1].set_ylim(0, 1)
save(fig, 'learning_curves.png')

fig, ax = plt.subplots(figsize=(8.6, 3.95))
x = np.arange(3)
for i, (mode, name, c) in enumerate(zip(modes, names, colors)):
    vals = np.array([[r[key] for key in ['macro_f1', 'micro_f1', 'exact_match']]
                     for r in runs if r['mode'] == mode])
    means, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
    centers = x + (i-.5)*.39
    ax.bar(centers, means, width=.36, color=c, alpha=.86, label=name)
    ax.errorbar(centers, means, yerr=sd, fmt='none', ecolor='#242424', capsize=5)
    for shift, scores in zip([-.09, 0, .09], vals):
        ax.scatter(centers+shift, scores, color='#202020', edgecolors='white', s=32, zorder=4)
    for j, v in enumerate(means):
        ax.text(centers[j], max(vals[:, j].max(), v+sd[j])+.04,
                f'{v:.3f}'.replace('.', ','), ha='center', fontsize=12)
ax.set_xticks(x, ['Макро-F1', 'Микро-F1', 'Полное совпадение'])
ax.set_ylim(0, 1)
save(fig, 'finetuning_comparison.png')
print('VERIFIED: 6 runs, unchanged data, validation-only epoch selection, encoder weights changed only in full finetune.');print(json.dumps(summary,ensure_ascii=False,indent=2));print(comparison)
