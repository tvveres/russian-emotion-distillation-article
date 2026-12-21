import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
p=Path('results');m=json.loads((p/'metrics.json').read_text());a=json.loads((p/'analysis.json').read_text());audit=json.loads((p/'label_audit.json').read_text());records=json.loads((p/'test_predictions.json').read_text())
labels=['joy','sadness','surprise','fear','anger'];names=['Радость','Грусть','Удивление','Страх','Гнев']
y=np.array([[l in r['teacher']['labels'] for l in labels] for r in records]);pw=np.array([[l in r['tfidf_word'] for l in labels] for r in records]);pb=np.array([[l in r['rubert_frozen'] for l in labels] for r in records]);rng=np.random.default_rng(42);d=[]
for _ in range(2000):
 idx=rng.integers(0,len(y),len(y));d.append(f1_score(y[idx],pb[idx],average='macro',zero_division=0)-f1_score(y[idx],pw[idx],average='macro',zero_division=0))
a['paired_bootstrap_rubert_minus_word_95ci']=np.quantile(d,[.025,.975]).tolist();(p/'analysis.json').write_text(json.dumps(a,ensure_ascii=False,indent=2))
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13, 'legend.fontsize': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.axisbelow': True,
    'axes.edgecolor': '#a0a9b0', 'xtick.major.size': 0, 'ytick.major.size': 0,
    'xtick.major.pad': 7, 'ytick.major.pad': 7, 'legend.frameon': False,
})
keys = ['tfidf_word', 'tfidf_char', 'rubert_frozen']
titles = ['Словесный TF-IDF', 'Символьный TF-IDF', 'ruBERT']
colors = ['#336896', '#d08347', '#27715e']


def save(fig, filename):
    fig.savefig(p / filename, dpi=210, bbox_inches='tight', pad_inches=.11)
    plt.close(fig)


def fraction(x, pos):
    return f'{x:g}'.replace('.', ',')


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#e1e6ea', linewidth=.85)
    if axis == 'y':
        ax.yaxis.set_major_formatter(fraction)


# Count accepted and rejected responses from the same saved sample.
rows = json.loads((p / 'sample.json').read_text())
valid = {r['id']: r['valid'] for r in map(json.loads, (p / 'teacher.jsonl').read_text().splitlines())}
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
for ax, field, groups, title in [
    (axes[0], 'split', [('train', 'Обучение'), ('val', 'Проверка'), ('test', 'Тест')],
     'Части выборки'),
    (axes[1], 'sentiment', [('positive', 'Положит.'), ('neutral', 'Нейтр.'), ('negative', 'Отрицат.')],
     'Исходная тональность'),
]:
    good, bad = [], []
    for key, _ in groups:
        flags = [valid[r['id']] for r in rows if r[field] == key]
        good.append(sum(flags))
        bad.append(len(flags) - sum(flags))
    assert sum(good) == audit['valid_total'] and sum(bad) == audit['invalid_total']
    x = np.arange(len(groups))
    ax.bar(x, good, color=colors[2], width=.72, label='Приняты')
    ax.bar(x, bad, bottom=good, color='#b65440', width=.72, label='Исключены')
    for i, (g, b) in enumerate(zip(good, bad)):
        ax.text(i, g / 2, str(g), ha='center', va='center', color='white')
        ax.annotate(str(b), (i, g+b), xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', color='#983a26')
    ax.set_xticks(x, [label for _, label in groups], fontsize=12)
    ax.set_ylim(0, max(g+b for g,b in zip(good,bad))*1.18)
    ax.set_title(title, fontsize=14)
    grid(ax)
axes[0].set_ylabel('Число отзывов')
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2)
fig.tight_layout(rect=(0, 0, 1, .9))
save(fig, 'filtering.png')

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8.6, 3.65))
for j, (split, title) in enumerate([('train', 'Обучение'), ('val', 'Проверка'), ('test', 'Тест')]):
    part = audit['per_split'][split]
    values = [100*part['counts'][l]/part['valid'] for l in labels]
    ax.bar(x+(j-1)*.25, values, .25, label=f"{title} ({part['valid']})", color=colors[j])
ax.set_xticks(x, names)
ax.set_ylim(0, 80)
ax.set_ylabel('Доля отзывов, %')
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=3)
grid(ax)
save(fig, 'label_distribution.png')

fig, ax = plt.subplots(figsize=(8.6, 3.2))
values = [m[k]['macro_f1'] for k in keys]
ax.barh(titles, values, color=colors, height=.54)
ax.invert_yaxis()
ax.set_xlim(0, .86)
ax.set_xlabel('Макро-F1 относительно меток Qwen')
for i, (v, k) in enumerate(zip(values, keys)):
    lo, hi = m[k]['bootstrap_macro_f1_95ci']
    ax.errorbar(v, i, xerr=[[v-lo], [hi-v]], fmt='none', ecolor='#222', capsize=5)
    ax.text(hi+.018, i, f'{v:.3f}'.replace('.', ','), va='center')
ax.axvline(a['baselines']['constant_prevalence_tuned']['macro_f1'], ls='--', lw=2,
           c='#833336', label='Постоянные метки с подбором порога')
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1))
ax.xaxis.set_major_formatter(fraction)
grid(ax, 'x')
save(fig, 'agreement.png')

fig, ax = plt.subplots(figsize=(8.6, 3.7))
for j, k in enumerate(keys):
    ax.bar(x+(j-1)*.25, [m[k]['per_label'][l]['f1'] for l in labels], .25,
           label=titles[j], color=colors[j])
ax.set_xticks(x, [f'{name}\n({audit["per_split"]["test"]["counts"][l]})'
                  for name, l in zip(names, labels)])
ax.set_ylim(0, 1)
ax.set_ylabel('F1-мера')
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=3, columnspacing=1.1)
grid(ax)
save(fig, 'per_emotion.png')

fig, ax = plt.subplots(figsize=(8.6, 3.7))
med = [a['word_char_timing'][k]['median_seconds']*1000 for k in keys]+[a['teacher_latency_median_seconds']*1000]
p95 = [a['word_char_timing'][k]['p95_seconds']*1000 for k in keys]+[a['teacher_latency_p95_seconds']*1000]
ypos = np.arange(4)
ax.hlines(ypos, med, p95, color='#777', lw=2)
ax.scatter(med, ypos, color=colors[2], label='Медиана', s=65, zorder=3)
ax.scatter(p95, ypos, color='#b65440', marker='|', s=190, linewidth=2.2,
           label='95-й перцентиль', zorder=3)
for i, v in enumerate(med):
    ax.annotate(f'{v:.2f}'.replace('.', ','), (v, i), xytext=(0, 8),
                textcoords='offset points', ha='center', fontsize=12)
ax.set_yticks(ypos, titles + ['Qwen'])
ax.set_xscale('log')
ax.set_xlim(.2, 1200)
ax.set_ylim(3.5, -.8)
ax.set_xticks([.2, 1, 10, 100, 1000], ['0,2', '1', '10', '100', '1000'])
ax.minorticks_off()
ax.set_xlabel('Время обработки одного отзыва, мс')
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=2)
grid(ax, 'x')
save(fig, 'latency.png')
