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
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False});colors=['#6688a0','#326b56']
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for mode,name,c in zip(modes,names,colors):
 histories=[json.loads((p/f'{mode}-{seed}-history.json').read_text()) for seed in seeds];x=np.arange(1,9)
 for ax,key in zip(axes,['train_loss','validation_macro_f1']):
  vals=np.array([[e[key] for e in h] for h in histories]);ax.plot(x,vals.mean(0),marker='o',label=name,c=c);ax.fill_between(x,vals.min(0),vals.max(0),alpha=.15,color=c);ax.set_xlabel('Эпоха');ax.set_xticks(x)
axes[0].set_ylabel('Средняя взвешенная BCE на train');axes[0].set_title('Ход обучения',loc='left');axes[1].set_ylabel('Macro-F1 совпадения с Qwen на validation');axes[1].set_title('Выбор эпохи по validation',loc='left');axes[1].set_ylim(0,1);axes[0].legend(fontsize=9)
fig.text(.02,.015,'Линии — среднее трёх seed; области — минимум и максимум. Порог каждой эпохи выбран только на validation.',fontsize=9);fig.tight_layout(rect=(0,.06,1,1));fig.savefig(p/'learning_curves.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(11,4.6));titles=['Macro-F1','Micro-F1','Полное совпадение']
for ax,key,title in zip(axes,['macro_f1','micro_f1','exact_match'],titles):
 for i,(mode,name,c) in enumerate(zip(modes,names,colors)):
  vals=[r[key] for r in runs if r['mode']==mode];mean=np.mean(vals);sd=np.std(vals,ddof=1);ax.bar(i,mean,width=.65,color=c,alpha=.8);ax.errorbar(i,mean,yerr=sd,c='#222',capsize=4);ax.scatter(np.array([-.12,0,.12])+i,vals,c='#222',s=14,zorder=4);ax.text(i,max(vals)+.045,f'{mean:.3f}',ha='center',fontsize=11)
 ax.set_title(title,loc='left');ax.set_xticks([0,1],['Только слой','С энкодером']);ax.set_ylim(0,1)
fig.suptitle('Одинаковые 65 тестовых отзывов; сравнение с метками Qwen',x=.02,ha='left',fontsize=13);fig.text(.02,.015,'Точки — три отдельных seed; полосы — ±1 стандартное отклонение запусков (не доверительный интервал).',fontsize=9);fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(p/'finetuning_comparison.png',dpi=180);plt.close(fig)
print('VERIFIED: 6 runs, unchanged data, validation-only epoch selection, encoder weights changed only in full finetune.');print(json.dumps(summary,ensure_ascii=False,indent=2));print(comparison)
