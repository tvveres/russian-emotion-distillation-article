"""Matched frozen/full encoder ablation; fixed split, validation-only selection."""
import os
os.environ['HF_HOME']=os.path.abspath('cache');os.environ['HF_HUB_DISABLE_XET']='1'
import json,time,random,copy,hashlib,platform
from pathlib import Path
import numpy as np,torch
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics import f1_score,accuracy_score,precision_recall_fscore_support
P=Path('results/finetuning');P.mkdir(parents=True,exist_ok=True)
LABELS=['joy','sadness','surprise','fear','anger'];SEEDS=[42,43,44];EPOCHS=8;GRID=np.arange(.1,1,.1)
MID='cointegrated/rubert-tiny2';REV='e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae';torch.set_num_threads(4)
def save(name,v):(P/name).write_text(json.dumps(v,ensure_ascii=False,indent=2))
rows=json.loads(Path('results/sample.json').read_text());teacher={r['id']:r for r in map(json.loads,Path('results/teacher.jsonl').read_text().splitlines())}
parts={s:[r for r in rows if r['split']==s and teacher[r['id']]['valid']] for s in ['train','val','test']}
y={s:np.array([[int(l in teacher[r['id']]['labels']) for l in LABELS] for r in rs],dtype=np.float32) for s,rs in parts.items()}
assert [len(parts[s]) for s in parts]==[265,65,65]
protocol={'model':MID,'revision':REV,'seeds':SEEDS,'max_epochs':EPOCHS,'batch_size':16,'max_length':256,'encoder_lr':2e-5,'head_lr':1e-3,'weight_decay':.01,'loss':'BCEWithLogitsLoss; pos_weight=(n-pos)/pos on train only','head':'normalized CLS -> dropout(0.1) -> Linear(312,5)','selection':'best validation macro-F1 over epochs and common threshold .1:.1:.9; earliest epoch/threshold on ties','test_reference':'fixed Qwen pseudo-labels; same 65 published test objects','device':'CPU, 4 torch threads','python':platform.python_version(),'torch':torch.__version__,'sample_sha256':hashlib.sha256(Path('results/sample.json').read_bytes()).hexdigest(),'teacher_sha256':hashlib.sha256(Path('results/teacher.jsonl').read_bytes()).hexdigest()}
save('protocol.json',protocol)
tok=AutoTokenizer.from_pretrained(MID,revision=REV,local_files_only=True)
encoded={s:tok([r['text'] for r in rs],truncation=True,max_length=256,padding=True,return_tensors='pt') for s,rs in parts.items()}
class Classifier(torch.nn.Module):
 def __init__(self,frozen):
  super().__init__();self.encoder=AutoModel.from_pretrained(MID,revision=REV,local_files_only=True);self.dropout=torch.nn.Dropout(.1);self.head=torch.nn.Linear(self.encoder.config.hidden_size,5);self.frozen=frozen
  if frozen:
   for p in self.encoder.parameters():p.requires_grad=False
 def forward(self,b):
  if self.frozen:
   self.encoder.eval()
   with torch.no_grad():h=self.encoder(**b).last_hidden_state[:,0,:]
  else:h=self.encoder(**b).last_hidden_state[:,0,:]
  return self.head(self.dropout(torch.nn.functional.normalize(h,dim=-1)))
def batch(split,ids):return {k:v[ids] for k,v in encoded[split].items()}
def predict(model,split):
 model.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(parts[split]),32):out.extend(torch.sigmoid(model(batch(split,slice(i,i+32)))).numpy())
 return np.array(out)
def metric(yy,pp):
 pr,re,f,s=precision_recall_fscore_support(yy,pp,zero_division=0)
 return {'macro_f1':float(f1_score(yy,pp,average='macro',zero_division=0)),'micro_f1':float(f1_score(yy,pp,average='micro',zero_division=0)),'exact_match':float(accuracy_score(yy,pp)),'per_label':{l:{'f1':float(f[i]),'support':int(s[i])} for i,l in enumerate(LABELS)}}
# Complete model selection for every run before any test predictions are inspected.
selected=[]
for mode in ['frozen_head','full_finetune']:
 for seed in SEEDS:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=Classifier(mode=='frozen_head');init=model.encoder.embeddings.word_embeddings.weight.detach().clone()
  groups=[{'params':model.head.parameters(),'lr':1e-3}]
  if mode=='full_finetune':groups.append({'params':model.encoder.parameters(),'lr':2e-5})
  opt=torch.optim.AdamW(groups,weight_decay=.01);pos=y['train'].sum(0);loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y['train'])-pos)/pos));history=[];best=-1;start=time.perf_counter()
  for epoch in range(1,EPOCHS+1):
   model.train();order=torch.randperm(len(parts['train']));total=0
   for ids in order.split(16):
    opt.zero_grad();logits=model(batch('train',ids));loss=loss_fn(logits,torch.tensor(y['train'][ids]));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();total+=loss.item()*len(ids)
   pv=predict(model,'val');scores=[f1_score(y['val'],pv>=t,average='macro',zero_division=0) for t in GRID];j=int(np.argmax(scores));score=float(scores[j]);entry={'epoch':epoch,'train_loss':total/len(parts['train']),'validation_macro_f1':score,'threshold':float(GRID[j]),'validation_threshold_scores':[float(z) for z in scores]};history.append(entry)
   if score>best:
    best=score;best_epoch=epoch;threshold=float(GRID[j]);state={k:v.detach().clone() for k,v in model.state_dict().items()}
   print(mode,seed,epoch,round(entry['train_loss'],4),round(score,4),flush=True)
   save(f'{mode}-{seed}-history.json',history)
  model.load_state_dict(state);delta=float(torch.linalg.vector_norm(model.encoder.embeddings.word_embeddings.weight.detach()-init));assert (delta==0) if mode=='frozen_head' else (delta>0)
  ckpt=P/f'{mode}-{seed}.pt';torch.save(state,ckpt);selected.append({'mode':mode,'seed':seed,'best_epoch':best_epoch,'threshold':threshold,'validation_macro_f1':best,'training_seconds':time.perf_counter()-start,'embedding_weight_l2_change':delta,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'checkpoint':ckpt.name});save('selected_runs.json',selected)
  del model,state,init,opt
# Test is evaluated only after selection is finished.
results=[];predictions=[]
for run in selected:
 model=Classifier(run['mode']=='frozen_head');model.load_state_dict(torch.load(P/run['checkpoint'],weights_only=True));prob=predict(model,'test');pred=prob>=run['threshold'];m=metric(y['test'],pred)
 # End-to-end warm batch-1 latency on the same test objects, three passes.
 model.eval()
 with torch.inference_mode():
  for _ in range(3):model(tok(parts['test'][0]['text'],return_tensors='pt',truncation=True,max_length=256))
  times=[]
  for _ in range(3):
   for row in parts['test']:
    ts=time.perf_counter();model(tok(row['text'],return_tensors='pt',truncation=True,max_length=256));times.append(time.perf_counter()-ts)
 m.update({**run,'latency_median_ms':float(np.median(times)*1000),'latency_p95_ms':float(np.quantile(times,.95)*1000)});results.append(m)
 predictions.append({'mode':run['mode'],'seed':run['seed'],'threshold':run['threshold'],'rows':[{'id':r['id'],'reference':y['test'][i].astype(int).tolist(),'probabilities':prob[i].tolist(),'prediction':pred[i].astype(int).tolist()} for i,r in enumerate(parts['test'])]});print('TEST',run['mode'],run['seed'],m['macro_f1'],flush=True)
 del model
save('metrics.json',results);save('predictions.json',predictions)
summary={mode:{metric:{'mean':float(np.mean([r[metric] for r in results if r['mode']==mode])),'std':float(np.std([r[metric] for r in results if r['mode']==mode],ddof=1))} for metric in ['macro_f1','micro_f1','exact_match','training_seconds','latency_median_ms']} for mode in ['frozen_head','full_finetune']}
save('summary.json',summary);print('COMPLETE',json.dumps(summary),flush=True)
