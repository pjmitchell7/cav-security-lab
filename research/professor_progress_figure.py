"""Plot completed, saved results only; does not resume detector experiments."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
source = root/'outputs/detector-engineering/autonomous/experiments/001-decoded-causal-context/evaluation-v5/RESULTS.json'
if not source.exists():
    source = root/'research/evidence/experiment001-results.json'
results = json.loads(source.read_text())['results']
out = root/'outputs/professor-update'
out.mkdir(exist_ok=True)
groups = [('Original\nbaseline', ['fixed_original_combined_42']),
          ('Raw-bit\ncontext', [f'raw_context_{s}' for s in (42,43,44)]),
          ('Signal own\nhistory', [f'decoded_own_{s}' for s in (42,43,44)]),
          ('Signal +\ncontext', [f'decoded_context_{s}' for s in (42,43,44)])]
metrics = [('Family macro recall', lambda r:r['original_macro_recall']),
           ('Positive-class F1', lambda r:r['primary']['f1']),
           ('Clean exposure in alarm', lambda r:r['normal_only']['occupied_fraction'])]
summary = {}
for label, keys in groups:
    summary[label.replace('\n',' ')] = {name:dict(mean=float(np.mean(v := [fn(results[k])*100 for k in keys])), minimum=min(v), maximum=max(v)) for name,fn in metrics}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b) = plt.subplots(1,2,figsize=(11.8,5.7),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.07,right=.98,top=.76,bottom=.25,wspace=.28)
fig.text(.07,.94,'Completed CAN detector comparison',fontsize=19,weight='bold')
fig.text(.07,.885,'More context increased family recall, but false alarms reduced overall usefulness.',fontsize=11,color='#374151')
x=np.arange(len(groups))
for i,(name,_) in enumerate(metrics[:2]):
    vals=[summary[label.replace('\n',' ')][name] for label,_ in groups]
    means=np.array([v['mean'] for v in vals]); low=means-[v['minimum'] for v in vals]; high=np.array([v['maximum'] for v in vals])-means
    bars=a.bar(x+(i-.5)*.34,means,.34,label=name,color=('#2864a8','#42a899')[i],yerr=np.array([low,high]),capsize=3)
    a.bar_label(bars,labels=[f'{v:.1f}' for v in means],padding=4,fontsize=9)
a.set_title('Detection performance — higher is better',loc='left',fontsize=11,pad=14)
a.set_xticks(x,[label for label,_ in groups]);a.set_ylim(0,100);a.set_ylabel('Percent');a.legend(frameon=False,loc='upper left',fontsize=9)
name=metrics[2][0];vals=[summary[label.replace('\n',' ')][name] for label,_ in groups]
means=np.array([v['mean'] for v in vals]);low=means-[v['minimum'] for v in vals];high=np.array([v['maximum'] for v in vals])-means
bars=b.bar(x,means,.62,color=['#64748b','#c57545','#c57545','#c57545'],yerr=np.array([low,high]),capsize=4)
b.bar_label(bars,labels=[f'{v:.1f}%' for v in means],padding=5,fontsize=10)
b.set_title('Clean time in alarm — lower is better',loc='left',fontsize=11,pad=14)
b.set_xticks(x,[label for label,_ in groups]);b.set_ylim(0,105);b.set_ylabel('Percent of clean exposure')
for ax in (a,b):ax.set_axisbelow(True);ax.yaxis.grid(True,color='#e5e7eb');ax.tick_params(axis='x',length=0)
fig.text(.07,.13,'Bars: mean across three seeds for each candidate; whiskers: min–max. Original baseline: one fixed seed.',fontsize=9,color='#374151')
fig.text(.07,.09,'Recall: unweighted mean over six original attack families. F1: original attacks + all three clean captures (19 captures).',fontsize=9,color='#374151')
fig.text(.07,.05,'Clean alarm occupancy: combined exposure across all three clean captures. Exposed ROAD development data;',fontsize=9,color='#374151')
fig.text(.07,.018,'provider-decoded signal models are diagnostic because decoder development overlaps evaluation. New design not yet evaluated.',fontsize=9,color='#374151')
fig.savefig(out/'completed-detector-comparison.png',dpi=200,facecolor='white')
fig.savefig(out/'completed-detector-comparison.pdf',facecolor='white')
(out/'figure-source.json').write_text(json.dumps(dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),summary_percent=summary,new_experiment_results_included=False),indent=2))
print(json.dumps(dict(output=str(out),summary=summary)))
