"""Supplementary descriptive metrics only. No threshold adjustment or inference."""
from .paths import Q1, Q4, TEST_RESULTS
import csv,json,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=np.load(TEST_RESULTS/'testResults.npz')
a,p,e,y=d['actualDecisions'],d['decisions'],d['errors'],d['labels']
tn,fp,fn,tp=np.bincount(2*a.astype(int)+p,minlength=4)
metrics=dict(TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),accuracy=float((tp+tn)/len(a)),
             precision=float(tp/(tp+fp)),recall=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),
             f1=float(2*tp/(2*tp+fp+fn)),balanced_accuracy=float((tp/(tp+fn)+tn/(tn+fp))/2),
             roc_auc=float(roc_auc_score(a,e)),average_precision=float(average_precision_score(a,e)),
             threshold=float(d['threshold']))
(Q4/'metrics.json').write_text(json.dumps(metrics,indent=2))
names=['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
rates=[100*p[y==k].mean() for k in range(10)]
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
bars=ax.barh(names,rates,color=['#cf680f' if k==1 else '#247d85' for k in range(10)])
ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=9)
ax.invert_yaxis();ax.set(xlim=(0,110),xlabel='Flagged images (%)',title='Q4.2 | Flagging rate by actual class')
ax.grid(axis='x',alpha=.2)
fig.savefig(Q4/'class_rates.png',dpi=200);plt.close(fig)
print(json.dumps(metrics,indent=2))
