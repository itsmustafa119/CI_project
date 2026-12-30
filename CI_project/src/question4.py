"""Full test set analysis; positive means flagged as anomalous."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

from .paths import ROOT, DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4
out=Q4
out.mkdir(exist_ok=True)
names=['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
with np.load(TEST_RESULTS/'testResults.npz') as d:
    y,x,r,e,p=[d[k] for k in ('labels','originalImages','reconstructedImages','errors','decisions')]
    t=d['threshold'].item()
    actual=y!=1
    np.testing.assert_array_equal(actual,d['actualDecisions'])
np.testing.assert_array_equal(np.bincount(y),[1000]*10)
np.testing.assert_allclose(((x-r)**2).mean((1,2,3)),e,rtol=1e-6,atol=1e-8)
np.testing.assert_array_equal(e>t,p)
assert t==np.load(CALIBRATION/'threshold.npy').item()
# 4.1 Rows are actual, columns predicted.
cm=np.bincount(2*actual.astype(int)+p,minlength=4).reshape(2,2)
labels=['Normal','Anomaly']
fig,ax=plt.subplots(figsize=(5,3.9),layout='constrained')
ax.imshow(cm,cmap='Blues',vmin=0)
for (i,j),n in np.ndenumerate(cm):
    ax.text(j,i,f'{n:,}',ha='center',va='center',size=18,color='white' if n>cm.max()/2 else '#123450')
ax.set(xticks=[0,1],yticks=[0,1],xticklabels=labels,yticklabels=labels,
       xlabel='Predicted',ylabel='Actual',title='4.1   Confusion matrix | 10,000 images')
fig.savefig(out/'4_1.png',dpi=200)
plt.close(fig)
# 4.2 Denominator is the number in each actual class.
counts=np.bincount(y)
flags=np.bincount(y[p],minlength=10)
rates=100*flags/counts
with (out/'4_2.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['label','class','total','flagged','flagged_pct','accepted','accepted_pct'])
    for k,name in enumerate(names):
        w.writerow([k,name,counts[k],flags[k],round(rates[k],2),counts[k]-flags[k],round(100-rates[k],2)])
worst=min((k for k in range(10) if k!=1),key=lambda k:rates[k])
# 4.3 Pick the most extreme error in each direction.
cases=[]
for mask,fn,tag in [(~actual&p,np.argmax,'False positive'),(actual&~p,np.argmin,'False negative')]:
    ids=np.flatnonzero(mask)
    if ids.size:
        cases.append((ids[fn(e[ids])],tag))
summary=[str(cm),f'Highest false acceptance: {names[worst]} {100-rates[worst]:.1f}% vs Bag {100-rates[8]:.1f}%',
         f'Threshold {t:.10f}',f'False positives {cm[0,1]}, false negatives {cm[1,0]}']
if cases:
    fig,axes=plt.subplots(len(cases),3,squeeze=False,figsize=(8,2.65*len(cases)),layout='constrained')
    for row,(i,tag) in enumerate(cases):
        summary.append(f'{tag}: {names[y[i]]} #{i}, MSE {e[i]:.9f}')
        for ax,z in zip(axes[row,:2],[x[i,0],r[i,0]]):
            ax.imshow(z,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        im=axes[row,2].imshow((x[i,0]-r[i,0])**2,cmap='inferno',norm=PowerNorm(.5,0,1),interpolation='nearest')
        axes[row,0].set_ylabel(f'{tag}\n{names[y[i]]} #{i}\nMSE {e[i]:.7f}')
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax,title in zip(axes[0],['Original','Reconstruction','Squared error']):
        ax.set_title(title)
    fig.colorbar(im,ax=axes[:,2],ticks=[0,.01,.04,.09,.16,.25,.36,.49,.64,.81,1],shrink=.78)
    fig.suptitle(f'4.3   Misclassified examples | threshold {t:.8f}')
    fig.savefig(out/'4_3.png',dpi=200)
    plt.close(fig)
print(*summary,sep='\n')
(out/'summary.txt').write_text('\n'.join(summary),encoding='utf8')
np.savetxt(out/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header='predicted_normal,predicted_anomaly',comments='')
with (out/'error_cases.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['test_index','type','class','mse','threshold'])
    w.writerows((int(i),tag,names[y[i]],float(e[i]),float(t)) for i,tag in cases)
