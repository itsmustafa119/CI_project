"""Run with python -m src.question3. No training or inference."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from .paths import ROOT, DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4
out=Q3
out.mkdir(exist_ok=True)
with np.load(TEST_RESULTS/'testResults.npz',allow_pickle=False) as d:
    y,x,r,e,t,flags=[d[k] for k in ('labels','originalImages','reconstructedImages','errors','threshold','decisions')]
t=t.item()
assert x.shape==r.shape==(10000,1,28,28)
assert y.shape==e.shape==flags.shape==(10000,)
assert np.array_equal(np.bincount(y),[1000]*10)
np.testing.assert_allclose(((x-r)**2).mean((1,2,3)),e,rtol=1e-5,atol=1e-8)
np.testing.assert_array_equal(e>t,flags)
if (CALIBRATION/'threshold.npy').exists():
    assert np.load(CALIBRATION/'threshold.npy').item()==t
# 3.1 First three of each class in original test order, zero-based indices.
a,b=[np.flatnonzero(y==k) for k in (1,8)]
fig,axes=plt.subplots(6,3,figsize=(7,11),layout='constrained')
for row,i in enumerate(np.r_[a[:3],b[:3]]):
    for ax,arr in zip(axes[row,:2],[x[i,0],r[i,0]]):
        ax.imshow(arr,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    im=axes[row,2].imshow((x[i,0]-r[i,0])**2,cmap='inferno',norm=PowerNorm(.5,0,1),interpolation='nearest')
    axes[row,0].set_ylabel(('Trouser' if y[i]==1 else 'Bag')+f' #{i}\nMSE {e[i]:.6f}',fontsize=9)
    for ax in axes[row]:
        ax.set_xticks([]); ax.set_yticks([])
for ax,label in zip(axes[0],['Original','Reconstruction','Squared error']):
    ax.set_title(label)
fig.colorbar(im,ax=axes[:,2],ticks=[0,.01,.04,.09,.16,.25,.36,.49,.64,.81,1],shrink=.65,label='Squared pixel error (sqrt color scale)')
fig.suptitle('3.1   Reconstruction of test images')
fig.savefig(out/'3_1.png',dpi=220)
plt.close(fig)
# 3.2 Shared bins. Log counts keep rare observations visible.
p,q=e[a],e[b]
bins=np.linspace(0,max(p.max(),q.max(),t)*1.02,81)
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for v,c,s in [(p,'#17679b','Trouser'),(q,'#cc610a','Bag')]:
    ax.hist(v,bins=bins,color=c,alpha=.45,label=f'{s} (n={len(v)})')
    ax.hist(v,bins=bins,color=c,histtype='step',lw=1.3)
ax.axvline(t,color='#222222',ls='--',label=f'Original threshold = {t:.10f}')
ax.set(yscale='log',ylim=(.7,1000),xlim=(0,bins[-1]),xlabel='Reconstruction MSE',ylabel='Image count (log scale)',title='3.2   Test reconstruction errors')
ax.legend();fig.savefig(out/'3_2.png',dpi=220);plt.close(fig)
# 3.3 Hypothetical comparisons only. Never modify t or the input files.
rows=[f'Threshold: {t}',f'Max trouser: {p.max()} / min bag: {q.min()}',f'Perfect separation possible: {p.max()<q.min()}', 'Factor | cutoff | false flags (trousers) | false accepts (bags)']
for factor in (.8,1,1.2):
    cutoff=t*factor
    rows.append(f'{factor:.1f} | {cutoff:.10f} | {sum(p>cutoff)} | {sum(q<=cutoff)}')
print(*rows,sep='\n')
(out/'3_3.txt').write_text('\n'.join(rows),encoding='utf8')
import csv
with (out/'sample_errors.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['test_index','class','mse','flagged'])
    w.writerows((int(i),'Trouser' if y[i]==1 else 'Bag',float(e[i]),int(flags[i])) for i in np.r_[a[:3],b[:3]])
with (out/'threshold_sensitivity.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['factor','hypothetical_threshold','false_flagged_trousers','false_accepted_bags'])
    for factor in (.8,1,1.2):
        cutoff=t*factor
        w.writerow([factor,cutoff,int(sum(p.astype(float)>cutoff)),int(sum(q.astype(float)<=cutoff))])
