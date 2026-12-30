"""Q2: full-precision losses, best epoch, and late-epoch quantitative evidence."""
from .preprocessing import EPOCHS,BATCH,LR
from .paths import Q2, TRAINING
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    out=Q2;out.mkdir(exist_ok=True)
    h=np.load(TRAINING/'history32.npz')
    tr,va=h['train'],h['val']
    assert len(tr)==len(va)==EPOCHS
    best=int(np.argmin(va))
    epochs=np.arange(1,EPOCHS+1)
    np.savetxt(out/'loss_history.csv',np.c_[epochs,tr,va],delimiter=',',header='epoch,train_mse,validation_mse',comments='',fmt=['%d','%.12g','%.12g'])
    fig,(ax,zoom)=plt.subplots(1,2,figsize=(11,4.4),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    fig.suptitle('Q2.1 | Main autoencoder learning curves',fontweight='bold')
    for a in (ax,zoom):
        a.plot(epochs,tr,color='#17679b',label='Training MSE',lw=2)
        a.plot(epochs,va,color='#cc610a',label='Validation MSE',lw=2)
        a.scatter(best+1,va[best],marker='*',s=130,color='#151515',zorder=5,label=f'Best epoch {best+1}')
        a.set(xlabel='Epoch',ylabel='MSE');a.grid(alpha=.2)
    ax.set_title('Full training');ax.set_yscale('log');ax.legend(fontsize=9)
    zoom.set_title('Last 10 epochs');zoom.set_xlim(41,50.3)
    low=min(tr[-10:].min(),va[-10:].min());high=max(tr[-10:].max(),va[-10:].max())
    zoom.set_ylim(low-(high-low)*.1,high+(high-low)*.1)
    zoom.text(.02,.03,f'Best val MSE: {va[best]:.7f}',transform=zoom.transAxes,fontsize=9)
    fig.supxlabel(f'{EPOCHS} epochs  |  Batch {BATCH}  |  Learning rate {LR}  |  Adam',fontsize=10)
    fig.savefig(out/'learning_curve.png',dpi=220);fig.savefig(out/'learning_curve.pdf');plt.close(fig)
    data={'best_epoch':best+1,'best_validation_mse':float(va[best]),
          'last_epochs':[dict(epoch=int(i+1),train=float(tr[i]),validation=float(va[i])) for i in range(40,50)],
          'train_change_41_50_pct':float(100*(tr[-1]/tr[40]-1)),
          'validation_change_41_50_pct':float(100*(va[-1]/va[40]-1)),
          'final_vs_best_validation_pct':float(100*(va[-1]/va[best]-1))}
    (out/'run_info.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
