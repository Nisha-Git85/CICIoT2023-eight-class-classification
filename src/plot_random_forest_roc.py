"""Plot saved Random Forest held-out test OvR ROC curves without inference."""
from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/figures/.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    folder=ROOT/'results/random_forest'
    sources=[folder/'evaluation.json',folder/'roc_plot_points.npz']
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
    test=json.loads(sources[0].read_text())['test']
    classes=list(test['per_class'])
    assert len(classes)==8 and test['records']==6764395
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(10,8))
    colors=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9','#332288','#666633']
    with np.load(sources[1]) as curves:
        for k,cl in enumerate(classes):
            fpr,tpr=curves[f'fpr_{k}'],curves[f'tpr_{k}']
            assert len(fpr)==len(tpr) and np.isfinite(fpr).all() and np.isfinite(tpr).all()
            assert ((fpr>=0)&(fpr<=1)).all() and ((tpr>=0)&(tpr<=1)).all()
            assert (np.diff(fpr)>=0).all() and (np.diff(tpr)>=0).all()
            auc=test['auc_by_class'][cl]
            ax.plot(fpr,tpr,color=colors[k],lw=1.8,linestyle='-' if k<4 else '--',label=f'{cl} (AUC = {auc:.4f})')
    ax.plot([0,1],[0,1],color='#555555',lw=1.3,ls=':',label='Random classifier (AUC = 0.5000)')
    ax.set(xlim=(0,1),ylim=(0,1.015),xlabel='False positive rate',ylabel='True positive rate')
    ax.set_title('Random Forest — one-versus-rest ROC curves\nHighest test accuracy among the 16 classifiers',fontsize=15,pad=16)
    ax.legend(loc='lower right',fontsize=9,framealpha=.95)
    ax.grid(alpha=.2);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.12,.045,f"Held-out test: 6,764,395 records | Macro OvR AUC = {test['auc_macro_ovr']:.4f}",fontsize=10)
    fig.text(.12,.018,'Curves use saved plotting points; AUC values were calculated from full-test scores.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.12,right=.97,bottom=.13,top=.87)
    dest=ROOT/'results/figures';dest.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf'):
        path=dest/f'random_forest_ovr_roc_curves.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]==hashes

if __name__=='__main__':main()

