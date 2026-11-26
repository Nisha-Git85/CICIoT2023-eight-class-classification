"""Plot saved Random Forest test confusion counts and row percentages."""
from pathlib import Path
import json,os,hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/figures/.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    source=ROOT/'results/random_forest/evaluation.json'
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    result=json.loads(source.read_text())['test']
    classes=list(result['per_class'])
    cm=np.array(result['confusion_matrix'],dtype=np.int64)
    assert cm.shape==(8,8) and cm.sum()==6764395 and (cm>=0).all()
    assert np.array_equal(cm.sum(1),[result['per_class'][c]['support'] for c in classes])
    assert abs(np.trace(cm)/cm.sum()-result['accuracy'])<1e-12
    percentages=100*cm/cm.sum(1,keepdims=True)
    assert np.allclose(percentages.sum(1),100)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(19,8))
    for ax,values,normalized in zip(axes,[cm,percentages],[False,True]):
        im=ax.imshow(values,cmap='Blues',vmin=0,vmax=100 if normalized else int(cm.max()))
        ax.set_xticks(range(8),classes,rotation=45,ha='right')
        ax.set_yticks(range(8),classes)
        ax.set_xlabel('Predicted class');ax.set_ylabel('True class')
        ax.set_title('Row-normalized percentages' if normalized else 'Raw record counts',pad=15,fontsize=14)
        for i in range(8):
            for j in range(8):
                value=values[i,j]
                label=f'{value:.2f}%' if normalized else f'{value:,}'
                ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if value>(50 if normalized else cm.max()*.5) else '#111111')
        bar=fig.colorbar(im,ax=ax,fraction=.046,pad=.025)
        bar.set_label('Percentage of true-class records' if normalized else 'Records')
    fig.suptitle('Random Forest — held-out test confusion matrix',fontsize=19,y=.98)
    fig.text(.5,.025,'Test set: 6,764,395 records | Rows: true labels; columns: predictions | Each normalized row sums to 100% before rounding.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.08,right=.96,bottom=.22,top=.88,wspace=.30)
    dest=ROOT/'results/figures';dest.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf'):
        path=dest/f'random_forest_confusion_counts_and_percentages.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original

if __name__=='__main__':main()
