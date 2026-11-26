"""Plot saved held-out test metrics for the 16 completed classifiers."""
from pathlib import Path
import csv
import hashlib
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/figures/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    source=ROOT/'results/comparison_16_models.csv'
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==16 and len({r['model'] for r in rows})==16
    names={'Logistic_Regression':'Logistic\nRegression','Decision_Tree':'Decision\nTree','Random_Forest':'Random\nForest','Gaussian_Naive_Bayes':'Gaussian\nNaive Bayes','SGD_Classifier':'SGD\n(log loss)','Ridge_Classifier':'Ridge\nClassifier','Linear_SVM_hinge':'Linear SVM\n(hinge)','MLP':'ANN/MLP','Bi_LSTM':'Bi-LSTM','CDIL_CNN':'CDIL-CNN'}
    accuracy=[float(r['test_accuracy']) for r in rows]
    f1=[float(r['macro_f1']) for r in rows]
    assert all(0<=v<=1 for v in accuracy+f1)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(17,7))
    x=list(range(16));width=.37
    a=ax.bar([i-width/2 for i in x],accuracy,width,label='Held-out test accuracy',color='#0072B2')
    b=ax.bar([i+width/2 for i in x],f1,width,label='Held-out test macro F1',color='#E69F00')
    ax.bar_label(a,fmt='%.3f',padding=3,fontsize=8,rotation=90)
    ax.bar_label(b,fmt='%.3f',padding=3,fontsize=8,rotation=90)
    ax.set_xticks(x,[names.get(r['model'],r['model']) for r in rows],fontsize=9)
    ax.set_ylim(0,1);ax.set_ylabel('Score (0–1)');ax.set_xlabel('Classifier',labelpad=13)
    ax.set_title('CICIoT2023 eight-class classification: held-out test performance',fontsize=17,pad=42)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    ax.set_axisbelow(True);ax.yaxis.grid(True,alpha=.22);ax.spines[['top','right']].set_visible(False)
    fig.text(.07,.035,'Same held-out test set: 6,764,395 records. Training scope differs: KNN uses 10,000 reference records; Bagging uses 250,000 bootstrap draws per tree.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.065,right=.99,bottom=.19,top=.80)
    dest=ROOT/'results/figures';dest.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        path=dest/f'comparison_16_test_accuracy_macro_f1.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original

if __name__=='__main__': main()
