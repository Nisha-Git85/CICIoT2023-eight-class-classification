"""Plot saved Random Forest per-class held-out test performance."""
from pathlib import Path
import json,os,hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/figures/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    source=ROOT/'results/random_forest/evaluation.json'
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    test=json.loads(source.read_text())['test'];report=test['per_class'];classes=list(report)
    assert len(classes)==8 and sum(report[c]['support'] for c in classes)==6764395
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(14,7))
    for offset,key,label,color in [(-1,'precision','Precision','#0072B2'),(0,'recall','Recall','#E69F00'),(1,'f1','F1-score','#009E73')]:
        values=[report[c][key] for c in classes]
        assert all(0<=v<=1 for v in values)
        bars=ax.bar([i+offset*.25 for i in range(8)],values,width=.25,label=label,color=color)
        ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9,rotation=90)
    ax.set_xticks(range(8),classes,fontsize=10)
    ax.set_ylim(0,1.12);ax.set_yticks([i/5 for i in range(6)])
    ax.set_ylabel('Score (0–1)');ax.set_xlabel('True class',labelpad=12)
    ax.set_title('Random Forest — per-class held-out test performance',fontsize=17,pad=42)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    ax.set_axisbelow(True);ax.yaxis.grid(True,alpha=.22);ax.spines[['top','right']].set_visible(False)
    fig.text(.07,.035,'Test set: 6,764,395 records. Metrics calculated separately for each class; displayed values rounded to three decimals.',fontsize=10,color='#444444')
    fig.subplots_adjust(left=.07,right=.99,bottom=.17,top=.80)
    dest=ROOT/'results/figures';dest.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        path=dest/f'random_forest_per_class_precision_recall_f1.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original

if __name__=='__main__':main()
