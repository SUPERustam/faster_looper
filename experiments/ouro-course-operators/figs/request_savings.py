"""Plot measured paired effects. Run after analyze_final.py with matplotlib."""
from pathlib import Path
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('SOURCE_DATE_EPOCH','1797336000')
import csv
from matplotlib.lines import Line2D
from matplotlib import rcParams
from matplotlib.ticker import MaxNLocator
from figure_style import WIDE, PALETTE, BASELINE, use_style, figure_grid, panel_labels, save

HERE=Path(__file__).resolve().parent
def read(name):
    with open(HERE.parent/name,encoding='utf-8') as f:
        return list(csv.DictReader(f))

def main():
    use_style()
    rcParams['svg.hashsalt']='paired-ouro'
    order=[s['arm'] for s in read('Ranking.csv')]
    labels={'margin':'LDL rounding','isotropic':'Rank-128 residual','rivals':'Two-sided projection',
            'direct':'Prefix kernel ridge','leverage':'Vocabulary leverage'}
    assert set(order)==set(labels)
    rows={(s['arm'],s['contrast'],int(s['batch']),int(s['context'])):s for s in read('Five-methods.csv')
          if s['endpoint']=='full_request'}
    shapes=[(1,512),(1,8192),(4,512)]
    colors=[PALETTE['blue'],PALETTE['orange'],PALETTE['green']]
    markers=['o','s','^']
    fig,axes=figure_grid(1,2,width=WIDE,ratio=.51,sharey=True,
                         gridspec_kw={'width_ratios':[1.,1.16]})
    for ax,contrast in zip(axes,['original','ablation']):
        for y in range(len(order)):
            if y%2==0:
                ax.axhspan(y-.47,y+.47,color='#F3F6F8',linewidth=0,zorder=-8)
        ax.grid(False)
        ax.grid(axis='x',color='#DCE1E6',linewidth=.48,zorder=-5)
        ax.set_axisbelow(True)
        if contrast=='ablation':
            ax.axvline(0,color=BASELINE,linewidth=.9,zorder=1)
        for i,k in enumerate(order):
            for j,(b,c) in enumerate(shapes):
                row=rows[k,contrast,b,c]
                val=float(row['paired_pct_saved'])
                lo=float(row['pct_low']);hi=float(row['pct_high'])
                y=i+(j-1)*.22
                color=colors[j]
                ax.hlines(y,lo,hi,color=color,linewidth=1.15,zorder=3)
                ax.vlines([lo,hi],y-.048,y+.048,color=color,linewidth=.7,zorder=3)
                ax.scatter(val,y,marker=markers[j],s=17,c=color,edgecolor='white',linewidth=.35,zorder=4)
        ax.set_xlim(auto=True)
        ax.margins(x=.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4))
        ax.tick_params(axis='y',length=0,pad=4)
        ax.set_ylim(len(order)-.5,-.5)
        ax.set_xlabel('Request time saved (%)',labelpad=4)
    axes[0].set_ylabel('Draft method',labelpad=5)
    axes[0].set_yticks(range(len(order)),[labels[k] for k in order])
    panel_labels(axes,labels=['(a)  vs original four passes','(b)  vs own control'],pad=6)
    marks=[Line2D([],[],linestyle='none',marker=m,markersize=4.8,markeredgewidth=0,color=color)
           for color,m in zip(colors,markers)]
    legend=[f'{b} × {c}  ({rows[order[0],"original",b,c]["groups"]} groups)' for b,c in shapes]
    fig.legend(marks,legend,loc='outside lower center',frameon=False,ncol=3,handletextpad=.22,columnspacing=2.2)
    save(fig,str(HERE/'request-savings'))
    # Matplotlib ends wrapped path commands with a space before a newline.
    svg=HERE/'request-savings.svg'
    lines=svg.read_text(encoding='utf-8').splitlines()
    svg.write_text(''.join(line.rstrip(' \t')+'\n' for line in lines),encoding='utf-8')

if __name__=='__main__':
    main()
