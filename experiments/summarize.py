from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

def pair_ci(vals):
    vals=np.array(vals);mean=vals.mean();half=student_t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/len(vals)**.5
    return mean,mean-half,mean+half

def main():
    df=pd.read_csv(ROOT/'results/rq1_runs.csv')
    lines=[r'\begin{tabular}{llrrrr}\toprule',r'$\rho$ & Phương pháp & Chung & Cũ & Mới & Theo lớp\\\midrule']
    for rho in [1,5,10,20]:
        for method,name in [('free','Gán tự do'),('hard_uniform','Hạn ngạch đều')]:
            sub=df[(df.rho==rho)&(df.method==method)]
            vals=[f'${sub[c].mean():.2f} \\pm {sub[c].std():.2f}$' for c in ['All','Old','New','Macro']]
            lines.append(str(rho)+' & '+name+' & '+' & '.join(vals).replace('.', '{,}')+r'\\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule';lines+=[r'\end{tabular}']
    (ROOT/'results/rq1_table.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{lrrr}\toprule',r'$\rho$ & Biên đều & Biên thực & Chênh lệch\\\midrule']
    for rho in [1,5,10,20]:
        sub=df[df.rho==rho];a=sub[sub.method=='soft_uniform'].All.mean();b=sub[sub.method=='soft_oracle'].All.mean()
        lines.append(f'{rho} & {a:.2f} & {b:.2f} & {b-a:+.2f}'+r'\\')
    lines += [r'\bottomrule\end{tabular}'];(ROOT/'results/rq1_soft_table.tex').write_text('\n'.join(lines))
    stats={}
    for rho in [1,5,10,20]:
        p=df[(df.rho==rho)&df.method.isin(['free','hard_uniform'])].pivot(index='seed',columns='method',values='All')
        stats[str(rho)]=pair_ci(p.hard_uniform-p.free)
    (ROOT/'results/rq1_paired_ci.json').write_text(json.dumps(stats,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,3.65),layout='constrained')
    for ax,metric in zip(axes,['All','Macro']):
        for m,c,label in [('free','#195a83','Gán tự do'),('hard_uniform','#bc582e','Hạn ngạch đều')]:
            g=df[df.method==m].groupby('rho')[metric];x=g.mean().index.to_numpy();mean=g.mean().to_numpy();sd=g.std().to_numpy()
            ax.plot(x,mean,'o-',color=c,label=label);ax.fill_between(x,mean-sd,mean+sd,color=c,alpha=.13)
        ax.set(xscale='log',xticks=[1,5,10,20],xticklabels=['1','5','10','20'],xlabel='Tỷ số mất cân bằng mục tiêu (ρ)',ylabel=('Độ chính xác chung (%)' if metric == 'All' else 'Trung bình theo lớp (%)'),ylim=(35,95));ax.grid(alpha=.2)
    axes[0].legend(fontsize=9);fig.savefig(ROOT/'figures/rq1_digits.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained')
    for m,c,label in [('soft_uniform','#bc582e','Biên đều'),('soft_oracle','#195a83','Biên thực')]:
        g=df[df.method==m].groupby('rho').All
        ax.errorbar(g.mean().index,g.mean(),yerr=g.std(),fmt='o-',capsize=3,color=c,label=label)
    ax.set(xscale='log',xticks=[1,5,10,20],xticklabels=['1','5','10','20'],xlabel='Tỷ số mất cân bằng mục tiêu (ρ)',ylabel='Độ chính xác sau gán nhãn (%)',ylim=(40,100));ax.grid(alpha=.2);ax.legend();fig.savefig(ROOT/'figures/rq1_soft.pdf');plt.close(fig)
    path=ROOT/'results/rq2_runs.csv'
    if not path.exists():return
    d=pd.read_csv(path)
    if len(d)<9:return
    labels={'visual_only':'Chỉ ảnh','random_text':'Văn bản ngẫu nhiên','pretrained_text':'Văn bản tiền huấn luyện'}
    lines=[r'\begin{tabular}{lrrrr}\toprule',r'Đối chứng & Chung & Cũ & Mới & Theo lớp\\\midrule']
    for m,name in labels.items():
        s=d[d.method==m];vals=[f'${s[c].mean():.2f} \\pm {s[c].std():.2f}$' for c in ['All','Old','New','Macro']]
        lines.append(name+' & '+' & '.join(vals).replace('.', '{,}')+r'\\')
    lines+=[r'\bottomrule\end{tabular}'];(ROOT/'results/rq2_table.tex').write_text('\n'.join(lines))
    stats={}
    for c in ['All','Old','New']:
        p=d.pivot(index='seed',columns='method',values=c)
        stats[c]=dict(pretrained_minus_random=pair_ci(p.pretrained_text-p.random_text),pretrained_minus_visual=pair_ci(p.pretrained_text-p.visual_only))
    (ROOT/'results/rq2_paired_ci.json').write_text(json.dumps(stats,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    order=['visual_only','random_text','pretrained_text']
    for ax,metric in zip(axes,['All','New']):
        table=d.pivot(index='seed',columns='method',values=metric)[order]
        for seed,row in table.iterrows():
            ax.plot(np.arange(3),row.to_numpy(),'o-',alpha=.65,lw=1,label=f'Lần {seed}')
        ax.plot(np.arange(3),table.mean().to_numpy(),'D--',color='black',lw=2,label='Trung bình')
        ax.set(xticks=np.arange(3),xticklabels=['Chỉ ảnh','Văn bản\nngẫu nhiên','Văn bản\ntiền huấn luyện'],ylabel=('Độ chính xác chung (%)' if metric == 'All' else 'Độ chính xác lớp mới (%)'),ylim=(0,100));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2);fig.savefig(ROOT/'figures/rq2_clip.pdf');plt.close(fig)
    print('RQ2 means',d.groupby('method')[['All','Old','New']].mean().to_string());print('RQ2 paired',json.dumps(stats))

if __name__=='__main__':main()
