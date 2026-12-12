"""Tracking performance, wiring controls and event-flow observations."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.ticker import PercentFormatter
from enactome.paths import PAPER_DATA
from .evidence import aggregate_layer_matrix

DATA=PAPER_DATA/'tracking'
BLUE,ORANGE,GREY,TEAL='#3B6FB6','#C98246','#777777','#5D8E91'
SELECTED='rewired_2'

def values(condition,endpoint):
    table=pd.read_csv(DATA/'trajectory_endpoints.csv')
    return table[(table.condition==condition)&(table.endpoint==endpoint)].sort_values('seed').value.to_numpy()

def paired(axis,endpoint,other,ylabel):
    data=[values('intact',endpoint),values(other,endpoint)]
    colors=[BLUE,GREY if other=='fixed' else ORANGE]
    violin=axis.violinplot(data,positions=[0,1],widths=.66,points=256,bw_method='scott',showmeans=False,showmedians=False,showextrema=False)
    for i,(v,body,color) in enumerate(zip(data,violin['bodies'],colors)):
        body.set_alpha(None);body.set_facecolor(to_rgba(color,.30));body.set_edgecolor(color);body.set_linewidth(.8);body.set_zorder(2)
        lo,med,hi=np.quantile(v,[.25,.5,.75])
        axis.add_patch(Rectangle((i-.10,lo),.20,hi-lo,fill=False,edgecolor='black',lw=.9,zorder=5))
        axis.hlines(med,i-.10,i+.10,color='black',lw=.9,zorder=6)
        jitter=np.random.default_rng(20261107+i).uniform(-.19,.19,len(v))
        axis.scatter(i+jitter,v,s=6,color=color,alpha=.5,edgecolors='none',zorder=3)
    axis.set(xticks=[0,1],xticklabels=['Intact','Fixed' if other=='fixed' else 'Rewired'],xlim=(-.48,1.48),ylabel=ylabel)
    axis.margins(y=.15)

def strata_axis(axis,family,names):
    table=pd.read_csv(DATA/'strata.csv')
    for name,color in zip(names,[BLUE,ORANGE,GREY]):
        q=table[(table.family==family)&(table.condition==name)].sort_values('stratum')
        x=q.stratum.to_numpy()+(1 if family=='acceleration' else 0)
        axis.errorbar(x,q['mean']*100,yerr=np.array([q['mean']-q.ci95_low,q.ci95_high-q['mean']])*100,fmt='o-',ms=3.2,lw=.95,capsize=2,color=color,label={'intact':'Intact V1',SELECTED:'Rewired V1','fixed':'Fixed cursor'}[name])
    axis.set(ylabel='Coverage within 20 px (%)',ylim=(-3,103))
    if family=='field':axis.set_xticks([0,1,2],['Edge','Mid-field','Interior'])
    else:axis.set(xticks=[1,2,3,4],xticklabels=['Q1','Q2','Q3','Q4'],xlabel='Acceleration quartile')
    axis.legend()

def canvas(count):
    figure=plt.figure(figsize=(7.2,6))
    return figure,[figure.add_axes([.1,.1,.7,.7]) for _ in range(count)]

def performance():
    fig,axes=canvas(7)
    with np.load(DATA/'example.npz') as z:target=z['target'];cursor=z['cursor']
    a=axes[1]
    for v,c,label in [(target,ORANGE,'Target'),(cursor,BLUE,'Cursor')]:a.plot(v[:,1],v[:,0],color=c,lw=.95,label=label)
    a.set(xlim=(0, 240), ylim=(120, 0), xticks=[0, 60, 120, 180, 240],
          yticks=[0, 30, 60, 90, 120], xlabel='Horizontal position (px)',
          ylabel='Vertical position (px)')
    a.legend()
    paired(axes[2],'mean_distance','fixed','Mean distance (px)')
    timing=json.loads((DATA/'timing.json').read_text());components=np.mean(timing['component_means'],axis=0);service=timing['service_means'];a=axes[3];left=0
    for value,label,color in zip(components,['LGN','Input','V1','Controller','Decoder'],[ORANGE,'#D5B590',BLUE,TEAL,GREY]):
        a.barh(.77,value,left=left,height=.15,color=color,label=label);left+=value
    a.scatter(service,np.full(len(service),.3),s=14,color='#27333B');a.plot([np.mean(service)]*2,[.23,.37],color='#27333B',lw=1.2)
    a.axvline(50,ymax=.85,color=GREY,ls='--',lw=.6);a.set(xlim=(0,max(60,max(service)*1.25)),ylim=(0,1),xlabel='Time per decision (ms)',yticks=[])
    a.text(50,.96,'50 ms',ha='center',va='top',fontsize=6);a.text(min(np.mean(service),40),.12,f'Mean {np.mean(service):.1f} ms',ha='center',fontsize=6);a.legend()
    for a,endpoint,factor,xlabel in [(axes[5],'coverage',100,'Coverage ≤20 px'),(axes[6],'mean_distance',1,'Mean distance (px)')]:
        base=values('intact',endpoint).mean()*factor
        v=np.array([values(f'rewired_{index}',endpoint).mean()*factor for index in (1,2,3)])
        a.scatter(np.full(3,base),[2,1,0],s=22,color=BLUE,label='Intact');a.scatter(v,[2,1,0],s=22,color=ORANGE,label='Rewired')
        for j,y in enumerate([2,1,0]):
            a.plot([base,v[j]],[y,y],color='#A6B6C3',lw=.8)
            a.text(v[j],y+.16,f'{v[j]:.1f}'+('%' if factor==100 else ''),color=ORANGE,ha='center',va='bottom',fontsize=6)
        a.axvline(base,color=BLUE,ls='--',lw=.6)
        a.text(base+(2 if factor==100 else 1),2.4,f'{base:.1f}'+('%' if factor==100 else ''),color=BLUE,ha='left',va='bottom',fontsize=6)
        a.set(ylim=(-.4,2.75),xlabel=xlabel,xlim=(0,100 if factor==100 else max(v)*1.2));a.legend()
    axes[5].set_xticks([0, 50, 100])
    axes[5].xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[6].set_xticks([0, 15, 30])
    return fig

def neural():
    fig,axes=canvas(4)
    for a,endpoint,label in zip(axes[:3],['position_error','V1_rate_hz','controller_rate_hz'],['Position error (px)','V1 rate (Hz)','Mean hidden-controller firing rate (Hz)']):paired(a,endpoint,SELECTED,label)
    table=pd.read_csv(DATA/'summary.csv');a=axes[3]
    for name,color in [('intact',BLUE),(SELECTED,ORANGE)]:
        q=table[(table.condition==name)&table.endpoint.isin(['active','towards','away'])].set_index('endpoint').loc[['active','towards','away']]
        a.bar(np.arange(3)+(-.15 if name=='intact' else .15),q['mean']*100,width=.22,yerr=np.array([q['mean']-q.ci95_low,q.ci95_high-q['mean']])*100,color=color,alpha=.85,edgecolor=color,linewidth=.45,error_kw=dict(ecolor='#27333B',elinewidth=.7,capsize=2,capthick=.7),label='Intact V1' if name=='intact' else 'Rewired V1')
    a.set(ylabel='Action fraction',xticks=range(3),xticklabels=['Active','Towards','Away'],xlim=(-.4,2.4));a.legend()
    return fig

def structure():
    fig,axes=canvas(2);audit=json.loads((DATA/'structure.json').read_text())
    for key,color,label,offset in [('intact_structural_summary',BLUE,'Intact V1',-.15),('shuffled_structural_summary',ORANGE,'Rewired V1',.15)]:
        d=audit[key]['distance_3d_px'];v=[d['mean_px'],d['quantiles_px']['50'],d['quantiles_px']['90']]
        axes[0].bar(np.arange(3)+offset,v,width=.22,color=color,alpha=.85,edgecolor=color,linewidth=.45,label=label)
    axes[0].set(yscale='log',ylim=(100,1500),xlim=(-.4,2.4),xticks=range(3),xticklabels=['Mean','Median','P90'],ylabel='Connection length (µm)');axes[0].legend()
    labels,left=aggregate_layer_matrix(audit['intact_structural_summary']);_,right=aggregate_layer_matrix(audit['shuffled_structural_summary'])
    delta=(right-left)*100;vmax=float(np.abs(delta).max())
    cmap = LinearSegmentedColormap.from_list('difference', [BLUE, 'white', ORANGE])
    image=axes[1].imshow(delta,cmap=cmap,norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),aspect='equal')
    axes[1].set(xticks=range(5),xticklabels=['L1','L2/3','L4','L5','L6'],yticks=range(5),yticklabels=['L1','L2/3','L4','L5','L6'],xlabel='Target layer',ylabel='Source layer')
    fig.colorbar(image,cax=fig.add_axes([.8,.1,.03,.7]))
    return fig

def behavior():
    fig,axes=canvas(4);strata_axis(axes[0],'field',['intact',SELECTED,'fixed']);strata_axis(axes[2],'acceleration',['intact',SELECTED])
    table=pd.read_csv(DATA/'lags.csv')
    for name,color in [('intact',BLUE),(SELECTED,ORANGE)]:
        q=table[table.condition==name];axes[1].plot(q.lag_ms,q['mean'],color=color,lw=1.2,label='Intact V1' if name=='intact' else 'Rewired V1');axes[1].fill_between(q.lag_ms,q.ci95_low,q.ci95_high,color=color,alpha=.16,lw=0)
    axes[1].set(xlabel='Cursor lag (ms)',ylabel='Mean distance (px)');axes[1].legend()
    table=pd.read_csv(DATA/'action_bins.csv')
    for name,color in [('intact',BLUE),(SELECTED,ORANGE)]:
        for category in ['Towards','Away']:
            q=table[(table.condition==name)&(table.category==category)];axes[3].plot(q.bin,q.value*100,'o-',ms=3.2,color=color,label=('Intact' if name=='intact' else 'Rewired')+(': toward' if category=='Towards' else ': away'))
    axes[3].set(xticks=range(4),xticklabels=['0–20','20–40','40–60','≥60'],xlabel='Pre-action error (px)',ylabel='Action fraction');axes[3].legend()
    return fig

def execution():
    fig,axes=canvas(10)
    with np.load(DATA/'example.npz') as z:v=dict(z)
    target=v['target'];cursor=v['cursor'];t=np.arange(1,201)*.05
    for a,k in zip(axes[:4],[0,49,99,149]):
        a.scatter(cursor[k,1],cursor[k,0],s=54,color=BLUE);a.add_patch(Circle(target[k,::-1],8,fill=False,edgecolor=ORANGE,lw=.6))
        a.text(.02,1.05,f'{(k+1)*.05:.2f} s',transform=a.transAxes,va='bottom');a.set(xlim=(0,240),ylim=(120,0));a.set_aspect('equal')
    axes[4].plot(t,np.linalg.norm(target-[59.5,119.5],axis=-1),color=GREY,lw=1.2,label='Target–centre')
    axes[4].plot(t,np.linalg.norm(target-cursor,axis=-1),color=BLUE,lw=1.2,label='Target–cursor');axes[4].axhline(20,color=GREY,ls='--',lw=.6)
    axes[4].set(xlim=(.05,10),ylim=(0,110),yticks=[0,50,100],xlabel='Time (s)',ylabel='Distance (px)');axes[4].legend();axes[5].set_visible(False)
    strata_axis(axes[6],'field',['intact',SELECTED])
    axes[6].set_ylabel('Coverage ≤20 px (%)')
    rasters = [
        ('LGN_spikes', 80, 'LGN channels', ORANGE, 3),
        ('V1_spikes', 64, 'V1\nneurons', BLUE, 4),
        ('controller_spikes', 64, 'Controller\nneurons', GREY, 2.8),
    ]
    for a, (key, count, label, color, size) in zip(axes[7:], rasters):
        xy = v[key]
        a.scatter(xy[:, 0], xy[:, 1], marker='|', s=size, color=color)
        a.set(xlim=(0, 2.5), ylim=(-2, count + 1), yticks=[], ylabel=label)
    axes[7].set_yticks([0, 25, 50, 75])
    return fig

GENERATORS={'figure5':performance,'supplementary_figure9':behavior,'supplementary_figure10':neural,'supplementary_figure11':execution,'supplementary_figure12':structure}
