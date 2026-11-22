"""Interpret the fixed evaluation model with Grad-CAM and frequency occlusion."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import SpectrogramCNN, EEGDataset
from train import infer, metrics, record_predictions

def gradcam(model,x,target):
    model.eval()
    feats=model.features(x)
    logits=model.head(feats)
    g,=torch.autograd.grad(logits[0,target],feats)
    cam=(g.mean(dim=(2,3),keepdim=True)*feats).sum(1,keepdim=True).relu()
    cam=F.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
    cam=cam/cam.max().clamp_min(1e-12)
    return cam.detach().cpu().numpy(),logits.softmax(1)[0].detach().cpu().numpy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--device',default='auto')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--multiscale',action='store_true')
    a=p.parse_args(); torch.set_num_threads(a.threads)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if json.loads((a.cache/'config.json').read_text())!=json.loads((a.out/'preprocessing.json').read_text()):
        raise SystemExit('Cache configuration differs from the trained model.')
    split=pd.read_csv(a.out/'split.csv',dtype={'subject':str})
    rows=split[split.partition=='eval'].reset_index(drop=True)
    with np.load(a.out/'normalization.npz') as z:
        mean,std,base=float(z['mean']),float(z['std']),z['baseline']
    with np.load(a.cache/'axes.npz') as z:
        freqs,times=z['freqs'],z['times']
    ds=EEGDataset(a.cache,rows,mean,std)
    loader=DataLoader(ds,batch_size=a.batch_size,num_workers=a.workers,pin_memory=device.type=='cuda',persistent_workers=a.workers>0)
    model=SpectrogramCNN().to(device)
    model.load_state_dict(torch.load(a.out/'best.pt',map_location=device,weights_only=True)['model'])
    model.eval()
    y,p0,idx=infer(model,loader,device)
    rec0=record_predictions(rows,idx,p0)
    m0=metrics(rec0.label,rec0.prob_abnormal)
    base=torch.as_tensor(base,device=device)
    def occlude(lo,hi):
        keep=(freqs>=lo)&(freqs<hi)
        if not keep.any(): return None
        mask=torch.as_tensor(keep,device=device)
        _,p,ii=infer(model,loader,device,mask,base)
        rec=record_predictions(rows,ii,p)
        m=metrics(rec.label,rec.prob_abnormal)
        true0=np.where(rec0.label==1,rec0.prob_abnormal,1-rec0.prob_abnormal)
        true1=np.where(rec.label==1,rec.prob_abnormal,1-rec.prob_abnormal)
        return dict(lo_hz=lo,hi_hz=hi,accuracy=m['accuracy'],balanced_accuracy=m['balanced_accuracy'],auroc=m['auroc'],accuracy_drop=m0['accuracy']-m['accuracy'],balanced_accuracy_drop=m0['balanced_accuracy']-m['balanced_accuracy'],auroc_drop=m0['auroc']-m['auroc'],mean_true_class_probability_drop=float(np.mean(true0-true1)))
    bands=[('Delta',.5,4),('Theta',4,8),('Alpha',8,13),('Beta',13,30),('Low gamma',30,45.00001)]
    results=[]
    for name,lo,hi in bands:
        r=occlude(lo,hi)
        if r is not None:
            results.append(dict(band=name,**r)); print(name,r,flush=True)
    df=pd.DataFrame(results); df.to_csv(a.out/'frequency_occlusion.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(df.band,100*df.balanced_accuracy_drop); ax.axhline(0,color='black',lw=.8)
    ax.set(ylabel='Balanced accuracy drop (percentage points)',title='Frequency occlusion — evaluation EDFs')
    fig.tight_layout(); fig.savefig(a.out/'frequency_importance.png',dpi=160); plt.close(fig)
    for c,name in [(0,'normal'),(1,'abnormal')]:
        candidates=np.flatnonzero(y==c)
        good=candidates[(p0[candidates]>=.5)==bool(c)]
        i=int(good[0] if len(good) else candidates[0])
        x,_,_=ds[i]
        cam,prob=gradcam(model,x[None].to(device),c)
        raw=x[0].numpy()*std+mean
        dt=times[1]-times[0] if len(times)>1 else 1.
        dfreq=freqs[1]-freqs[0] if len(freqs)>1 else 1.
        extent=[times[0]-dt/2,times[-1]+dt/2,max(0,freqs[0]-dfreq/2),freqs[-1]+dfreq/2]
        fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for z in ax:
            z.imshow(raw,origin='lower',aspect='auto',extent=extent,cmap='gray')
            z.set_xlabel('Time (s)')
        ax[0].set(ylabel='Frequency (Hz)',title='Log-power spectrogram')
        im=ax[1].imshow(cam,origin='lower',aspect='auto',extent=extent,cmap='inferno',alpha=.55,vmin=0,vmax=1)
        ax[1].set_title(f'Grad-CAM for {name} (p={prob[c]:.2f})')
        fig.colorbar(im,ax=ax[1],label='Relative activation')
        fig.suptitle(f'True: {name}; predicted: {"abnormal" if prob[1]>=.5 else "normal"}')
        fig.subplots_adjust(left=.09,right=.94,bottom=.15,top=.82,wspace=.22)
        fig.savefig(a.out/f'gradcam_{name}.png',dpi=160); plt.close(fig)
    if a.multiscale:
        centers=np.arange(2,45,2); widths=[2,4,8]
        matrix=np.full((len(widths),len(centers)),np.nan); allrows=[]
        for i,w in enumerate(widths):
            for j,c in enumerate(centers):
                if c-w/2<0 or c+w/2>freqs[-1]+.00001: continue
                r=occlude(c-w/2,c+w/2)
                if r is not None:
                    matrix[i,j]=100*r['balanced_accuracy_drop']
                    allrows.append(dict(center_hz=int(c),width_hz=w,**r))
                    print('Grid',c,w,flush=True)
        pd.DataFrame(allrows).to_csv(a.out/'frequency_bandwidth_occlusion.csv',index=False)
        fig,ax=plt.subplots(figsize=(10,3.8))
        limit=max(np.nanmax(np.abs(matrix)),.01)
        im=ax.imshow(matrix,aspect='auto',cmap='coolwarm',vmin=-limit,vmax=limit)
        ax.set(xticks=range(len(centers)),xticklabels=centers,yticks=range(len(widths)),yticklabels=widths,xlabel='Band center (Hz)',ylabel='Band width (Hz)',title='Frequency × bandwidth occlusion')
        fig.colorbar(im,ax=ax,label='Balanced accuracy drop (pp)')
        fig.tight_layout(); fig.savefig(a.out/'frequency_bandwidth_map.png',dpi=160); plt.close(fig)
    print('Saved interpretation outputs in',a.out)

if __name__=='__main__': main()
