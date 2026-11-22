"""Train on official training patients; evaluate on official eval patients."""
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import EEGDataset, SpectrogramCNN

def metrics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    pred=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                f1=float(f1_score(y,pred,zero_division=0)),
                auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
                sensitivity=float(tp/(tp+fn)) if tp+fn else None,
                specificity=float(tn/(tn+fp)) if tn+fp else None,
                n=int(len(y)),confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]])

def stats(cache,rows):
    total=total2=count=freq_count=0
    freq_sum=None
    for row in rows.itertuples():
        x=np.load(cache/row.array).astype(np.float64)
        total+=x.sum(); total2+=np.square(x).sum(); count+=x.size
        s=x.sum(axis=(0,2))
        freq_sum=s if freq_sum is None else freq_sum+s
        freq_count+=x.shape[0]*x.shape[2]
    mean=total/count
    std=max(float(np.sqrt(max(total2/count-mean**2,0))),1e-6)
    return float(mean),std,((freq_sum/freq_count-mean)/std).astype(np.float32)

def record_predictions(rows,idx,p):
    df=pd.DataFrame({'i':idx,'p':p}).groupby('i').p.mean().reindex(np.arange(len(rows)))
    if df.isna().any(): raise RuntimeError('Missing predictions for a recording')
    return rows.reset_index(drop=True).assign(prob_abnormal=df.to_numpy())

@torch.no_grad()
def infer(model,loader,device,mask=None,baseline=None):
    model.eval()
    yy,pp,ii=[],[],[]
    for x,y,i in loader:
        x=x.to(device,non_blocking=True)
        if mask is not None:
            x[:,:,mask,:]=baseline[mask][None,None,:,None]
        p=model(x).softmax(1)[:,1].cpu().numpy()
        yy.extend(y.numpy()); pp.extend(p); ii.extend(i.numpy())
    return np.asarray(yy),np.asarray(pp),np.asarray(ii)

def plot_results(history,predictions,output):
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(history.epoch,history.loss,label='Training loss')
    ax[1].plot(history.epoch,history.val_balanced_accuracy,label='Validation balanced accuracy')
    ax[1].plot(history.epoch,history.val_auroc,label='Validation AUROC')
    for a in ax: a.set_xlabel('Epoch'); a.legend(fontsize=8)
    ax[1].set_ylim(0,1.02)
    fig.tight_layout(); fig.savefig(output/'training_curves.png',dpi=160); plt.close(fig)
    cm=confusion_matrix(predictions.label,predictions.prob_abnormal>=.5,labels=[0,1])
    fig,ax=plt.subplots(figsize=(4.4,4))
    im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Abnormal'],yticklabels=['Normal','Abnormal'],xlabel='Predicted',ylabel='True',title='Evaluation: EDF-level confusion matrix')
    fig.tight_layout(); fig.savefig(output/'confusion_matrix.png',dpi=160); plt.close(fig)
    fpr,tpr,_=roc_curve(predictions.label,predictions.prob_abnormal)
    fig,ax=plt.subplots(figsize=(5,4))
    ax.plot(fpr,tpr,label=f'AUROC = {roc_auc_score(predictions.label,predictions.prob_abnormal):.3f}')
    ax.plot([0,1],[0,1],'--',color='gray')
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Evaluation ROC (EDF level)')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'roc.png',dpi=160); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=0); p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='auto'); a=p.parse_args()
    if min(a.epochs,a.batch_size,a.threads)<=0 or a.workers<0: p.error('Invalid training settings')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(a.cache/'manifest.csv',dtype={'subject':str})
    train_all=manifest[manifest.split=='train'].reset_index(drop=True)
    test=manifest[manifest.split=='eval'].reset_index(drop=True)
    overlap=set(train_all.subject)&set(test.subject)
    if overlap: raise SystemExit(f'Official split overlap: {len(overlap)} patients; investigate before training.')
    folds=min(5,train_all.subject.nunique(),int(train_all.groupby('label').subject.nunique().min()))
    if folds<2: raise SystemExit('Need at least two training patients in each class.')
    for ti,vi in StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=a.seed).split(train_all,train_all.label,train_all.subject):
        train,val=train_all.iloc[ti].copy(),train_all.iloc[vi].copy()
        if train.label.nunique()==val.label.nunique()==2: break
    else: raise SystemExit('Could not form two-class patient-separated train/validation split.')
    assert not set(train.subject)&set(val.subject)
    assert test.label.nunique()==2
    pd.concat([train.assign(partition='train'),val.assign(partition='val'),test.assign(partition='eval')]).to_csv(a.out/'split.csv',index=False)
    mean,std,baseline=stats(a.cache,train)
    np.savez(a.out/'normalization.npz',mean=mean,std=std,baseline=baseline)
    (a.out/'preprocessing.json').write_text((a.cache/'config.json').read_text())
    def loader(rows,shuffle=False):
        return DataLoader(EEGDataset(a.cache,rows,mean,std),batch_size=a.batch_size,shuffle=shuffle,num_workers=a.workers,pin_memory=device.type=='cuda',persistent_workers=a.workers>0)
    tr,va,te=loader(train,True),loader(val),loader(test)
    for name,rows,ld in [('train',train,tr),('val',val,va),('eval',test,te)]:
        print(name,'patients',rows.subject.nunique(),'EDFs',len(rows),'segments',len(ld.dataset),flush=True)
    model=SpectrogramCNN().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    counts=train.groupby('label').segments.sum().reindex([0,1]).to_numpy()
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(2*counts),dtype=torch.float32,device=device))
    best=-1.; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=count=0
        for x,y,_ in tr:
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True); loss=criterion(model(x),y); loss.backward(); opt.step()
            total+=loss.item()*len(y); count+=len(y)
        y,pred,idx=infer(model,va,device)
        rec=record_predictions(val,idx,pred); vm=metrics(rec.label,rec.prob_abnormal)
        history.append(dict(epoch=epoch,loss=total/count,val_balanced_accuracy=vm['balanced_accuracy'],val_auroc=vm['auroc']))
        print(f"Epoch {epoch:02d} | loss {total/count:.4f} | val EDF AUROC {vm['auroc']:.4f} | balanced acc {vm['balanced_accuracy']:.4f}",flush=True)
        pd.DataFrame(history).to_csv(a.out/'history.csv',index=False)
        if vm['auroc']>best:
            best=vm['auroc']; torch.save({'model':model.state_dict(),'epoch':epoch,'val_auroc':best},a.out/'best.pt')
    ckpt=torch.load(a.out/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(ckpt['model'])
    y,pred,idx=infer(model,te,device); rec=record_predictions(test,idx,pred)
    rec.assign(predicted_label=(rec.prob_abnormal>=.5).astype(int)).to_csv(a.out/'eval_predictions.csv',index=False)
    result={'best_epoch':ckpt['epoch'],'validation_auroc':best,'eval_segment':metrics(y,pred),'eval_recording':metrics(rec.label,rec.prob_abnormal),'eval_patients':int(test.subject.nunique())}
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2))
    plot_results(pd.DataFrame(history),rec,a.out)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
