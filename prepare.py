"""Convert TUAB EDF recordings into shared grayscale STFT arrays."""
import argparse, csv, json, random, re, hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly, spectrogram

CHANNELS='FP1 FP2 F7 F3 FZ F4 F8 T3 C3 CZ C4 T4 T5 P3 PZ P4 T6 O1 O2'.split()
ALIASES={'T7':'T3','T8':'T4','P7':'T5','P8':'T6'}

def channel_name(name):
    name=re.sub(r'^EEG\s+','',name.upper().strip())
    name=re.sub(r'[- ](?:REF|LE|AR|AVG)$','',name).strip()
    return ALIASES.get(name,name)

def make_specs(data,sample_rate,config):
    fs=config['fs']
    ratio=Fraction(float(fs)/float(sample_rate)).limit_denominator(10000)
    data=resample_poly(data,ratio.numerator,ratio.denominator,axis=-1)
    if config['average_reference']:
        data=data-data.mean(axis=0,keepdims=True)
    seg=round(fs*config['segment_seconds'])
    win=round(fs*config['window_seconds'])
    hop=round(fs*config['hop_seconds'])
    n=min(data.shape[-1]//seg,config['max_segments'])
    if n==0: raise ValueError('Recording shorter than one complete segment')
    x=data[:,:n*seg].reshape(len(CHANNELS),n,seg).transpose(1,0,2)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite EEG samples')
    x=(x-x.mean(axis=-1,keepdims=True))/np.maximum(x.std(axis=-1,keepdims=True),1e-12)
    f,t,power=spectrogram(x,fs=fs,window='hann',nperseg=win,noverlap=win-hop,
                          detrend=False,scaling='density',mode='psd',axis=-1)
    keep=f<=config['fmax']
    images=np.log10(np.maximum(power[:,:,keep,:].mean(axis=1),1e-10))
    return images.astype(np.float32),f[keep],t

def read_record(path,config):
    import mne
    raw=mne.io.read_raw_edf(str(path),preload=False,verbose='ERROR')
    try:
        mapping={}
        for name in raw.ch_names: mapping.setdefault(channel_name(name),name)
        missing=set(CHANNELS)-mapping.keys()
        if missing: raise ValueError(f'Missing channels: {sorted(missing)}')
        fs=raw.info['sfreq']
        start=round(config['skip_seconds']*fs)
        stop=min(raw.n_times,start+round(config['segment_seconds']*config['max_segments']*fs))
        if start>=stop: raise ValueError('No samples after skip_seconds')
        data=raw.get_data(picks=[mapping[c] for c in CHANNELS],start=start,stop=stop)*1e6
        return make_specs(data,fs,config)
    finally: raw.close()

def identify(path,root):
    parts=[p.lower() for p in path.relative_to(root).parts[:-1]]
    split=next((p for p in parts if p in ('train','eval')),None)
    label=next((p for p in parts if p in ('normal','abnormal')),None)
    if split is None or label is None: return None
    return dict(split=split,label=int(label=='abnormal'),subject=path.stem.split('_')[0],
                record=path.relative_to(root).as_posix())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--fs',type=int,default=100)
    p.add_argument('--segment-seconds',type=float,default=10)
    p.add_argument('--window-seconds',type=float,default=2)
    p.add_argument('--hop-seconds',type=float,default=.25)
    p.add_argument('--fmax',type=float,default=45)
    p.add_argument('--max-segments',type=int,default=12)
    p.add_argument('--skip-seconds',type=float,default=0)
    p.add_argument('--no-average-reference',action='store_true')
    p.add_argument('--limit-per-class',type=int,default=0)
    a=p.parse_args()
    if not (0<a.hop_seconds<=a.window_seconds<=a.segment_seconds and 0<a.fmax<=a.fs/2 and a.max_segments>0 and a.skip_seconds>=0 and a.limit_per_class>=0 and a.fs>0 and round(a.fs*a.hop_seconds)>=1):
        p.error('Invalid STFT/segment settings')
    config=dict(fs=a.fs,segment_seconds=a.segment_seconds,window_seconds=a.window_seconds,
                hop_seconds=a.hop_seconds,fmax=a.fmax,max_segments=a.max_segments,
                skip_seconds=a.skip_seconds,average_reference=not a.no_average_reference,
                channels=CHANNELS,limit_per_class=a.limit_per_class,data_root=str(a.data.resolve()))
    a.cache.mkdir(parents=True,exist_ok=True)
    (a.cache/'arrays').mkdir(exist_ok=True)
    cfg=a.cache/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise SystemExit('Cache has different settings; use another directory.')
    cfg.write_text(json.dumps(config,indent=2))
    paths=[(path,row) for path in sorted(a.data.rglob('*.edf')) if (row:=identify(path,a.data)) is not None]
    if not paths: raise SystemExit('No train/eval normal/abnormal EDFs found.')
    if a.limit_per_class:
        rng=random.Random(42); limited=[]
        for s in ('train','eval'):
            for l in (0,1):
                group=[pair for pair in paths if pair[1]['split']==s and pair[1]['label']==l]
                rng.shuffle(group); limited.extend(group[:a.limit_per_class])
        paths=sorted(limited)
    manifest,failures,axes=[],[],None
    for i,(path,row) in enumerate(paths,1):
        rel='arrays/'+hashlib.sha256(row['record'].encode()).hexdigest()[:24]+'.npy'
        dst=a.cache/rel
        try:
            if dst.exists() and (a.cache/'axes.npz').exists():
                count=np.load(dst,mmap_mode='r').shape[0]
                with np.load(a.cache/'axes.npz') as z: f,t=z['freqs'],z['times']
            else:
                images,f,t=read_record(path,config)
                tmp=dst.with_suffix('.tmp.npy'); np.save(tmp,images); tmp.replace(dst)
                count=len(images)
            if axes is None:
                axes=(f,t); np.savez(a.cache/'axes.npz',freqs=f,times=t)
            manifest.append(dict(**row,array=rel,segments=count))
        except Exception as exc: failures.append(dict(record=row['record'],error=str(exc)))
        if i%25==0 or i==len(paths): print(f'{i}/{len(paths)} EDFs | {len(manifest)} successful | {len(failures)} skipped',flush=True)
    for name,rows,cols in [('manifest.csv',manifest,['split','label','subject','record','array','segments']),('skipped.csv',failures,['record','error'])]:
        with (a.cache/name).open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=cols); writer.writeheader(); writer.writerows(rows)
    if {(r['split'],r['label']) for r in manifest}!={(s,l) for s in ('train','eval') for l in (0,1)}:
        raise SystemExit('Missing a class/split; inspect skipped.csv.')
    print('Cache:',a.cache)

if __name__=='__main__': main()
