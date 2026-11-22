import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from functools import lru_cache

class SpectrogramCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU())
        self.features = nn.Sequential(block(1,16), nn.MaxPool2d(2),
                                      block(16,32), nn.MaxPool2d(2),
                                      block(32,64), block(64,64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((8,1)), nn.Flatten(),
                                  nn.Dropout(.2), nn.Linear(512,2))
    def forward(self,x):
        return self.head(self.features(x))

@lru_cache(maxsize=64)
def load_array(path):
    return np.load(path,mmap_mode='r')

class EEGDataset(Dataset):
    def __init__(self,cache,rows,mean,std):
        self.cache=cache
        self.rows=rows.reset_index(drop=True)
        self.mean,self.std=mean,std
        self.items=[(i,j) for i,n in enumerate(self.rows.segments) for j in range(int(n))]
    def __len__(self): return len(self.items)
    def __getitem__(self,index):
        i,j=self.items[index]
        row=self.rows.iloc[i]
        image=load_array(str(self.cache/row['array']))[j]
        image=((image-self.mean)/self.std).astype(np.float32)
        return torch.from_numpy(image[None]),int(row.label),i
