"""Fig.4 approximation. Binary logits, same spatial size as input."""
import torch
from torch import nn
import torch.nn.functional as F


def haar(x):
    a,b,c,d = [x[:,:,i::2,j::2] for i,j in [(0,0),(0,1),(1,0),(1,1)]]
    return (a+b+c+d)/2, ((a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2)


def inverse(x, details):
    h,v,t = details
    cells = torch.stack((x+h+v+t,x-h+v-t,x+h-v-t,x-h-v+t),2)
    return F.pixel_shuffle(cells.flatten(1,2)/2,2)


class Attention(nn.Module):
    def __init__(self,c,window=8,shift=0):
        super().__init__()
        self.w,self.s = window,shift
        self.block = nn.TransformerEncoderLayer(c,4,4*c,dropout=0.,activation='gelu')

    def forward(self,x):
        b,c,h,w = x.shape
        if not self.w:
            seq = x.flatten(2).permute(2,0,1)
            return self.block(seq).permute(1,2,0).reshape_as(x)
        # Offset non-overlapping windows without cyclic wrap-around.
        k,s = self.w,self.s
        pad = (s,(-w-s)%k,s,(-h-s)%k)
        def partition(y):
            return y.reshape(b,-1,H//k,k,W//k,k).permute(3,5,0,2,4,1).reshape(k*k,-1,y.size(1))
        y = F.pad(x,pad)
        H,W = y.shape[-2:]
        invalid = partition(F.pad(torch.ones_like(x[:,:1]),pad)).squeeze(-1).T == 0
        z = self.block(partition(y),src_key_padding_mask=invalid)
        return z.view(k,k,b,H//k,W//k,c).permute(2,5,3,0,4,1).reshape(b,c,H,W)[:,:,s:s+h,s:s+w]


def conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.ReLU())


class WaveUNet(nn.Module):
    def __init__(self,base=16):
        super().__init__()
        self.start = conv(3,base)
        self.down,self.up = nn.ModuleList(),nn.ModuleList()
        for i in range(3):
            c = base*2**i
            stages = [Attention(c)]
            if i:
                stages.append(Attention(c,8,4))
            self.down.append(nn.Sequential(*stages,conv(c,2*c)))
            self.up.append(nn.Sequential(nn.Conv2d(2*c,c,1),conv(c,c)))
        self.global_block = Attention(8*base,0)
        self.head = nn.Conv2d(base,1,1)

    def forward(self,x):
        h,w = x.shape[-2:]
        x = self.start(F.pad(x,(0,-w%8,0,-h%8)))
        skips = []
        for block in self.down:
            x,high = haar(x)
            skips.append(high)
            x = block(x)
        x = self.global_block(x)
        for block,high in zip(reversed(self.up),reversed(skips)):
            x = block[1](inverse(block[0](x),high))
        return self.head(x)[:,:,:h,:w]


def predict(rgb,weights):
    net = WaveUNet()
    net.load_state_dict(torch.load(weights,map_location='cpu'))
    with torch.no_grad():
        return net.eval()(torch.tensor(rgb,dtype=torch.float32).permute(2,0,1)[None]/255)[0,0].numpy() >= 0


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import numpy as np
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--save',default='foreground.pt')
    p.add_argument('--crop',type=int,default=256)
    a = p.parse_args()
    paths = sorted(f for f in (a.folder/'images').glob('*') if f.suffix.lower() in ('.png','.jpg','.jpeg'))
    if not paths:
        p.error('Expected images/ and masks/ under folder')
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = WaveUNet().to(device)
    opt = torch.optim.Adam(net.parameters(),lr=0.0003)
    for epoch in range(a.epochs):
        total = 0
        for i in torch.randperm(len(paths)):
            f = paths[int(i)]
            x = np.array(Image.open(f).convert('RGB'))
            y = np.array(Image.open(a.folder/'masks'/(f.stem+'.png')).convert('L'))>0
            if a.crop:
                i,j = [int(torch.randint(max(1,d-a.crop+1),(1,))) for d in y.shape]
                x,y = x[i:i+a.crop,j:j+a.crop],y[i:i+a.crop,j:j+a.crop]
            opt.zero_grad()
            logits = net(torch.tensor(x,device=device).float().permute(2,0,1)[None]/255)
            loss = F.binary_cross_entropy_with_logits(logits[0,0],torch.tensor(y,device=device).float())
            loss.backward()
            opt.step()
            total += loss.item()
        print(epoch+1,total/len(paths))
        torch.save(net.state_dict(),a.save)

