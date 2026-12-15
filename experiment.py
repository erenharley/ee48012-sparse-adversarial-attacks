"""Sparse masks on the CIFAR-10 test split, EE 48012."""
import argparse, csv, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms as T, models
from report import build

EPS = 2/255
STEPS = 10
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class Classifier(nn.Module):
    """Normalize raw RGB inside a CIFAR-stem ResNet-18."""
    def __init__(self):
        super().__init__()
        self.net = models.resnet18(weights=None, num_classes=10)
        self.net.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
        self.net.maxpool = nn.Identity()
        for key, values in [('mean',[.4914,.4822,.4465]),('std',[.247,.2435,.2616])]:
            self.register_buffer(key,torch.tensor(values).view(1,3,1,1))

    def forward(self,x):
        """Map unstandardized RGB to ten logits."""
        return self.net((x-self.mean)/self.std)


def loader(train):
    """Keep test examples in dataset order."""
    ops = [T.RandomCrop(32,padding=4),T.RandomHorizontalFlip()] if train else []
    ds = datasets.CIFAR10('data',train=train,download=True,transform=T.Compose(ops+[T.ToTensor()]))
    return torch.utils.data.DataLoader(ds,128 if train else 64,shuffle=train)


def train_clean(model,path):
    """Follow Self-Study 2, section 4.2, saving final clean weights."""
    if path.exists():
        raise FileExistsError(path)
    data = loader(True)
    opt = torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
    for epoch in range(100):
        for i,(x,y) in enumerate(data):
            t = epoch+i/len(data)
            opt.param_groups[0]['lr'] = .1*((i+1)/len(data) if epoch==0 else
                                             .5*(1+math.cos(math.pi*(t-1)/99)))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(DEVICE)),y.to(DEVICE))
            loss.backward()
            opt.step()
        print('Epoch',epoch+1,'last loss',loss.item(),flush=True)
    torch.save(model.net.state_dict(),path)


def restore(model,path):
    """Accept plain, wrapped or sequential torchvision state dictionaries."""
    state = torch.load(path,map_location='cpu',weights_only=True)
    for key in ('model_state_dict','state_dict','model','net'):
        if key in state:
            state = state[key]
            break
    prefix = next(k[:-len('conv1.weight')] for k in state
                  if k.endswith('conv1.weight') and state[k].shape==(64,3,3,3))
    model.net.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})


def maps(model,x,y):
    """Return true-class and true-minus-target evidence maps in pixel coordinates."""
    features = []
    hook = model.net.layer4.register_forward_hook(lambda m,a,b: features.append(b))
    try:
        z = model(x.detach().requires_grad_())
    finally:
        hook.remove()
    a, = features
    assert a.shape[-2:]==(4,4)
    source = z.gather(1,y[:,None])
    target = z.gather(1,((y+1)%10)[:,None])
    result = []
    for j,score in enumerate((source,source-target)):
        g, = torch.autograd.grad(score.sum(),a,retain_graph=(j==0))
        heat = (g.mean((2,3),keepdim=True)*a.detach()).sum(1,keepdim=True).relu()
        heat = F.interpolate(heat,(32,32),mode='bilinear',align_corners=False)
        result.append(heat/heat.amax((2,3),keepdim=True).clamp_min(1e-12))
    return result


def binary(scores,k):
    """Select k distinct spatial positions per image, shared across RGB."""
    flat = scores.flatten(1)
    return torch.zeros_like(flat).scatter_(1,flat.topk(k,1).indices,1).view_as(scores)


def attack(model,x,y,targeted,k,start,initial,learn):
    """Alternate projected sign ascent with optional straight-through score ascent."""
    scores = start.clone()
    delta = initial.clone()
    label = (y+1)%10 if targeted else y
    for _ in range(STEPS):
        scores.requires_grad_(learn)
        delta.requires_grad_()
        hard = binary(scores,k)
        gate = hard+(scores-scores.detach()) if learn else hard
        adv = (x+gate*delta).clamp(0,1)
        objective = F.cross_entropy(model(adv),label,reduction='sum')*(-1 if targeted else 1)
        grads = torch.autograd.grad(objective,(delta,scores) if learn else (delta,))
        delta = (delta.detach()+.25*EPS*grads[0].sign()).clamp(-EPS,EPS)
        if learn:
            g = grads[1]
            scores = scores.detach()+.15*g/g.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-12)
    mask = binary(scores.detach(),k)
    adv = (x+mask*delta).clamp(0,1)
    assert ((mask==0)|(mask==1)).all() and (mask.sum((1,2,3))==k).all()
    assert (adv-x).abs().max()<=EPS+1e-6 and ((adv!=x).any(1).sum((1,2))<=k).all()
    pred = model(adv).argmax(1)
    return (pred==label if targeted else pred!=y),mask


def evaluate(model,out,repo):
    """Log paired binary outcomes and retain the first five eligible images."""
    model.eval().requires_grad_(False)
    rows, examples = [], []
    seen = 0
    for X,Y in loader(False):
        X,Y = X.to(DEVICE),Y.to(DEVICE)
        ok = model(X).argmax(1)==Y
        ids = ok.nonzero().flatten().tolist()
        x,y = X[ok],Y[ok]
        batch = [dict(index=seen+i,y=int(Y[i])) for i in ids]
        seen += len(Y)
        if not batch:
            continue
        n = min(5-len(examples),len(batch))
        pictures = {'image':x[:n].cpu()}
        random = torch.rand_like(x[:,:1])
        initial = torch.empty_like(x).uniform_(-EPS,EPS)
        for mode,heat in zip('UT',maps(model,x,y)):
            pictures[mode] = heat[:n].cpu()
            # Randomize exact ties before ranking, then match both score distributions.
            order = random.flatten(1).argsort(1)
            rank = heat.flatten(1).gather(1,order).argsort(dim=1,stable=True)
            cam = order.gather(1,rank).argsort(1).view_as(heat).float()/1023
            rnd = order.argsort(1).view_as(heat).float()/1023
            for k in (256,512):
                for name,s in [('R',rnd),('C',cam),('LR',rnd),('LC',cam)]:
                    key = mode+str(k)+name
                    hit,m = attack(model,x,y,mode=='T',k,s,initial,name.startswith('L'))
                    pictures[key] = m[:n].cpu()
                    for row,h in zip(batch,hit.tolist()):
                        row[key] = int(h)
        examples.extend([{**{key:v[i].numpy() for key,v in pictures.items()},
                          'index':batch[i]['index'],'y':batch[i]['y']} for i in range(n)])
        rows.extend(batch)
        print(seen,'/ 10000',flush=True)
    assert seen==10000 and len(examples)==5
    with (out/'outcomes.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    build(out,rows,examples,repo)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=Path('clean.pt'))
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--repo',default='https://github.com/erenharley/ee48012-sparse-adversarial-attacks')
    args = parser.parse_args()
    torch.manual_seed(0)
    net = Classifier().to(DEVICE)
    if args.train:
        train_clean(net,args.checkpoint)
    restore(net,args.checkpoint)
    torch.manual_seed(0)
    evaluate(net,Path('.'),args.repo)
