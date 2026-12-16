"""Paper §§2.3–2.5. Public points use (x,y), arrays use [y,x]."""
import itertools
import cv2
import numpy as np
from scipy import ndimage as ndi

K = np.ones((3,3),np.uint8)


def components(mask):
    return ndi.label(mask,K)


def contour(mask):
    return mask & ~ndi.binary_erosion(mask,K)


def ring(x):
    h,w = x.shape
    a = np.pad(x,1)
    return [a[i:i+h,j:j+w] for i,j in [(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0),(0,0)]]


def transitions(p):
    return sum((~a & b).astype(np.uint8) for a,b in zip(p,p[1:]+p[:1]))


def thin(mask):
    x = mask.astype(bool)
    while True:
        changed = False
        for step in (0,1):
            p = ring(x)
            n,e,s,w = p[::2]
            count = sum(q.astype(np.uint8) for q in p)
            lock = (n&w&(s|e)) if step else (e&s&(n|w))
            remove = x & (count>=2) & (count<=6) & (transitions(p)==1) & ~lock
            if remove.any():
                x[remove] = False
                changed = True
        if not changed:
            return x


def points(lines):
    labels,num = components(lines & (transitions(ring(lines))>=3))
    for i,sl in enumerate(ndi.find_objects(labels),1):
        yx = np.argwhere(labels[sl]==i)
        pos = yx[np.argmin(((yx-yx.mean(0))**2).sum(1))]
        yield int(pos[1]+sl[1].start),int(pos[0]+sl[0].start)


def unit(v):
    return v/max(np.linalg.norm(v),1e-9)


def arms(line,r):
    # Separate branches outside a 3x3 core. Use the outermost pixels for direction.
    y,x = np.mgrid[-r:r+1,-r:r+1]
    dist = np.maximum(abs(x),abs(y))
    labels,num = components(line & (dist>1))
    for i in range(1,num+1):
        m = labels==i
        if not (m & (dist==2)).any():
            continue
        tip = m & (dist==dist[m].max())
        yield unit(np.array([x[tip].mean(),y[tip].mean()]))


def classify(rgb,fg,line,grad,r,offset,thresholds):
    angle,gmin,ratio,dmin,eps = thresholds
    branches = list(arms(line,r))
    y,x = np.mgrid[-r:r+1,-r:r+1]
    def strip(v,width):
        along = x*v[0]+y*v[1]
        return (along>=1.5) & (abs(x*v[1]-y*v[0])<=width)
    best = None
    for a,b in itertools.combinations(range(len(branches)),2):
        u,v = branches[a],branches[b]
        dev = np.degrees(np.arccos(np.clip(-u@v,-1,1)))
        boundary = (strip(u,0.8)|strip(v,0.8))
        boundary[r,r] = True
        g = grad[boundary].mean()
        normal = unit(u-v)[::-1]*[-1,1]
        for j,c in enumerate(branches):
            if j in (a,b):
                continue
            before,after = strip(c,0.95),strip(-c,0.95)
            density = line[after].mean()/max(line[before].mean(),1e-9)
            diff = np.linalg.norm(rgb[after].mean(0)-rgb[before].mean(0))
            P,T,D = bool(dev<=angle and g>=gmin),bool(density<=ratio and line[before].any()),bool(diff>=dmin)
            key = (P and T and D,P,-dev,-density,diff)
            if best is None or key>best[0]:
                best = key,dict(deviation=float(dev),gradient=float(g),ratio=float(density),
                                color=float(diff),P=P,T=T,D=D,a=u.tolist(),b=v.tolist(),c=c.tolist()),normal,c,boundary
    if best is None:
        return dict(kind='anatomical',reason='branches_unresolved')
    key,rec,n,c,boundary = best
    if not key[0]:
        return dict(rec,kind='anatomical')
    z = n@c
    rec.update(kind='crossover',status='undetermined',z=float(z))
    if abs(z)<=eps:
        return dict(rec,reason='tangent')
    d = -np.sign(z)*n
    dx,dy = np.rint(offset*d).astype(int)
    patch = (abs(x-dx)<=1)&(abs(y-dy)<=1)
    if patch.sum()!=9 or np.any(patch & ((x*d[0]+y*d[1]<=0)|(boundary & line))):
        return dict(rec,reason='invalid_patch')
    support = float(fg[patch].mean())
    rec.update(support=support,delta=[int(dx),int(dy)])
    if support<0.77:
        return dict(rec,reason='foreground')
    return dict(rec,status='local')


def analyze(image,fg,organs,offset=4,window=15,thresholds=(15,.10,.50,.07,.10)):
    if window<7 or window%2==0:
        raise ValueError('Use an odd window >=7')
    leaf,stem,root = organs
    axis = thin(stem)
    lines = contour(leaf)|axis|contour(ndi.binary_fill_holes(root))
    rgb = image.astype(np.float32)/255
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    grad = cv2.magnitude(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))/4
    r = window//2
    arrays = [np.pad(a,((r,r),(r,r))+((0,0),)*(a.ndim-2)) for a in (rgb,fg,lines,grad)]
    records = []
    for x,y in points(lines):
        patches = [a[y:y+window,x:x+window] for a in arrays]
        rec = classify(*patches,r,offset,thresholds)
        rec['q'] = [x,y]
        if 'delta' in rec:
            rec['p'] = [x+rec['delta'][0],y+rec['delta'][1]]
        records.append(rec)
    return axis,lines,records

