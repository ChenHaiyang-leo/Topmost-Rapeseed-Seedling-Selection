"""Plant grouping (operational interpretation of §2.6), graph and ranking."""
from collections import Counter, defaultdict
from fractions import Fraction
import numpy as np
from scipy import ndimage as ndi
from junction import components, points, K, unit


def trace(mask,starts,targets):
    """Walk the skeleton, suppress corner shortcuts, reject tied continuations."""
    start = min(starts,key=lambda p: mask[max(0,p[1]-1):p[1]+2,max(0,p[0]-1):p[0]+2].sum())
    path = [start]
    seen = {start}
    h,w = mask.shape
    landmark = []
    while path:
        x,y = path[-1]
        if (x,y) in targets:
            landmark = path.copy()
        options = []
        for dx,dy in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]:
            u,v = x+dx,y+dy
            if 0<=u<w and 0<=v<h and mask[v,u] and (u,v) not in seen:
                if dx*dy and (mask[y,u] or mask[v,x]):
                    continue
                options.append((u,v))
        if not options:
            break
        if len(options)>1:
            heading = unit(np.subtract(path[-1],path[-min(len(path),6)]))
            scores = [heading@unit(np.subtract(o,path[-1])) for o in options]
            if scores.count(max(scores))>1:
                return landmark if (x,y) in targets else []
            options = [options[np.argmax(scores)]]
        path.append(options[0])
        seen.add(path[-1])
    return landmark


def group(organs,axis,records,relaxed=False):
    leaf,stem,root = organs
    cut = axis.copy()
    for rec in records:
        if rec['kind']=='crossover':
            x,y = rec['q']
            # Separate the terminating stem without cutting a continuing stem.
            def sample(key,t):
                u,v = np.rint(np.array([x,y])+t*np.array(rec[key])).astype(int)
                if 0<=v<len(cut) and 0<=u<cut.shape[1]:
                    return v,u
                return None
            ends = [sample(key,2) for key in ('a','b')]
            continuous = all(pt is not None and axis[pt] for pt in ends)
            for t in range(int(continuous),3):
                pt = sample('c',t)
                if pt is not None:
                    cut[pt] = False
    roots,_ = components(root)
    parts,n = components(cut)
    ids = np.zeros_like(parts)
    landmarks = set(points(cut))
    paths = {}
    for i in range(1,n+1):
        m = parts==i
        if m.sum()<5:
            continue
        near = ndi.binary_dilation(m,K,iterations=3)
        rs = set(roots[near])-{0}
        path = []
        if len(rs)==1:
            starts = np.argwhere(m & ndi.binary_dilation(roots==next(iter(rs)),K,iterations=3))[:,::-1]
            path = trace(m,list(map(tuple,starts.tolist())),landmarks)
        if path or relaxed:
            k = len(paths)+1
            paths[k] = path
            ids[m] = k
    # Extend ownership to stem thickness and then to uniquely attached organs.
    result = np.zeros_like(ids)
    if paths:
        dist,index = ndi.distance_transform_edt(ids==0,return_indices=True)
        near = ids[tuple(index)]
        valid = stem & (dist<=6)
        result[valid] = near[valid]
        for organ in (root,leaf):
            regions,num = components(organ)
            for j in range(1,num+1):
                region = regions==j
                votes = set(ids[ndi.binary_dilation(region,K,iterations=3 if organ is root else 2)])-{0}
                if len(votes)==1:
                    result[region] = next(iter(votes))
                elif relaxed and votes:
                    result[region] = near[region]
    return result,paths


def assign(ids,records):
    for rec in records:
        if rec.get('status')!='local':
            continue
        def lookup(p):
            x,y = p
            return set(ids[max(y-1,0):y+2,max(x-1,0):x+2].ravel())-{0}
        upper = lookup(rec['p'])
        lower = set()
        for t in (3,4,5):
            lower.update(lookup(np.rint(rec['q']+t*np.array(rec['c'])).astype(int)))
        if len(upper)!=1 or len(lower)!=1:
            rec.update(status='undetermined',reason='assignment')
        else:
            u,v = int(upper.pop()),int(lower.pop())
            rec.update(upper=u,lower=v,status='self' if u==v else 'inter')


def rank(areas,records):
    counts = Counter((r['upper'],r['lower']) for r in records if r.get('status')=='inter')
    edges = {(a,b) for a,b in counts if not counts[b,a]}
    conflict = {a for a,b in counts if counts[b,a]}
    reach = defaultdict(set)
    for a,b in edges:
        reach[a].add(b)
    for k in areas:
        for a in areas:
            if k in reach[a]:
                reach[a].update(reach[k])
    cyclic = {k for k in areas if k in reach[k]}
    confirmed = {(a,b) for a,b in edges if a not in reach[b]}
    rows = []
    for k,area in areas.items():
        inc = any(b==k for a,b in confirmed)
        out = any(a==k for a,b in confirmed)
        tier = 3 if inc else 1 if out and k not in conflict|cyclic else 2
        scores,total = [],0
        for j in areas:
            a,b = counts[k,j],counts[j,k]
            if a+b:
                scores.append(Fraction(a-b,a+b))
                total += a+b
        R = float(sum(scores)/len(scores)) if scores else None
        rows.append(dict(id=k,tier=tier,R=R,N=total,area=area,cycle=k in cyclic,conflict=k in conflict))
    rows.sort(key=lambda r:(r['tier'],not r['N'],-(r['R'] or 0),-r['N'],-r['area'],r['id']))
    return dict(top=rows[0]['id'] if rows else None,ranking=rows,
                pairs=[dict(upper=a,lower=b,count=c,confirmed=(a,b) in confirmed) for (a,b),c in counts.items()])





