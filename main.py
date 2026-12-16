"""Run with python main.py --demo or python main.py --help."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from junction import analyze,components
from plants import group,assign,rank


def demo():
    leaf,stem,root = np.zeros((3,512,512),np.uint8)
    truth = np.zeros_like(leaf)
    for x in [150,340]:
        cv2.ellipse(root,(x,420),(16,36),0,0,360,1,-1)
        cv2.line(stem,(x,384),(x,218),1,5)
        for sign in (-1,1):
            end = (x+sign*60,158)
            cv2.line(stem,(x,218),end,1,5)
            cv2.ellipse(leaf,(end[0],132),(34,29),0,0,360,1,-1)
        if x==150:
            cv2.line(stem,(150,270),(245,270),1,5)
            cv2.rectangle(leaf,(240,245),(300,295),1,-1)
            truth = leaf|stem|root
        else:
            cv2.line(stem,(340,340),(270,340),1,5)
            cv2.line(stem,(270,340),(270,296),1,5)
    stem[leaf+root>0] = 0
    stem[296:305,267:274] = 0
    stem[296:306,270] = 1
    stem[267:274,230:240] = 0
    stem[270,229:240] = 1
    rgb = np.zeros((512,512,3),np.uint8)
    rgb[root>0] = [136,86,40]
    rgb[stem>0] = [98,210,49]
    rgb[296:342,267:274][stem[296:342,267:274]>0] = [70,100,35]
    rgb[leaf>0] = [98,210,49]
    truth[267:274,229:240] = stem[267:274,229:240]
    return rgb,(leaf>0,stem>0,root>0),truth>0


def estimate(rgb,fg):
    if fg is None:
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        flag = cv2.THRESH_BINARY_INV if np.median(gray[0])>120 else cv2.THRESH_BINARY
        fg = cv2.threshold(gray,0,1,flag|cv2.THRESH_OTSU)[1]>0
    labs,_ = components(fg)
    fg = fg & (np.bincount(labs.ravel())[labs]>=30)
    red,green,blue = rgb.astype(float).transpose(2,0,1)
    root = fg & (red>green*1.05)
    leaf = ndi.binary_opening(fg & ~root,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    return leaf,fg & ~(root|leaf),root


def run(rgb,organs,fg=None,ids=None,relaxed=False,offset=4,window=15):
    if fg is None:
        fg = np.logical_or.reduce(organs)
    if any(m.shape!=rgb.shape[:2] for m in (*organs,fg)) or (ids is not None and ids.shape!=fg.shape):
        raise ValueError('Masks must match the RGB image')
    axis,lines,records = analyze(rgb,fg,organs,offset,window)
    paths = {}
    if ids is None:
        ids,paths = group(organs,axis,records,relaxed)
    ids = np.where(fg,ids,0)
    assign(ids,records)
    report = rank({int(k):int(n) for k,n in zip(*np.unique(ids,return_counts=True)) if k},records)
    report.update(junctions=records,axes=paths,window=window,offset=offset)
    top = ids==(report['top'] or -1)
    overlay = rgb.copy()
    overlay[lines] = [65,160,255]
    for rec in records:
        color = (255,52,40) if rec['kind']=='crossover' else (255,240,65)
        cv2.circle(overlay,tuple(rec['q']),3,color,-1)
        if 'p' in rec:
            cv2.line(overlay,tuple(rec['q']),tuple(rec['p']),(255,255,255),1)
    return report,dict(rgb=rgb,foreground=fg,leaf=organs[0],stem=organs[1],root=organs[2],
                       lines=lines,axis=axis,instances=ids.astype(np.uint16),overlay=overlay,
                       top=top,selected=rgb*top[:,:,None])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--demo',action='store_true')
    src.add_argument('--rgb')
    p.add_argument('--organs',type=Path,help='directory with leaf.png stem.png root.png')
    p.add_argument('--foreground')
    p.add_argument('--weights')
    p.add_argument('--instances',help='optional reference plant IDs, for isolated ordering tests')
    p.add_argument('--out',type=Path,default=Path('result'))
    p.add_argument('--offset',type=int,default=4)
    p.add_argument('--window',type=int,default=15)
    p.add_argument('--relaxed',action='store_true')
    args = p.parse_args()
    fg,ids = None,None
    def read(f):
        return np.array(Image.open(f).convert('L'))>0
    if args.demo:
        rgb,organs,truth = demo()
    else:
        rgb = np.array(Image.open(args.rgb).convert('RGB'))
        if args.foreground:
            fg = read(args.foreground)
        elif args.weights:
            from model import predict
            fg = predict(rgb,args.weights)
        if args.organs:
            organs = tuple(read(args.organs/(name+'.png')) for name in ('leaf','stem','root'))
        else:
            organs = estimate(rgb,fg)
            args.relaxed = True
        if args.instances:
            ids = np.asarray(Image.open(args.instances))
    report,images = run(rgb,organs,fg,ids,args.relaxed,args.offset,args.window)
    report.update(mode='synthetic' if args.demo else 'manual' if args.organs else 'estimated',
                  relaxed=args.relaxed,provided_ids=ids is not None)
    if args.demo:
        images['truth'] = truth
        report['iou'] = float((truth&images['top']).sum()/(truth|images['top']).sum())
    args.out.mkdir(exist_ok=True,parents=True)
    for k,v in images.items():
        Image.fromarray(v.astype('uint8')*255 if v.dtype==bool else v).save(args.out/(k+'.png'))
    (args.out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('mode',report['mode'],'top',report['top'],'junctions',len(report['junctions']),
          'pairs',report['pairs'],'IoU',report.get('iou'))


if __name__=='__main__':
    main()


