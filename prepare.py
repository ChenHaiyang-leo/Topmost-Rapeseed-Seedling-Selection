"""Convert the paper repository's numbered image and polygon archives."""
import argparse
import json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from io import BytesIO


def prepare(images,annotations,out):
    for folder in ['images','masks','check']:
        (out/folder).mkdir(parents=True,exist_ok=True)
    with ZipFile(images) as pics, ZipFile(annotations) as labels:
        files = {Path(k).stem:k for k in labels.namelist() if k.endswith('.json')}
        count = 0
        for name in pics.namelist():
            key = Path(name).stem
            if not key.isdigit() or key not in files or Path(name).suffix.lower() not in ['.png','.jpg','.jpeg']:
                continue
            data = json.loads(labels.read(files[key]))
            rgb = np.array(Image.open(BytesIO(pics.read(name))).convert('RGB'))
            if rgb.shape[:2]!=(data['imageHeight'],data['imageWidth']):
                raise ValueError(name)
            mask = np.zeros(rgb.shape[:2],np.uint8)
            for obj in data['shapes']:
                if obj['label']=='seedlings':
                    cv2.fillPoly(mask,[np.rint(obj['points']).astype(np.int32)],255)
            Image.fromarray(rgb).save(out/'images'/(key+'.png'))
            Image.fromarray(mask).save(out/'masks'/(key+'.png'))
            if count%50==0:
                rgb[cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0] = (255,0,0)
                Image.fromarray(rgb).save(out/'check'/(key+'.png'))
            count += 1
        print('Converted pairs:',count)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('images')
    p.add_argument('annotations')
    p.add_argument('out',type=Path)
    args = p.parse_args()
    prepare(args.images,args.annotations,args.out)
