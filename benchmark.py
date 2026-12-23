"""Fixed image IDs; no filtering or ground truth in prediction."""
import argparse
import json
from precision import ROOT, Pose, calibrate
import cv2
import numpy as np

def run(split,views):
    ids=range(40) if split=='rgb' else range(40,80)
    model=Pose()
    raw=[]
    for i in ids:
        file=ROOT/'data'/split/f'{i:08d}.jpg'
        img=cv2.imdecode(np.frombuffer(file.read_bytes(),dtype=np.uint8),1)
        if img is None: raise ValueError(file)
        raw.append(model.predict(img,views))
    raw=np.stack(raw)
    assert raw.shape==(40,21,3) and np.isfinite(raw).all()
    scales=json.loads((ROOT/'data/evaluation_scale.json').read_text())
    calibrated=np.stack([calibrate(p,scales[i]) for p,i in zip(raw,ids)])
    # Evaluation only, after freezing all predictions.
    gt=np.array(json.loads((ROOT/'data/evaluation_xyz.json').read_text()))[list(ids)]
    gt-=gt[:,:1].copy()
    result=dict(split=split,ids=list(ids),views=views)
    for name,points in [('rgb',raw),('with_reference_length',calibrated)]:
        errors=np.linalg.norm(points-gt,axis=-1)*1000
        result[name]=dict(wrist_relative_mpjpe_mm=float(errors.mean()),
                          per_frame_mm=errors.mean(1).round(3).tolist())
        print(name,errors.mean(),flush=True)
    (ROOT/f'benchmark_{split}.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--split',choices=['rgb','holdout'],default='rgb')
    args.add_argument('--views',type=int,default=5)
    run(**vars(args.parse_args()))

