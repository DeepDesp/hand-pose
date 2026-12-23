from hand import *
import json

def shape_error(p,y):
    # Diagnostic only. Rotation, scale and translation use ground truth.
    a=p-p.mean(0)
    b=y-y.mean(0)
    u,s,vt=np.linalg.svd(a.T@b)
    sign=np.sign(np.linalg.det(u@vt))
    u[:,-1]*=sign
    s[-1]*=sign
    return np.linalg.norm(a@u@vt*s.sum()/(a*a).sum()-b,axis=1)*1000

def evaluate():
    out={}
    with detector() as model:
        for tag in ['OK','Rock','Paper','Scissors']:
            counts=Counter()
            for f in sorted((ROOT/'data'/tag).glob('*.jpg')):
                _,p=infer(model,cv2.imdecode(np.frombuffer(f.read_bytes(),np.uint8),1))
                counts['Missing' if p is None else gesture(p)]+=1
            out[tag]=dict(counts)
            print(tag,counts,flush=True)
        total=sum(sum(v.values()) for v in out.values())
        correct=sum(v.get(k,0) for k,v in out.items())
        out['accuracy']=correct/total
        gt=np.array(json.loads((ROOT/'data/evaluation_xyz.json').read_text()))
        files=sorted((ROOT/'data/rgb').glob('*.jpg'))
        errors=[]
        aligned=[]
        for file in files:
            uv,p=infer(model,cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),1))
            if p is None: continue
            y=gt[int(file.stem)]
            aligned.append(shape_error(p,y))
            errors.append(np.linalg.norm((p-p[0])-(y-y[0]),axis=1)*1000)
        out.update(images=len(files),detected=len(errors),wrist_relative_mpjpe_mm=float(np.mean(errors)) if errors else None,
                   diagnostic_pa_mpjpe_mm=float(np.mean(aligned)) if aligned else None)
    print(out)
    (ROOT/'metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    evaluate()

