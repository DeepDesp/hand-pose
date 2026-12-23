"""Fetch pinned upstream inference code and verify SHA256 of external weights."""
import hashlib
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent/'data/wilor'
REV='ebec42f94c389070cdd7dda6fd1bf0b4a659c960'
FILES={
    'wilor_final.ckpt':'3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2',
    'mano_mean_params.npz':'efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988'
}
def setup():
    ROOT.mkdir(exist_ok=True,parents=True)
    if not (ROOT/'src').exists():
        subprocess.run(['git','clone','https://github.com/warmshao/WiLoR-mini.git',str(ROOT/'src')],check=True)
        subprocess.run(['git','-C',str(ROOT/'src'),'checkout',REV],check=True)
    sha=subprocess.check_output(['git','-C',str(ROOT/'src'),'rev-parse','HEAD'],text=True).strip()
    if sha!=REV: raise ValueError('Unexpected WiLoR-mini revision')
    for name,digest in FILES.items():
        target=ROOT/name
        part=ROOT/(name+'.part')
        if not target.exists():
            subprocess.run(['curl','-fL','--retry','2','-o',str(part),
                'https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/'+name],check=True)
        file=target if target.exists() else part
        with file.open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=digest: raise ValueError(name)
        if file==part: part.rename(target)
        print('Verified',name)

if __name__=='__main__':
    setup()
