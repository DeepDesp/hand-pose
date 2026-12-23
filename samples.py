from pathlib import Path
import subprocess,zipfile,io,struct,zlib,concurrent.futures
def fetch(url,r):
    return subprocess.check_output(['curl.exe','--max-time','90','-fsSL','--retry','1','-r',r,'--max-filesize','30000000',url])

def collect(url,tail,groups):
    z=zipfile.ZipFile(io.BytesIO(tail))
    shift=zipfile._EndRecData(io.BytesIO(tail))[6]-z.start_dir
    def extract(spec):
        tag,match,n=spec
        items=[i for i in z.infolist() if match in i.filename and i.filename.endswith(('.jpg','.json'))][:n]
        print(tag,len(items),flush=True)
        start=items[0].header_offset
        last=items[-1]
        raw=fetch(url,f'{start+shift}-{last.header_offset+shift+last.compress_size+1024}')
        for item in items:
            off=item.header_offset-start
            a,b=struct.unpack_from('<HH',raw,off+26)
            pos=off+30+a+b
            data=raw[pos:pos+item.compress_size]
            if item.compress_type==8:data=zlib.decompress(data,-15)
            assert zlib.crc32(data)==item.CRC
            p=Path('data')/tag/Path(item.filename).name
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(data)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(extract,groups))

if __name__=='__main__':
    url='https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip'
    collect(url,Path('idx.zip').read_bytes() if Path('idx.zip').exists() else fetch(url,'-8500000'),
        [(t,'train_val_'+v+'/',25) for t,v in zip(['OK','Rock','Paper','Scissors'],['ok','fist','palm','peace'])])
    url='https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip'
    tail=fetch(url,'-3000000')
    print(zipfile.ZipFile(io.BytesIO(tail)).namelist()[:8])
    collect(url,tail,[('','evaluation_xyz.json',1),('','evaluation_scale.json',1)])
    def rgb(i):
        name=f'{i:08d}.jpg'
        p=Path('data/rgb' if i<40 else 'data/holdout')/name
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            data=fetch('https://huggingface.co/datasets/nalbikyungmoon/FreiHAND_pub_v2_evaluation/resolve/main/'+name,'0-')
            assert data.startswith(b'\xff\xd8')
            p.write_bytes(data)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(rgb,range(80)))

