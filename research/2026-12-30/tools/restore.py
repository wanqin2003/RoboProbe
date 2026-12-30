"""Restore RP-CFS volumes with Python 3.9+, zstandard and age.
Always use a new destination. Do not run restored software as part of extraction.
"""
import argparse,hashlib,io,json,os,re,shutil,stat,subprocess,tarfile
from pathlib import Path, PurePosixPath
import zstandard
def require(condition,msg):
    if not condition:raise ValueError(msg)
def read_parts(q):
    paths=sorted(q.glob('RP-CFS-*.tar.zst.age'))
    require(len(paths)>0,'No RP-CFS archives')
    for seq,p in enumerate(paths,1):
        require(p.name==f'RP-CFS-{seq:04d}.tar.zst.age','Out of sequence '+p.name)
        yield p
def read_volumes(args,objects,index):
    archives=0
    with index.open('xb') as sink:
        for part in read_parts(args.source):
            archives+=1
            with subprocess.Popen([args.age,'-d','-i',str(args.identity),str(part)],stdout=subprocess.PIPE) as proc:
                found=False
                with zstandard.ZstdDecompressor().stream_reader(proc.stdout,closefd=False) as raw:
                    with tarfile.open(fileobj=raw,mode='r|',bufsize=262144) as tf:
                        for m in tf:
                            require(m.isfile() and not found,'Unexpected entry')
                            entry=tf.extractfile(m)
                            if m.name=='INDEX.jsonl':
                                shutil.copyfileobj(entry,sink)
                                found=True
                            else:
                                require(re.fullmatch(r'blocks/[a-f0-9]{64}',m.name) and m.size<=64*1024**2,'Unexpected block')
                                k=m.name.split('/')[-1]
                                base=objects/k[:2];base.mkdir(exist_ok=True)
                                h=hashlib.sha256()
                                with (base/k).open('xb') as blob:
                                    for buf in iter(lambda:entry.read(1024**2),b''):
                                        h.update(buf);blob.write(buf)
                                require(h.hexdigest()==k,'Block digest mismatch')
                    while raw.read(1048576):pass
                require(not proc.stdout.read(1) and proc.wait()==0 and found,'Missing index or authentication failure')
            print(part.name,'verified',flush=True)
    return archives
def safe(name):
    p=PurePosixPath(name)
    require(name and not p.is_absolute() and '..' not in p.parts and str(p)==name and '\\' not in name,'Unsafe path')
    return p
def restore(args):
    os.umask(0o077);base=args.dest; base.mkdir(mode=0o700)
    blocks=base/'verified_blocks';blocks.mkdir()
    index=base/'INDEX.jsonl';root=base/'files'
    volumes=read_volumes(args,blocks,index)
    root.mkdir()
    nfiles=0;nbytes=0;omitted=0;links=0;active=None
    with index.open() as rows,(base/'LINKS.jsonl').open('x') as syms,(base/'REVIEW.jsonl').open('x') as review:
        for raw in rows:
            name,size,mt,mode,start,length,kind,key=json.loads(raw)
            dest=root/safe(name)
            if kind=='link':
                syms.write(raw);links+=1;continue
            if kind!='data':
                review.write(raw);omitted+=1;continue
            require(re.fullmatch('[0-9a-f]{64}',key) and stat.S_ISREG(mode),'Invalid content descriptor')
            obj=blocks/key[:2]/key
            require(obj.stat().st_size==length and size>=start+length,'Wrong block length')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if start==0:
                require(active is None,'Earlier file was not completed')
                active=dest
            require(active==dest and (start==0 or dest.stat().st_size==start),'File offset mismatch')
            with obj.open('rb') as f,dest.open('xb' if start==0 else 'ab') as to:shutil.copyfileobj(f,to,1024**2)
            if start+length==size:
                require(dest.stat().st_size==size,'File size mismatch')
                dest.chmod(mode&0o777);os.utime(dest,ns=(mt,mt))
                active=None;nfiles+=1;nbytes+=size
    require(active is None,'Incomplete final file. Fetch the next volume.')
    result=dict(volumes=volumes,files=nfiles,bytes=nbytes,links_recorded=links,entries_for_review=omitted)
    if args.expected is not None:require(volumes==args.expected,'Incorrect number of volumes')
    (base/'RESTORED.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('-i','--identity',required=True,type=Path);p.add_argument('--age',default='age')
    p.add_argument('--expected',type=int,help='expected number of volumes in the chosen snapshot')
    restore(p.parse_args())

