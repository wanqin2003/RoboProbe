"""CPU evidence I/O. Checkpoints are authoritative; journals are independent."""
from __future__ import annotations
import json,os,tempfile,hashlib
from dataclasses import is_dataclass,asdict
from pathlib import Path
import numpy as np

def numpy_safe(x):
    if isinstance(x,np.ndarray):return numpy_safe(x.tolist())
    if isinstance(x,np.generic):return numpy_safe(x.item())
    if isinstance(x,dict):return {str(k):numpy_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [numpy_safe(v) for v in x]
    if isinstance(x,(set,frozenset)):return [numpy_safe(v) for v in sorted(x,key=str)]
    if isinstance(x,Path):return str(x)
    if is_dataclass(x):return numpy_safe(asdict(x))
    if isinstance(x,float) and not np.isfinite(x):return None
    if x is None or isinstance(x,(str,int,float,bool)):return x
    raise TypeError('Unsupported evidence type: '+type(x).__name__)

def encode(x):return json.dumps(numpy_safe(x),ensure_ascii=False,allow_nan=False)

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=encode(value)+'\n';fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def atomic_checkpoint(path,arrays,metadata):
    """Single atomic NPZ includes metadata; no two-file consistency window."""
    path=Path(path).with_suffix('.npz');path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.stem+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,**arrays,__metadata__=np.asarray(encode(metadata)))
            f.flush();os.fsync(f.fileno())
        # Hash before replacing the authoritative file. A diagnostic read
        # error after commit must never be mistaken for a failed commit.
        with open(tmp,'rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return dict(path=str(path),sha256=digest)

def append_json(path,value):
    data=encode(value)+'\n';path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(data)
