"""Stream-scoped resident worker and cross-process Planner adapter leases."""
from __future__ import annotations
import contextlib,fcntl,hashlib,hmac,json,os,re,secrets,threading,time,urllib.request,urllib.error,uuid
from pathlib import Path

BASE='RLinf/Lento-1.0'
CONTROL_HEADER='X-TTT-V3-Control'
STREAM_HEADER='X-TTT-Stream-ID'
OWNER_HEADER='X-TTT-Stream-Token'

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');os.chmod(temporary,0o600);temporary.replace(path)
def inside(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root):raise PermissionError('Path crosses stream ownership boundary')
    return str(path)
def valid_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,90}',value):raise ValueError('Invalid stream_id')
    return value
def process_stamp(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except (FileNotFoundError,ProcessLookupError):return None
def http(port,path,data=None,headers=None,timeout=1200):
    request=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=None if data is None else json.dumps(data).encode(),
        headers={'Content-Type':'application/json',**(headers or {})})
    t=time.perf_counter()
    try:
        with urllib.request.urlopen(request,timeout=timeout) as response:status=response.status;raw=response.read().decode()
    except urllib.error.HTTPError as exc:status=exc.code;raw=exc.read().decode()
    try:body=json.loads(raw)
    except json.JSONDecodeError:body=raw
    return dict(status=status,body=body,elapsed_s=time.perf_counter()-t)

class NamespacedWorker:
    """One resident base, serialized device use, independent logical checkpoints."""
    def __init__(self,worker,root,control_key):
        self.worker=worker;self.root=Path(root);self.control_key=control_key
        self.states={};self.stream_locks={};self.state_lock=threading.RLock()
        self.worker.root=self.root/'worker';self.worker.root.mkdir(parents=True,exist_ok=True)
    def journal(self,event,**values):
        with self.state_lock:
            with (self.root/'control/worker_events.jsonl').open('a') as f:f.write(json.dumps(dict(wall=time.time(),event=event,**values))+'\n')
    def register(self,value):
        stream=valid_id(value['stream_id']);root=str(Path(value['root']).resolve());prefix=value['adapter_prefix'];token=value['stream_token']
        inside(root,self.root)
        if not prefix.startswith('v3-'+stream+'-'):raise PermissionError('Adapter prefix does not belong to stream')
        with self.state_lock:
            if any(s!=stream and (Path(root).is_relative_to(v['root']) or Path(v['root']).is_relative_to(root)) for s,v in self.states.items()):
                raise PermissionError('Stream filesystem roots must be disjoint')
            if stream in self.states:
                old=self.states[stream]
                if (old['root'],old['prefix'],old['token'])!=(root,prefix,token):raise PermissionError('A stream cannot be taken over')
            else:
                self.states[stream]=dict(root=root,prefix=prefix,token=token,selected=None,generation=0,jobs=0,group=value['group'])
                self.stream_locks[stream]=threading.RLock()
        self.journal('stream_registered',stream_id=stream,root=root,prefix=prefix,group=value['group'])
        return self.public(stream)
    def public(self,stream):
        with self.state_lock:return dict(stream_id=stream,**{k:v for k,v in self.states[stream].items() if k!='token'})
    def dispatch(self,path,value,headers):
        if not hmac.compare_digest(str(headers.get(CONTROL_HEADER,'')),self.control_key):raise PermissionError('Unscoped worker mutation denied')
        if path=='/v3/register':return self.register(value)
        stream=valid_id(headers.get(STREAM_HEADER,''))
        with self.state_lock:
            if stream not in self.states:raise PermissionError('Stream not registered')
            state=self.states[stream]
            if not hmac.compare_digest(str(headers.get(OWNER_HEADER,'')),state['token']):raise PermissionError('Stream token mismatch')
            lock=self.stream_locks[stream]
        started=time.perf_counter()
        with lock:
            if path=='/v3/state':return self.public(stream)
            expected=value.get('expected_generation',state['generation'])
            if expected!=state['generation']:raise RuntimeError('Stale stream generation; reset/select race rejected')
            if path in ('/reset','/v3/reset'):
                state['selected']=None;state['generation']+=1
                self.journal('stream_reset',stream_id=stream,generation=state['generation'])
                return self.public(stream)
            if path in ('/select','/v3/select'):
                if state['group']!='D-LoRA':raise PermissionError('This ablation may not select trained weights')
                adapter=value.get('adapter')
                if adapter is not None:inside(adapter,state['root'])
                state['selected']=adapter
                self.journal('stream_selected',stream_id=stream,generation=state['generation'],adapter=adapter)
                return self.public(stream)
            if path not in ('/train','/v3/train'):raise ValueError('Unsupported scoped worker route')
            if state['group']!='D-LoRA':raise PermissionError('Training is disabled in this ablation')
            frozen=dict(rank=8,alpha=16,steps=10,learning_rate=2e-4,unlikelihood_coefficient=.5,gradient_clip=1.)
            if value.get('gate',False) or any(value.get('config',{}).get(k)!=v for k,v in frozen.items()):
                raise PermissionError('The sealed v2 optimizer configuration is immutable')
            if value.get('previous_adapter')!=state['selected']:raise PermissionError('Training checkpoint differs from stream-selected checkpoint')
            inside(value['output'],state['root']);inside(value['sample'],state['root'])
            if state['selected'] is not None:inside(state['selected'],state['root'])
            state['jobs']+=1;generation=state['generation'];queued=time.perf_counter()
            with self.worker.lock:
                queue_s=time.perf_counter()-queued
                self.journal('train_started',stream_id=stream,generation=generation,queue_s=queue_s)
                try:result=self.worker.train(value)
                finally:
                    # The single PEFT tensor slot is never left as another
                    # stream's implicitly selected model between jobs.
                    self.worker.select(None)
                result=dict(result,stream_id=stream,stream_generation=generation,namespace_queue_s=queue_s,
                    namespace_elapsed_s=time.perf_counter()-started,physical_slot_restored_to_base=True)
            self.journal('train_finished',stream_id=stream,generation=generation,completed=result.get('completed'))
            return result

def install_worker_guard(worker,handler,root,control_key):
    if hasattr(worker,'_ttt_v3_namespaces'):raise RuntimeError('Worker namespace guard already installed')
    if worker.status!='idle' or worker.lock.locked():raise RuntimeError('Worker is busy; refusing hot mutation')
    before=id(worker.model);facade=NamespacedWorker(worker,root,control_key)
    original=handler.do_POST
    def do_post(self):
        try:
            data=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
            result=facade.dispatch(self.path,data,self.headers);self.send(200,result)
        except PermissionError as exc:self.send(403,dict(error=type(exc).__name__,message=str(exc)))
        except (RuntimeError,FileExistsError) as exc:self.send(409,dict(error=type(exc).__name__,message=str(exc)))
        except Exception as exc:self.send(500,dict(error=type(exc).__name__,message=str(exc)))
    handler._ttt_v3_original_do_POST=original;handler.do_POST=do_post;worker._ttt_v3_namespaces=facade
    assert id(worker.model)==before
    return dict(model_object_id=before,base_load_count=worker.health()['base_load_count'],worker_pid=os.getpid(),restarted=False)

class PlannerControlGuard:
    def __init__(self,app,control_key,root=None):self.app=app;self.control_key=control_key;self.root=Path(root) if root else None
    async def __call__(self,scope,receive,send):
        if scope['type']=='http' and scope.get('path') in ('/v1/load_lora_adapter','/v1/unload_lora_adapter'):
            headers={k.decode().lower():v.decode() for k,v in scope.get('headers',[])}
            key=headers.get(CONTROL_HEADER.lower(),'');stream=headers.get(STREAM_HEADER.lower(),'')
            permitted=hmac.compare_digest(key,self.control_key) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,90}',stream))
            buffered=[];raw=b''
            if permitted:
                try:
                    while True:
                        part=await receive();buffered.append(part);raw+=part.get('body',b'')
                        if len(raw)>1024*1024:raise ValueError('Control payload too large')
                        if not part.get('more_body',False):break
                    value=json.loads(raw);name=value['lora_name']
                    if not name.startswith('v3-'+stream+'-'):raise PermissionError('Cross-stream adapter name')
                    if self.root is not None:
                        state=json.loads((self.root/'control/streams.json').read_text())['streams'][stream]
                        if not hmac.compare_digest(headers.get(OWNER_HEADER.lower(),''),state['token']):raise PermissionError('Wrong stream token')
                        if scope['path']=='/v1/load_lora_adapter':inside(value['lora_path'],state['root'])
                except (ValueError,KeyError,PermissionError,FileNotFoundError):permitted=False
            if not permitted:
                body=b'{"error":"stream-scoped control authorization required"}'
                await send(dict(type='http.response.start',status=403,headers=[(b'content-type',b'application/json')]))
                await send(dict(type='http.response.body',body=body));return
            async def replay():return buffered.pop(0) if buffered else await receive()
            return await self.app(scope,replay,send)
        await self.app(scope,receive,send)

def install_planner_guard(app,control_key,root=None):
    if isinstance(app.middleware_stack,PlannerControlGuard):raise RuntimeError('Planner guard already installed')
    if app.middleware_stack is None:raise RuntimeError('Planner ASGI stack not started')
    app.middleware_stack=PlannerControlGuard(app.middleware_stack,control_key,root)
    return dict(pid=os.getpid(),restarted=False,inference_routes_unchanged=True)

@contextlib.contextmanager
def file_lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

class StreamControl:
    def __init__(self,root,stream_id,*,transport=None):
        self.root=Path(root);self.stream_id=valid_id(stream_id);self.transport=transport or http
        self.settings=json.loads((self.root/'control/settings.json').read_text())
        self.registry_path=self.root/'control/streams.json';self.lock_path=self.root/'control/registry.lock'
    def _registry(self):return json.loads(self.registry_path.read_text()) if self.registry_path.exists() else dict(streams={},slots={})
    def _save(self,registry):write(self.registry_path,registry)
    def _prune_dead_leases(self,registry):
        for state in registry['streams'].values():
            for key,lease in list(state.get('leases',{}).items()):
                if process_stamp(lease['pid'])!=lease.get('start_ticks'):state['leases'].pop(key)
        for name,slot in registry['slots'].items():
            for key,lease in list(slot['leases'].items()):
                if process_stamp(lease['pid'])!=lease.get('start_ticks'):
                    slot['leases'].pop(key);self._log('dead_controller_lease_released',model=name,owner_stream=slot['stream_id'],lease=key)
    def _headers(self,state,*,stream_id=None):
        stream=self.stream_id if stream_id is None else valid_id(stream_id)
        return {CONTROL_HEADER:self.settings['control_key'],STREAM_HEADER:stream,OWNER_HEADER:state['token']}
    def _log(self,event,**values):
        with (self.root/'control/client_events.jsonl').open('a') as f:f.write(json.dumps(dict(wall=time.time(),event=event,stream_id=self.stream_id,**values))+'\n')
    def register(self,stream_root,group):
        with file_lock(self.lock_path):
            registry=self._registry();state=registry['streams'].get(self.stream_id)
            if state is None:
                state=dict(root=str(Path(stream_root).resolve()),group=group,prefix='v3-'+self.stream_id+'-',token=secrets.token_hex(24),
                    checkpoint=None,model=BASE,version=0,generation=0,leases={})
                registry['streams'][self.stream_id]=state
            elif (state['root'],state['group'])!=(str(Path(stream_root).resolve()),group):raise PermissionError('Stream ownership cannot be reassigned')
            response=self.transport(self.settings['worker_port'],'/v3/register',dict(stream_id=self.stream_id,root=state['root'],group=group,
                adapter_prefix=state['prefix'],stream_token=state['token']),self._headers(state))
            if response['status']!=200:raise RuntimeError('Worker stream registration rejected: '+str(response))
            self._save(registry)
        return self.state()
    def state(self):
        with file_lock(self.lock_path):
            state=self._registry()['streams'][self.stream_id]
            return {k:v for k,v in state.items() if k!='token'}
    def worker(self,path,data):
        with file_lock(self.lock_path):state=dict(self._registry()['streams'][self.stream_id])
        data=dict(data,expected_generation=state['generation'])
        response=self.transport(self.settings['worker_port'],path,data,self._headers(state))
        if response['status']!=200:raise RuntimeError('Scoped worker request rejected: '+str(response))
        return response['body']
    def reset(self):
        with file_lock(self.root/'control'/('stream-'+self.stream_id+'.lock')):
            with file_lock(self.lock_path):
                registry=self._registry();state=registry['streams'][self.stream_id]
                self._prune_dead_leases(registry)
                if state.get('leases'):raise RuntimeError('Cannot reset a stream while a base or adapter episode is active')
                owned=[(name,slot) for name,slot in registry['slots'].items() if slot['stream_id']==self.stream_id]
                if any(slot['leases'] for _,slot in owned):raise RuntimeError('Cannot reset a stream with an active inference lease')
                for name,_ in owned:
                    response=self.transport(self.settings['planner_port'],'/v1/unload_lora_adapter',dict(lora_name=name),self._headers(state))
                    if response['status']!=200:raise RuntimeError('Owned adapter unload failed')
                    del registry['slots'][name]
                response=self.transport(self.settings['worker_port'],'/reset',dict(expected_generation=state['generation']),self._headers(state))
                if response['status']!=200:raise RuntimeError('Scoped reset failed')
                state.update(checkpoint=None,model=BASE,version=0,generation=response['body']['generation']);self._save(registry)
                self._log('cold_reset_owned_stream_only',unloaded=[name for name,_ in owned])
        return self.state()
    def _load_locked(self,registry,state,name,path):
        self._prune_dead_leases(registry)
        if not name.startswith(state['prefix']):raise PermissionError('Adapter name is not owned by this stream')
        resolved=inside(path,state['root'])
        if name in registry['slots']:
            slot=registry['slots'][name]
            if slot['stream_id']!=self.stream_id or inside(slot['path'],state['root'])!=resolved:
                raise PermissionError('Resident adapter owner or path mismatch')
            return
        maximum=int(self.settings.get('max_loras',2))
        if len(registry['slots'])>=maximum:
            candidates=[(name,s) for name,s in registry['slots'].items() if not s['leases']]
            if not candidates:raise BlockingIOError('All Planner adapter slots have active inference leases')
            old,slot=min(candidates,key=lambda p:(p[1]['stream_id']!=self.stream_id,p[1]['last_used']))
            owner=registry['streams'][slot['stream_id']]
            # The inactive slot belongs to the evicted stream. Its ID and token must travel together.
            if owner['prefix']!='v3-'+slot['stream_id']+'-' or not old.startswith(owner['prefix']):
                raise PermissionError('Inactive adapter owner mismatch')
            inside(slot['path'],owner['root'])
            response=self.transport(self.settings['planner_port'],'/v1/unload_lora_adapter',dict(lora_name=old),self._headers(owner,stream_id=slot['stream_id']))
            if response['status']!=200:raise RuntimeError('Inactive adapter cache eviction failed')
            del registry['slots'][old]
            self._save(registry)  # Persist the unload even if the next load fails.
            self._log('explicit_inactive_cache_eviction',evicted=old,owner_stream=slot['stream_id'],logical_checkpoint_unchanged=True)
        response=self.transport(self.settings['planner_port'],'/v1/load_lora_adapter',dict(lora_name=name,lora_path=str(path)),self._headers(state))
        if response['status']!=200:raise RuntimeError('Scoped adapter load failed: '+str(response))
        registry['slots'][name]=dict(stream_id=self.stream_id,path=str(path),leases={},last_used=time.time())
    @contextlib.contextmanager
    def inference(self,*,candidate=None,timeout_s=1200):
        began=time.perf_counter();lease=uuid.uuid4().hex
        while True:
            try:
                with file_lock(self.lock_path):
                    registry=self._registry();state=registry['streams'][self.stream_id]
                    name,path=(candidate if candidate is not None else (state['model'],state['checkpoint']))
                    if path is not None:
                        self._load_locked(registry,state,name,path)
                        registry['slots'][name]['leases'][lease]=dict(pid=os.getpid(),start_ticks=process_stamp(os.getpid()),wall=time.time())
                        registry['slots'][name]['last_used']=time.time()
                    state.setdefault('leases',{})[lease]=dict(pid=os.getpid(),start_ticks=process_stamp(os.getpid()),model=name,wall=time.time())
                    self._save(registry)
                    break
            except BlockingIOError:
                if time.perf_counter()-began>=timeout_s:raise TimeoutError('Planner adapter lease queue exceeded its declared bound')
                time.sleep(.02)
        try:yield dict(model=name,adapter_path=path,queue_s=time.perf_counter()-began,lease=lease,stream_id=self.stream_id)
        finally:
            with file_lock(self.lock_path):
                registry=self._registry();state=registry['streams'][self.stream_id]
                state.setdefault('leases',{}).pop(lease,None);slot=registry['slots'].get(name)
                if slot is not None:slot['leases'].pop(lease,None);slot['last_used']=time.time()
                self._save(registry)
    def commit(self,name,path,expected_generation):
        with file_lock(self.root/'control'/('stream-'+self.stream_id+'.lock')):
            with file_lock(self.lock_path):
                registry=self._registry();state=registry['streams'][self.stream_id]
                if state['generation']!=expected_generation:raise RuntimeError('Stale adapter cannot commit after this stream was reset')
                if not name.startswith(state['prefix']):raise PermissionError('Cross-stream commit denied')
                inside(path,state['root'])
                response=self.transport(self.settings['worker_port'],'/select',dict(adapter=str(path),expected_generation=expected_generation),self._headers(state))
                if response['status']!=200:raise RuntimeError('Worker refused scoped checkpoint commit')
                state.update(checkpoint=str(path),model=name,version=state['version']+1);self._save(registry)
        return self.state()
    def unload_candidate(self,name):
        with file_lock(self.lock_path):
            registry=self._registry();state=registry['streams'][self.stream_id]
            if not name.startswith(state['prefix']):raise PermissionError('Cross-stream unload denied')
            slot=registry['slots'].get(name)
            if slot is None:return
            if slot['leases']:raise RuntimeError('Cannot unload an adapter while inference is active')
            response=self.transport(self.settings['planner_port'],'/v1/unload_lora_adapter',dict(lora_name=name),self._headers(state))
            if response['status']!=200:raise RuntimeError('Candidate unload failed')
            del registry['slots'][name];self._save(registry)
