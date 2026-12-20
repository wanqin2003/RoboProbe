"""Explicit deployment only. Importing this module does not open a port or load a model."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def serve(cfg):
    from XPolicyLab.policy.Libero_Agent_Lento.slow_lora_train_v2 import ResidentWorker
    from XPolicyLab.policy.Libero_Agent_Lento.control_plane_v3 import install_worker_guard,write
    root=cfg.root/'worker/resident'
    root.mkdir(parents=True,exist_ok=False)
    worker=ResidentWorker(root)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,value):
            raw=json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health':self.send(200,worker.health())
            else:self.send(404,{})
        def do_POST(self):self.send(403,{})
    guard=install_worker_guard(worker,Handler,cfg.root,json.loads((cfg.control/'settings.json').read_text())['control_key'])
    with ThreadingHTTPServer(('127.0.0.1',cfg.ports['worker']),Handler) as server:
        write(cfg.control/'worker.json',dict(**guard,namespace=str(cfg.root),gpu=cfg.gpus['worker']))
        server.serve_forever()
