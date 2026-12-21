"""Offline one-slot LoRA switching. Real registration, guard, leases and registry.

Only the downstream Planner's physical slot is simulated. No GPU or HTTP server.
Run with python -B tests/test_switch.py from the release directory.
"""
import asyncio
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from XPolicyLab.policy.Libero_Agent_Lento import control_plane_v3 as pc


LOAD = '/v1/load_lora_adapter'
UNLOAD = '/v1/unload_lora_adapter'


class LegacyHeaders(pc.StreamControl):
    """Reproduce the v4.3.3 header implementation, including its eviction bug."""
    def _headers(self, state, **_):
        return {pc.CONTROL_HEADER: self.settings['control_key'],
                pc.STREAM_HEADER: self.stream_id, pc.OWNER_HEADER: state['token']}


class SwitchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        key = secrets.token_hex(32)
        pc.write(self.root / 'control/settings.json',
                 dict(control_key=key, worker_port=1, planner_port=2, max_loras=1))
        self.worker = pc.NamespacedWorker(SimpleNamespace(), self.root, key)
        if (SRC / 'guard432.py').is_file():
            from guard432 import Guard
            with patch.dict(os.environ, V432_CONTROL=str(self.root / 'control')):
                self.guard = Guard(self.planner)
        else:
            self.guard = pc.PlannerControlGuard(self.planner, key, self.root)
        self.requests = []
        self.resident = {}
        self.reject = None
        self.a, self.b = [pc.StreamControl(self.root, sid, transport=self.transport)
                          for sid in ('test-a', 'test-b')]
        for ctl in (self.a, self.b):
            ctl.register(self.root / 'streams' / ctl.stream_id, 'D-LoRA')
            ctl.reset()
        self.ca, self.cb = self.candidate(self.a), self.candidate(self.b)

    def candidate(self, ctl, ep=1):
        state = ctl.state()
        path = Path(state['root']) / f'ep{ep}' / 'adapter'
        path.mkdir(parents=True)
        return state['prefix'] + f"ep{ep}-g{state['generation']}", str(path)

    async def planner(self, scope, receive, send):
        data = json.loads((await receive())['body'])
        name = data['lora_name']
        if self.reject == scope['path']:
            status = 500
        elif scope['path'] == LOAD:
            self.assertFalse(self.resident)
            self.resident[name] = data['lora_path']
            status = 200
        else:
            self.assertEqual(scope['path'], UNLOAD)
            self.resident.pop(name)
            status = 200
        await send(dict(type='http.response.start', status=status))
        await send(dict(type='http.response.body', body=b'{}'))

    def transport(self, port, path, data, headers):
        if port == 1:
            return dict(status=200, body=self.worker.dispatch(path, data, headers))
        self.assertEqual(port, 2)
        scope = dict(type='http', method='POST', path=path,
                     headers=[(k.lower().encode(), v.encode()) for k, v in headers.items()])
        responses = []

        async def receive():
            return dict(type='http.request', body=json.dumps(data).encode(), more_body=False)

        async def send(event):
            responses.append(event)

        asyncio.run(self.guard(scope, receive, send))
        status = responses[0]['status']
        self.requests.append((path, headers[pc.STREAM_HEADER], data['lora_name'], status))
        return dict(status=status)

    def select(self, ctl, candidate):
        with ctl.inference(candidate=candidate, timeout_s=0) as lease:
            self.assertEqual(lease['model'], candidate[0])
            self.assertEqual(self.resident, dict([candidate]))
        ctl.commit(*candidate, expected_generation=ctl.state()['generation'])

    def test_433_header_reproduces_403(self):
        self.select(self.a, self.ca)
        old = LegacyHeaders(self.root, self.b.stream_id, transport=self.transport)
        with self.assertRaisesRegex(RuntimeError, 'cache eviction failed'):
            self.select(old, self.cb)
        self.assertEqual(self.requests[-1], (UNLOAD, self.b.stream_id, self.ca[0], 403))
        self.assertEqual(set(old._registry()['slots']), {self.ca[0]})
        self.assertEqual(self.resident, dict([self.ca]))

    def test_switch_back_to_committed_stream(self):
        self.select(self.a, self.ca)
        self.select(self.b, self.cb)
        with self.a.inference(timeout_s=0) as lease:
            self.assertEqual((lease['model'], lease['adapter_path']), self.ca)
            self.assertEqual(self.resident, dict([self.ca]))
        self.assertEqual(self.requests, [
            (LOAD, self.a.stream_id, self.ca[0], 200),
            (UNLOAD, self.a.stream_id, self.ca[0], 200),
            (LOAD, self.b.stream_id, self.cb[0], 200),
            (UNLOAD, self.b.stream_id, self.cb[0], 200),
            (LOAD, self.a.stream_id, self.ca[0], 200)])
        for ctl, candidate in [(self.a, self.ca), (self.b, self.cb)]:
            self.assertEqual(ctl.state()['model'], candidate[0])
            self.assertEqual(ctl.worker('/v3/state', {})['selected'], candidate[1])

    def test_active_lease_prevents_eviction(self):
        self.select(self.a, self.ca)
        with self.a.inference(timeout_s=0):
            with self.assertRaises(TimeoutError):
                self.select(self.b, self.cb)
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(self.resident, dict([self.ca]))
        self.select(self.b, self.cb)

    def test_failed_load_no_phantom_slot(self):
        self.select(self.a, self.ca)
        self.reject = LOAD
        with self.assertRaisesRegex(RuntimeError, 'adapter load failed'):
            self.select(self.b, self.cb)
        self.assertEqual(self.a._registry()['slots'], {})
        self.assertEqual(self.resident, {})
        self.assertEqual(self.b.state()['model'], pc.BASE)
        self.reject = None
        with self.a.inference(timeout_s=0):
            self.assertEqual(self.resident, dict([self.ca]))

    def test_same_stream_and_cache_hit(self):
        self.select(self.a, self.ca)
        with self.a.inference(timeout_s=0):
            self.assertEqual(len(self.requests), 1)
        self.select(self.a, self.candidate(self.a, ep=2))
        self.assertEqual([row[0] for row in self.requests], [LOAD, UNLOAD, LOAD])
        self.assertEqual(self.a.state()['version'], 2)

    def test_wrong_token_and_foreign_path_denied(self):
        self.select(self.a, self.ca)
        streams = self.a._registry()['streams']
        wrong = self.a._headers(streams[self.b.stream_id])
        res = self.transport(2, UNLOAD, dict(lora_name=self.ca[0]), wrong)
        self.assertEqual(res['status'], 403)
        own = self.a._headers(streams[self.a.stream_id])
        res = self.transport(2, LOAD, dict(lora_name=self.ca[0], lora_path=self.cb[1]), own)
        self.assertEqual(res['status'], 403)
        self.assertEqual(self.resident, dict([self.ca]))

    def test_resident_name_cannot_substitute_other_path(self):
        self.select(self.a, self.ca)
        other_path = self.candidate(self.a, ep=2)[1]
        with self.assertRaises(PermissionError):
            self.select(self.a, (self.ca[0], other_path))
        self.assertEqual(len(self.requests), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
