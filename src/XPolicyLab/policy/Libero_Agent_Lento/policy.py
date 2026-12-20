"""The pinned official stateless code loop and five LIBERO Lento primitives."""
from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import time

from components.models.fast_perception.client import FastPerceptionClient
from components.models.molmo.client import MolmoClient
from robots.libero.lento.prompts import stateless_code_prompt
from robots.libero.lento.surface import LentoLiberoToolkit
from rpent.cli.policy import planner_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.inference import InferenceConfig, RoleEndpointConfig, build_inference_context
from rpent.planner.capabilities import ModelRequestOverrides
from rpent.prompt.stateless_code import FULL_FEEDBACK_LAYOUT, render_stateless_code_prompt
from rpent.session.planner_capture import start_planner_task, end_planner_task
from rpent.stateless.backends import ApiStatelessBackend
from rpent.stateless.loop import StatelessCodeLoop

MODEL_ID = 'RLinf/Lento-1.0'
MAX_CELLS = 120
MAX_INPUT_TOKENS = 300000


class Meter:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []

    def call(self, role, method, function, *args, **kwargs):
        row = {'role': role, 'method': method, 'index': len(self.rows)+1}
        started = time.perf_counter()
        try:
            result = function(*args, **kwargs)
            row['ok'] = True
            if role == 'planner':
                row['http_requests'] = int(result.requests)
            return result
        except BaseException as exc:
            row.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            row['elapsed_s'] = time.perf_counter()-started
            self.rows.append(row)
            with self.path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')


class MeasuredMolmo:
    def __init__(self, client, meter):
        self.client, self.meter = client, meter

    def ground(self, *args, **kwargs):
        return self.meter.call('grounder','ground',self.client.ground,*args,**kwargs)

    def ground_surface(self, *args, **kwargs):
        return self.meter.call('grounder','ground_surface',self.client.ground_surface,*args,**kwargs)

    def verify(self, *args, **kwargs):
        return self.meter.call('grounder','verify',self.client.verify,*args,**kwargs)

    def __getattr__(self,name):
        return getattr(self.client,name)


class MeasuredPerception:
    def __init__(self, client, meter):
        self.client, self.meter = client, meter

    def perceive(self, *args, **kwargs):
        return self.meter.call('segmenter','perceive',self.client.perceive,*args,**kwargs)


class MeasuredBackend(ApiStatelessBackend):
    def __init__(self, meter, **kwargs):
        super().__init__(**kwargs)
        self.meter = meter

    def submit_turn(self, **kwargs):
        return self.meter.call('planner','submit_turn',super().submit_turn,**kwargs)


class LentoPolicy:
    """No learned controller, task recipe, Observer, or Force Layer here."""

    def __init__(self, env_client, output: Path, *, gateway,
                 semantic_map=True, pixel_preflight=False, max_turns=MAX_CELLS):
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError('max_turns must be a positive integer')
        self.max_turns = max_turns
        self.output = Path(output)
        from rpent.utils.logging import init_output_dir
        init_output_dir(self.output)
        self.env_client = env_client
        self.result = None
        self.exception = None
        self.meter = Meter(self.output/'model_calls.jsonl')
        self.context = None
        kwargs = {'env': env_client}
        if not pixel_preflight:
            self.context = build_inference_context(InferenceConfig(ruainfer_url=gateway,
                planner=RoleEndpointConfig(role='planner',model_id=MODEL_ID,api_key='none',timeout_s=600)))
            if self.context.grounder is None or (semantic_map and self.context.segmenter is None):
                raise ValueError('The gateway must supply the official perception roles')
            kwargs['molmo_client'] = MeasuredMolmo(MolmoClient(self.context.grounder,point_mode='surface'),self.meter)
            if semantic_map:
                kwargs['semantic_map_frontend'] = MeasuredPerception(FastPerceptionClient(self.context.segmenter),self.meter)
        self.toolkit = LentoLiberoToolkit(runtime_kwargs=kwargs,
            dashboard_events=NullDashboardEventSink(),pointing_mode='pixel' if pixel_preflight else 'molmo',
            image_size=512,state_output_dir=self.output)
        self.instruction = env_client.get_task_language()
        self.prompt_vars = {'code_api':'lento','pointing_mode':'pixel' if pixel_preflight else 'molmo',
            'semantic_map_enabled':semantic_map and not pixel_preflight,
            'task_language':self.instruction,'code_explanation':False,'policy_mode':'code','planner':'stateless'}
        start_planner_task(self.toolkit.state,instruction=self.instruction,
            config={'model':None if pixel_preflight else MODEL_ID,'cpu_preflight':pixel_preflight,
                    'prompt_source':'robots.libero.lento.prompts.stateless_code_prompt',
                    'full_feedback_layout':FULL_FEEDBACK_LAYOUT,'enable_thinking':False,
                    'observer':False,'force_layer':False,'memory':False,
                    'max_cells':self.max_turns,'max_input_tokens':MAX_INPUT_TOKENS,
                    'code_timeout_s':600,'code_max_calls':32,'prompt_vars':self.prompt_vars})

    def code_policy(self):
        args = Namespace(policy_mode='code',planner='stateless',code_timeout_s=600,
                         code_max_calls=32,no_images=False,max_cells=self.max_turns)
        return planner_policy(self.toolkit,args,self.output,self.prompt_vars)

    def solve(self):
        if self.context is None:
            raise RuntimeError('Pixel preflight is not a model-driven episode')
        if self.toolkit._map_error:
            raise RuntimeError(f'Initial perception failed: {self.toolkit._map_error}')
        with self.code_policy() as (code, variables):
            prompt = stateless_code_prompt(variables)
            if prompt.full_feedback_layout != 'full_feedback.history_first.v1':
                raise ValueError('Wrong official full-feedback format')
            system = render_stateless_code_prompt(prompt,variables=variables)
            (self.output/'system_prompt.txt').write_text(system,encoding='utf-8')
            backend = MeasuredBackend(self.meter,inference_context=self.context,
                planner_endpoint=self.context.planner,max_tokens=8192,reasoning_effort='none',
                tool_choice='auto',timeout_s=600,output_dir=self.output,
                max_input_tokens=MAX_INPUT_TOKENS,
                model_overrides=ModelRequestOverrides(temperature=0,seed=0,omit_reasoning_effort=True,
                    extra_body={'chat_template_kwargs':{'enable_thinking':False}}))
            loop = StatelessCodeLoop(backend=backend,output_dir=self.output,
                max_cells=self.max_turns,max_input_tokens=MAX_INPUT_TOKENS,
                full_feedback_layout=FULL_FEEDBACK_LAYOUT,inference_context=self.context,
                auto_bind_observer=False,async_observer=None)
            result = loop.solve(system_prompt=system,user_message=self.instruction,
                                toolkit=code,max_turns=self.max_turns)
            self.result = result
            return result

    def close(self):
        self.toolkit.close()
        if self.toolkit.state.get_task() is not None and self.toolkit.state.get_task().status == 'running':
            end_planner_task(self.toolkit.state,self.result,
                finish_result=self.result.finish_result if self.result else None,
                environment_success=self.env_client.check_success(),exception=self.exception)
        if self.context is not None:
            self.context.close()
