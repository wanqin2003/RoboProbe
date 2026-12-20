"""Owned-adapter HTTP hot-load and Min ARI syntax probe; no environment actions."""
from __future__ import annotations
import argparse
import ast
import base64
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def syntax(result):
    if result['status']!=200:raise RuntimeError(f"Generation failed: {result['status']}")
    message=result['body']['choices'][0]['message'];tools=message.get('tool_calls',[])
    if len(tools)!=1 or tools[0]['function']['name']!='python':raise ValueError('Expected one Min ARI Python tool call')
    arguments=json.loads(tools[0]['function']['arguments']);code=arguments['code'];tree=ast.parse(code)
    calls=[]
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):raise ValueError('Unexpected import in syntax probe')
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
            if isinstance(node.func.value,ast.Name) and node.func.value.id=='robo':
                if node.func.attr not in ('ground','move_pose','move_delta','set_gripper','finish'):
                    raise ValueError('Unsupported primitive in syntax probe')
                calls.append(node.func.attr)
    if not calls:raise ValueError('No valid Min ARI primitive generated')
    if any(s in code for s in ('gt_plate','gt_body','gt_gripper','mujoco')):raise ValueError('Forbidden truth access')
    return dict(valid=True,code=code,primitive_calls=calls,reasoning_content=message.get('reasoning_content'),
        finish_reason=result['body']['choices'][0]['finish_reason'],usage=result['body'].get('usage'))


def payload(sample,model):
    data=json.loads(sample.read_text());messages=data['messages']
    for m in messages:
        if not isinstance(m['content'],list):continue
        for item in m['content']:
            if item['type']=='image':
                raw=Path(item.pop('image_path')).read_bytes();item.clear()
                item.update(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode()))
    return dict(model=model,messages=messages,tools=data['tools'],tool_choice='auto',
        temperature=0.,seed=0,max_tokens=512,chat_template_kwargs={'enable_thinking':False})


