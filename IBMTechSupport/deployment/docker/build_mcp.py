"""Deploy the five-service MCP-enabled image without changing existing image tags.
Save beside build_langchain.py in IBMTechSupport/deployment/docker.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import re
import shutil
import sys

import build_langchain as base
from build_multi_model import optional_image_id, require
from local_deploy import docker, local_environment

HERE = base.HERE
PROJECT = base.PROJECT
STAGE = HERE / '.mcp-build'
PROJECT_NAME = 'docker-v2-mcp'
IMAGE = 'ibm-techsupport-agent:v2-mcp'
MODELS = {'v1', 'v1-lang', 'v1-mcp', 'v2', 'v2-lang'}
PROTECTED_IMAGES = (
    'ibm-techsupport-agent:v1', 'ibm-techsupport-agent:v2',
    'ibm-techsupport-agent:stage7-monitoring', 'ibm-techsupport-agent:v2-langchain',
)
MCP_MODULES = (
    'mcp_server.py', 'mcp_client.py', 'mcp_search.py', 'mcp_read.py',
    'mcp_session.py', 'mcp_registry.py', 'mcp_controller.py',
    'mcp_dispatcher.py', 'mcp_harness.py', 'mcp_pipeline.py',
)
# Forward only runtime settings needed by the STDIO child, not all host secrets.
CHILD_ENV = (
    'HF_HOME', 'HF_HUB_CACHE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
    'TRANSFORMERS_CACHE', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES',
    'NVIDIA_DRIVER_CAPABILITIES', 'LD_LIBRARY_PATH', 'PYTHONPATH',
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TOKENIZERS_PARALLELISM',
    'PYTHONUNBUFFERED', 'PYTHONDONTWRITEBYTECODE',
)


def configure_base():
    """Reuse the existing deployment functions with an isolated project."""
    base.STAGE = STAGE
    base.PROJECT_NAME = PROJECT_NAME
    base.IMAGE = IMAGE
    base.MODELS = MODELS


def check_idle(include_current=True):
    projects = ['docker', 'docker-v2', 'docker-v2-langchain']
    if include_current:
        projects.append(PROJECT_NAME)
    for project in projects:
        running = docker('ps', '-q', '--filter',
                         f'label=com.docker.compose.project={project}', capture=True)
        require(not running, f'Stop running Compose project first: {project}')


def runtime_versions():
    versions = {name: metadata.version(name) for name in ('mcp', 'jsonschema')}
    require(versions['mcp'].split('.')[0] == '2', 'MCP SDK v2 required')
    for name, value in versions.items():
        require(re.fullmatch(r'[A-Za-z0-9.!+_-]+', value) is not None,
                f'Unexpected version for {name}: {value!r}')
    return versions


def stage_mcp(versions):
    """Modify generated build files only; leave the working source untouched."""
    context = STAGE / 'build_context'
    source = PROJECT / 'integrations' / 'mcp'
    target = context / 'integrations' / 'mcp'
    target.mkdir(parents=True, exist_ok=True)
    for name in MCP_MODULES:
        require((source / name).is_file() and not (source / name).is_symlink(),
                f'Missing/unsafe MCP module: {name}')
        shutil.copyfile(source / name, target / name)
    if (source / '__init__.py').is_file():
        shutil.copyfile(source / '__init__.py', target / '__init__.py')
    # The SDK may restrict inherited environment variables. Explicitly keep
    # read-only cache paths/offline flags and GPU visibility for the child.
    client = target / 'mcp_client.py'
    content = client.read_text(encoding='utf-8')
    if 'import os\n' not in content:
        content = base.replace_once(content, 'import sys\n', 'import sys\nimport os\n')
    anchor = '        args=[str(SERVER_PATH)],\n'
    env = ('        env={key: os.environ[key] for key in ' + repr(CHILD_ENV)
           + ' if key in os.environ},\n')
    content = base.replace_once(content, anchor, anchor + env)
    compile(content, str(client), 'exec')
    base.write_text(client, content)

    lock = STAGE / 'requirements.lock.txt'
    lines = lock.read_text(encoding='utf-8').splitlines()
    for name, value in versions.items():
        lines = [line for line in lines if not line.lower().startswith(name.lower() + '==')]
        lines.append(f'{name}=={value}')
    base.write_text(lock, '\n'.join(lines) + '\n')
    preflight = STAGE / 'preflight_multi_model.py'
    content = base.replace_once(preflight.read_text(encoding='utf-8'),
        "set(REGISTRY) != {'v1','v1-lang','v2','v2-lang'}",
        "set(REGISTRY) != {'v1','v1-lang','v1-mcp','v2','v2-lang'}")
    compile(content, str(preflight), 'exec')
    base.write_text(preflight, content)
    override = STAGE / 'compose.langchain.yaml'
    base.write_text(override, base.replace_once(override.read_text(encoding='utf-8'),
        'context: ./.langchain-build', 'context: ./.mcp-build'))
    for module in target.glob('*.py'):
        compile(module.read_text(encoding='utf-8-sig'), str(module), 'exec')
    print('MCP runtime pins:', ', '.join(f'{k}=={v}' for k, v in versions.items()))
    print('MCP source staging: OK')


def prepare():
    versions = runtime_versions()
    for name in MCP_MODULES:
        require((PROJECT / 'integrations' / 'mcp' / name).is_file(),
                f'Missing MCP module: {name}')
    configure_base()
    base.prepare()
    stage_mcp(versions)


def build_image(env):
    check_idle()
    before = {tag: optional_image_id(tag) for tag in PROTECTED_IMAGES}
    prepare()
    base.validate_config(env)
    base.compose('build', 'agent', env=env)
    require(optional_image_id(IMAGE) is not None, 'MCP image missing')
    for tag, old_id in before.items():
        require(optional_image_id(tag) == old_id, f'Existing image changed: {tag}')
    base.compose('run', '--rm', '--no-deps', 'agent', 'python',
                 '/opt/deployment/preflight_multi_model.py', env=env)
    tests = (
        ('IBMTechSupport.integrations.langchain.pipeline', '--self-test'),
        ('IBMTechSupport.integrations.langgraph.graph_pipeline', '--self-test'),
        ('IBMTechSupport.integrations.mcp.mcp_registry', '--self-test'),
        ('IBMTechSupport.integrations.mcp.mcp_pipeline', '--fixture-test'),
        ('IBMTechSupport.integrations.mcp.mcp_pipeline', '--read-test'),
    )
    for module, flag in tests:
        base.compose('run', '--rm', '--no-deps', 'agent', 'python', '-m',
                     module, flag, env=env)
    print(f'MCP Docker Build / Preflight: OK ({IMAGE})')
    print('Existing image tags preserved. No long-running service started.')


# Run the HTTP test inside the target container, not an unrelated host server.
HTTP_TEST = '''import json
import urllib.request

base = 'http://127.0.0.1:8000/'

def request(endpoint, body=None):
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = urllib.request.Request(base + endpoint, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=650) as response:
        return json.load(response)

models = request('models')
assert models['default'] == 'v2', models
assert set(models['models']) == {'v1', 'v1-lang', 'v1-mcp', 'v2', 'v2-lang'}, models
result = request('ask', {'version': 'v1-mcp', 'question': 'Does StoredIQ support TLS 1.2?'})
print(json.dumps(result, indent=2, ensure_ascii=False))
assert result['version'] == 'v1-mcp', result
assert result['route'] == 'ibm_support', result
assert result['normal_termination'] is True and result['reason'] == 'answered', result
assert result['sources'] and result['answer'], result
assert result['stats']['tool_executions'] >= 2, result
assert result['stats']['verification_calls'] >= 1, result
health = request('health')
assert health['active_version'] == 'v1-mcp' and health['worker_alive'] is True, health
print('MCP Docker API / GPU Integration: OK')
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'build', 'start', 'test', 'stop', 'status', 'logs'))
    args = parser.parse_args()
    configure_base()
    try:
        if args.action == 'prepare':
            prepare()
            return 0
        require(docker('info', '--format', '{{.OSType}}', capture=True) == 'linux',
                'Docker Desktop Linux engine required')
        env = local_environment()
        if args.action == 'build':
            build_image(env)
        elif args.action == 'start':
            check_idle(include_current=False)
            base.start_service(env)
        elif args.action == 'test':
            base.validate_config(env)
            base.compose('exec', '-T', 'agent', 'python', '-c', HTTP_TEST, env=env)
        elif args.action == 'stop':
            base.compose('stop', 'agent', env=env)
        elif args.action == 'status':
            base.compose('ps', '-a', env=env)
        else:
            base.compose('logs', '--tail', '100', 'agent', env=env)
    except Exception as exc:
        print(f'MCP deployment failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
