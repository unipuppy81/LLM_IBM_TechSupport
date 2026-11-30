"""Local-only Windows deployment for the Stage 7 monitoring image."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PROJECT_NAME = 'docker'  # preserve the existing Compose project and log volume
CONTAINER = 'docker-agent-1'
IMAGE = 'ibm-techsupport-agent:stage7-monitoring'
VOLUME = 'docker_agent_logs'
LOG_PATH = '/var/log/ibm-agent/agent.jsonl'


class DeploymentError(RuntimeError):
    pass


def run(args, *, env=None, capture=False):
    result = subprocess.run([str(a) for a in args], cwd=HERE, env=env,
                            text=True, encoding='utf-8', errors='replace',
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    if result.returncode:
        detail = (result.stderr or result.stdout or '').strip() if capture else ''
        raise DeploymentError(f'{args[0]} command failed (exit {result.returncode}). {detail}')
    return result.stdout.strip() if capture else None


def docker(*args, capture=False):
    return run(['docker', *args], capture=capture)


def compose(*args, env, capture=False):
    return run(['docker', 'compose', '--project-name', PROJECT_NAME,
                '--env-file', '.env.build', '-f', 'compose.yaml',
                '-f', 'compose.local.yaml', *args], env=env, capture=capture)


def directory(value, key):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT / path
    path = path.resolve()
    if not path.is_dir():
        raise DeploymentError(f'{key}: directory does not exist: {path}')
    return str(path)


def local_environment(base=None):
    env = dict(os.environ if base is None else base)
    # Explicit overrides are supported; default paths are machine-local.
    cache = env.get('AGENT_HF_CACHE')
    if not cache:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache = HF_HUB_CACHE
    for key, default in [('AGENT_HF_CACHE', cache), ('AGENT_MODELS_DIR', PROJECT / 'models'),
                         ('AGENT_DATA_DIR', PROJECT / 'data')]:
        env[key] = directory(env.get(key) or default, key)
    raw_port = env.get('AGENT_HOST_PORT') or '8000'
    if not raw_port.isascii() or not raw_port.isdecimal() or not 1 <= int(raw_port) <= 65535:
        raise DeploymentError('AGENT_HOST_PORT must be an integer from 1 to 65535.')
    env['AGENT_HOST_PORT'] = str(int(raw_port))
    # Use the generated build settings, not stale overrides from another shell.
    for key in ('AGENT_TORCH_VERSION', 'AGENT_TORCH_INDEX'):
        env.pop(key, None)
    return env


def validate_config(config, env):
    services = config.get('services', {})
    if set(services) != {'agent'}:
        raise DeploymentError('Expected one agent service only.')
    agent = services['agent']
    if agent.get('image') != IMAGE or agent.get('network_mode') == 'host' or agent.get('privileged'):
        raise DeploymentError('Unexpected image or unsafe container configuration.')
    ports = agent.get('ports', [])
    if len(ports) != 1:
        raise DeploymentError('Expected exactly one localhost port.')
    port = ports[0]
    if (port.get('host_ip') != '127.0.0.1' or str(port.get('target')) != '8000'
            or str(port.get('published')) != env['AGENT_HOST_PORT']
            or port.get('protocol', 'tcp') != 'tcp'):
        raise DeploymentError('Refusing a non-localhost or unexpected port mapping.')
    settings = agent.get('environment', {})
    for key, value in [('AGENT_OPTIMIZE_READS', '0'), ('HF_HUB_OFFLINE', '1'),
                       ('TRANSFORMERS_OFFLINE', '1')]:
        if str(settings.get(key)) != value:
            raise DeploymentError(f'Unexpected runtime setting: {key}')
    mounts = {m.get('target'): m for m in agent.get('volumes', [])}
    for target in ('/app/IBMTechSupport/models', '/app/IBMTechSupport/data', '/assets/hf-hub'):
        mount = mounts.get(target, {})
        if mount.get('type') != 'bind' or not mount.get('read_only'):
            raise DeploymentError(f'Expected read-only bind mount: {target}')
    logs = mounts.get('/var/log/ibm-agent', {})
    if logs.get('type') != 'volume' or logs.get('source') != 'agent_logs' or logs.get('read_only'):
        raise DeploymentError('Expected writable agent_logs volume.')
    if config.get('volumes', {}).get('agent_logs', {}).get('name') != VOLUME:
        raise DeploymentError('Unexpected log volume name.')
    if agent.get('restart') != 'on-failure:3':
        raise DeploymentError('Unexpected restart policy.')


def inspect_container():
    names = docker('container', 'ls', '-a', '--filter', f'name=^/{CONTAINER}$',
                   '--format', '{{.Names}}', capture=True).splitlines()
    if CONTAINER not in names:
        return None
    item = json.loads(docker('container', 'inspect', CONTAINER, capture=True))[0]
    config = item.get('Config', {})
    labels = config.get('Labels') or {}
    if (labels.get('com.docker.compose.project') != PROJECT_NAME
            or labels.get('com.docker.compose.service') != 'agent'
            or config.get('Image') != IMAGE):
        raise DeploymentError(f'{CONTAINER} belongs to a different service/image; refusing to manage it.')
    workdir = labels.get('com.docker.compose.project.working_dir')
    if workdir and os.path.normcase(os.path.normpath(workdir)) != os.path.normcase(os.path.normpath(str(HERE))):
        raise DeploymentError('Container belongs to a different checkout; stop it from that checkout.')
    return item


def actual_port(item):
    ports = item.get('NetworkSettings', {}).get('Ports') or {}
    exposed = [(key, binding) for key, bindings in ports.items() for binding in (bindings or [])]
    if len(exposed) != 1 or exposed[0][0] != '8000/tcp' or exposed[0][1].get('HostIp') != '127.0.0.1':
        raise DeploymentError('Unexpected live container port binding.')
    return int(exposed[0][1]['HostPort'])


def api(port, endpoint):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}/{endpoint}', timeout=4) as response:
        return json.load(response)


def ready(health):
    return (health.get('status') == 'ready' and health.get('worker_alive') is True
            and health.get('optimize_reads') is False and not health.get('recovery_failed'))


def wait_ready(timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = inspect_container()
        if not item:
            raise DeploymentError('Container disappeared during startup.')
        state = item['State']
        if state.get('Status') in ('dead', 'exited', 'removing'):
            raise DeploymentError(f"Container stopped (exit {state.get('ExitCode')}). Run logs.ps1 or docker logs {CONTAINER}.")
        if state.get('Running') and not state.get('Restarting'):
            port = actual_port(item)
            try:
                health = api(port, 'health')
            except (OSError, ValueError):
                pass
            else:
                if ready(health) and state.get('Health', {}).get('Status') == 'healthy':
                    print(json.dumps(health, indent=2))
                    print(f'Chat: http://127.0.0.1:{port}/chat')
                    return
        time.sleep(2)
    raise DeploymentError('Startup readiness timed out; container left unchanged for diagnosis. Run status.ps1 and logs.ps1.')


def start(timeout):
    if docker('info', '--format', '{{.OSType}}', capture=True) != 'linux':
        raise DeploymentError('Start Docker Desktop with the Linux/WSL2 backend.')
    existing = inspect_container()
    if existing and (existing['State'].get('Running') or existing['State'].get('Restarting')):
        raise DeploymentError('Service is already running. Use status.ps1 or restart.ps1 to apply source changes.')
    env = local_environment()
    run([sys.executable, HERE / 'prepare_docker.py'], env=env)
    validate_config(json.loads(compose('config', '--format', 'json', env=env, capture=True)), env)
    compose('build', env=env)
    compose('run', '--rm', '--no-deps', 'agent', 'python', '/opt/deployment/preflight.py', env=env)
    compose('up', '-d', '--no-build', 'agent', env=env)
    wait_ready(timeout)


def stop():
    item = inspect_container()
    if not item or not (item['State'].get('Running') or item['State'].get('Restarting')):
        print('Service is not running.')
        return
    docker('stop', '--time', '30', CONTAINER)
    print('Stopped. Image, container and log volume retained.')


def status():
    item = inspect_container()
    if not item:
        print('Container does not exist. Run start.ps1.')
        return
    state = item['State']
    print(json.dumps({'container': CONTAINER, 'state': state.get('Status'),
                      'health': state.get('Health', {}).get('Status'),
                      'restart_count': item.get('RestartCount')}, indent=2))
    if state.get('Running') and not state.get('Restarting'):
        port = actual_port(item)
        for endpoint in ('health', 'metrics'):
            try:
                print(f'/{endpoint}:')
                print(json.dumps(api(port, endpoint), indent=2))
            except (OSError, ValueError) as exc:
                print(f'/{endpoint} unavailable: {exc}')


def logs(tail, console):
    item = inspect_container()
    if console:
        if not item:
            raise DeploymentError('No container exists for console logs.')
        docker('logs', '--tail', str(tail), CONTAINER)
        return
    if item and item['State'].get('Running') and not item['State'].get('Restarting'):
        docker('exec', CONTAINER, 'tail', '-n', str(tail), LOG_PATH)
        return
    # The existing volume is readable even when the service is stopped or removed.
    docker('volume', 'inspect', VOLUME, capture=True)
    docker('run', '--rm', '--pull', 'never', '--network', 'none', '--read-only',
           '--mount', f'type=volume,source={VOLUME},target=/var/log/ibm-agent,readonly',
           IMAGE, 'tail', '-n', str(tail), LOG_PATH)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('start', 'restart'):
        command = sub.add_parser(action)
        command.add_argument('--timeout', type=int, default=360)
    sub.add_parser('stop')
    sub.add_parser('status')
    command = sub.add_parser('logs')
    command.add_argument('--tail', type=int, default=20)
    command.add_argument('--console', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.action in ('start', 'restart'):
            if args.timeout <= 0:
                raise DeploymentError('Timeout must be positive.')
            if args.action == 'restart':
                stop()
            start(args.timeout)
        elif args.action == 'stop':
            stop()
        elif args.action == 'status':
            status()
        elif args.action == 'logs':
            if not 1 <= args.tail <= 10000:
                raise DeploymentError('Tail must be between 1 and 10000.')
            logs(args.tail, args.console)
    except (DeploymentError, OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        print(f'Local deployment failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
