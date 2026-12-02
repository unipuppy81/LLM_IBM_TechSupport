"""Step 9-7: build V2 separately, then run the container GPU/asset preflight.
Does not start the long-running service or modify V1 images/containers.
Run with the original project's Windows CUDA Python 3.12 venv.
"""
from __future__ import annotations
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

from local_deploy import local_environment, run, docker, DeploymentError

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PROJECT_NAME = 'docker-v2'
V1_IMAGE = 'ibm-techsupport-agent:v1'
V2_IMAGE = 'ibm-techsupport-agent:v2'
REQUIRED = ('scripts/agent/qlora_rag_runtime.py','scripts/agent/model_router.py',
            'scripts/agent/multi_model_api.py','scripts/agent/multi_model_chat.py',
            'scripts/agent/chat_ui/chat_workspace.html','scripts/agent/chat_ui/chat_workspace.css',
            'scripts/agent/chat_ui/chat_workspace.js')


def require(ok, msg):
    if not ok:
        raise DeploymentError(msg)


def compose(*args, env, capture=False):
    return run(['docker','compose','--project-name',PROJECT_NAME,'--env-file','.env.build',
                '-f','compose.yaml','-f','compose.multi-model.yaml',*args],env=env,capture=capture)


def validate_config(config, env):
    require(config.get('name') == PROJECT_NAME, 'Unexpected Compose project name')
    services = config.get('services',{})
    require(set(services)=={'agent'}, 'Expected only one agent service')
    agent = services['agent']
    require(agent.get('image')==V2_IMAGE and agent.get('build',{}).get('dockerfile')=='Dockerfile.multi-model', 'Wrong V2 image/build')
    require(not agent.get('privileged') and agent.get('network_mode')!='host', 'Unsafe container configuration')
    ports=agent.get('ports',[])
    require(len(ports)==1 and ports[0].get('host_ip')=='127.0.0.1'
            and str(ports[0].get('target'))=='8000' and str(ports[0].get('published'))==env['AGENT_HOST_PORT']
            and ports[0].get('protocol')=='tcp','Expected localhost-only port')
    settings=agent.get('environment',{})
    for key,value in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','AGENT_OPTIMIZE_READS':'0',
                      'AGENT_CALL_TIMEOUT':'90','AGENT_QUESTION_TIMEOUT':'300','AGENT_STARTUP_TIMEOUT':'300'}.items():
        require(str(settings.get(key))==value,f'Unsupported runtime setting: {key}')
    mounts={m.get('target'):m for m in agent.get('volumes',[])}
    for target in ('/app/IBMTechSupport/models','/app/IBMTechSupport/data','/assets/hf-hub'):
        m=mounts.get(target,{})
        require(m.get('type')=='bind' and m.get('read_only') is True,f'Expected read-only bind: {target}')
    log=mounts.get('/var/log/ibm-agent',{})
    require(log.get('type')=='volume' and log.get('source')=='agent_logs' and not log.get('read_only'),'Expected writable logs')
    require(config.get('volumes',{}).get('agent_logs',{}).get('name')=='docker-v2_agent_logs','V2 must have separate logs')
    require('router_ready' in ' '.join(agent.get('healthcheck',{}).get('test',[])), 'Incorrect lazy-router healthcheck')
    require(agent.get('restart')=='on-failure:3','Unexpected restart policy')


def image_id(name):
    return docker('image','inspect',name,'--format','{{.Id}}',capture=True)


def optional_image_id(name):
    # A missing tag is allowed. Docker command failures are not suppressed.
    output = docker('image', 'ls', '--no-trunc', '--filter',
                    f'reference={name}', '--format', '{{.Repository}}:{{.Tag}} {{.ID}}',
                    capture=True)
    ids = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == name:
            ids.add(parts[1])
    if not ids:
        return None
    require(len(ids) == 1, f'Ambiguous image tag: {name}')
    return image_id(name)


def main():
    require(docker('info','--format','{{.OSType}}',capture=True)=='linux','Docker Desktop Linux engine required')
    old_id=optional_image_id(V1_IMAGE)
    if old_id is not None:
        require(old_id.startswith('sha256:'),'Invalid existing V1 image ID')
    else:
        print('Existing V1 image absent: fresh-machine build allowed')
    # Do not run a preflight alongside any existing GPU service from either project.
    for project in ('docker','docker-v2'):
        running=docker('ps','-q','--filter',f'label=com.docker.compose.project={project}',capture=True)
        require(not running,f'Stop the running {project} service before building/preflight')
    env=local_environment()
    missing=[name for name in REQUIRED if not (PROJECT/name).is_file()]
    require(not missing,'Missing versioned runtime files: '+', '.join(missing))
    for package in ('bitsandbytes','peft','accelerate'):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError as exc:
            raise DeploymentError(f'Missing {package} in the active venv') from exc
    run([sys.executable,HERE/'prepare_docker.py'],env=env)
    require(all((HERE/'build_context'/name).is_file() for name in REQUIRED),'Versioned source staging incomplete')
    validate_config(json.loads(compose('config','--format','json',env=env,capture=True)),env)
    compose('build','agent',env=env)
    if old_id is not None:
        require(image_id(V1_IMAGE)==old_id,'V1 image changed unexpectedly')
    new_id=image_id(V2_IMAGE)
    require(new_id.startswith('sha256:'),'Invalid built V2 image ID')
    if old_id is not None:
        require(new_id!=old_id,'V2 image not distinct from V1')
    compose('run','--rm','--no-deps','agent','python','/opt/deployment/preflight_multi_model.py',env=env)
    if old_id is not None:
        require(image_id(V1_IMAGE)==old_id,'V1 image changed unexpectedly')
    if old_id is not None:
        print('V1 preserved:',old_id)
    else:
        print('V1 preservation check: not applicable (image absent before build)')
    print('V2 built:',new_id)
    print('Step 9-7: V2 build and container preflight PASS')
    print('No long-running V2 container started; proceed to deployment verification.')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'Build/preflight failed: {exc}',file=sys.stderr)
        raise SystemExit(1)
