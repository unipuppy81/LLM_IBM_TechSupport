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
REQUIRED = ('scripts/agent/c1_qlora_runtime.py','scripts/agent/model_router.py',
            'scripts/agent/serve_agent_versions.py','scripts/agent/serve_chat_versions.py',
            'scripts/agent/chat_ui/versions.html','scripts/agent/chat_ui/versions.css',
            'scripts/agent/chat_ui/versions.js')


def require(ok, msg):
    if not ok:
        raise DeploymentError(msg)


def compose(*args, env, capture=False):
    return run(['docker','compose','--project-name',PROJECT_NAME,'--env-file','.env.build',
                '-f','compose.yaml','-f','compose.versions.yaml',*args],env=env,capture=capture)


def validate_config(config, env):
    require(config.get('name') == PROJECT_NAME, 'Unexpected Compose project name')
    services = config.get('services',{})
    require(set(services)=={'agent'}, 'Expected only one agent service')
    agent = services['agent']
    require(agent.get('image')==V2_IMAGE and agent.get('build',{}).get('dockerfile')=='Dockerfile.versions', 'Wrong V2 image/build')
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


def main():
    require(docker('info','--format','{{.OSType}}',capture=True)=='linux','Docker Desktop Linux engine required')
    old_id=image_id(V1_IMAGE)
    require(old_id.startswith('sha256:'),'Preserved V1 image missing')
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
    require(image_id(V1_IMAGE)==old_id,'V1 image changed unexpectedly')
    new_id=image_id(V2_IMAGE)
    require(new_id.startswith('sha256:') and new_id!=old_id,'V2 image not distinct from V1')
    compose('run','--rm','--no-deps','agent','python','/opt/deployment/preflight_versions.py',env=env)
    require(image_id(V1_IMAGE)==old_id,'V1 image changed unexpectedly')
    print('V1 preserved:',old_id)
    print('V2 built:',new_id)
    print('Step 9-7: V2 build and container preflight PASS')
    print('No long-running V2 container started; proceed to deployment verification.')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'Build/preflight failed: {exc}',file=sys.stderr)
        raise SystemExit(1)
