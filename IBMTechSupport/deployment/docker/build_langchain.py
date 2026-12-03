"""Native Agent, Native RAG 및 Lang Agent/RAG 서비스를 Docker로 배포한다.

기존 Native 이미지 태그는 보존하고 v2-langchain 이미지를 갱신한다.
로컬의 검증된 LangChain 관련 패키지 버전을 고정하고 런타임 파일을
별도 빌드 디렉터리에 복사한다. 빌드 후 CUDA 및 두 파이프라인의
자체 테스트를 수행하며, 서비스는 start 명령에서만 실행한다.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import sys
import time

from build_multi_model import optional_image_id, require
from local_deploy import api, docker, local_environment, run
from prepare_docker import collect_versions, stage_sources, torch_settings


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STAGE = HERE / ".langchain-build"
PROJECT_NAME = "docker-v2-langchain"
IMAGE = "ibm-techsupport-agent:v2-langchain"
MODELS = {"v1", "v1-lang", "v2", "v2-lang"}
LANGCHAIN_REQUIRED = (
    "langchain", "langchain-core", "langgraph", "langgraph-checkpoint",
    "langgraph-prebuilt", "langgraph-sdk", "xxhash",
)
MODULES = (
    "__init__.py",
    "retriever.py",
    "context.py",
    "prompt.py",
    "model.py",
    "verifier.py",
    "pipeline.py",
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected source format: {old!r}")
    return text.replace(old, new, 1)


def write_text(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def prepare():
    require(sys.version_info[:2] == (3, 12), "Use the project Python 3.12 venv")
    import torch

    source = PROJECT / "integrations" / "langchain"
    for name in MODULES:
        require((source / name).is_file(), f"Missing LangChain module: {name}")
    versions = collect_versions()
    # Agent 실행에 필요한 직접 의존성은 누락 시 빌드를 중단한다.
    for name in LANGCHAIN_REQUIRED:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Missing LangChain runtime dependency: {name}") from exc
    for name in ("langsmith", "langchain-protocol", "jsonpatch", "jsonpointer", "tenacity", "uuid-utils",
                 "ormsgpack", "orjson", "requests-toolbelt", "zstandard"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    for name in ("bitsandbytes", "peft", "accelerate"):
        require(name in versions, f"Missing runtime dependency: {name}")
    public, index = torch_settings(torch.__version__, torch.version.cuda)

    require(not STAGE.is_symlink(), "Refusing symlinked build directory")
    STAGE.mkdir(exist_ok=True)
    write_text(STAGE / ".gitignore", "*\n")
    context = STAGE / "build_context"
    stage_sources(PROJECT, context)
    target = context / "integrations" / "langchain"
    target.mkdir(parents=True, exist_ok=True)
    for name in MODULES:
        shutil.copyfile(source / name, target / name)
    init = source.parent / "__init__.py"
    if init.is_file():
        shutil.copyfile(init, target.parent / init.name)

    # LangGraph의 운영 노드와 파이프라인을 동일 빌드 컨텍스트에 포함한다.
    graph_source = PROJECT / "integrations" / "langgraph"
    graph_target = context / "integrations" / "langgraph"
    graph_target.mkdir(parents=True, exist_ok=True)
    for name in ("graph_state.py", "graph_controller.py", "graph_search.py",
                 "graph_read.py", "graph_verifier.py", "graph_routing.py", "graph_pipeline.py"):
        require((graph_source / name).is_file(), f"Missing LangGraph module: {name}")
        shutil.copyfile(graph_source / name, graph_target / name)
    if (graph_source / "__init__.py").is_file():
        shutil.copyfile(graph_source / "__init__.py", graph_target / "__init__.py")

    dockerfile = (HERE / "Dockerfile.multi-model").read_text(encoding="utf-8")
    dockerfile = replace_once(
        dockerfile,
        "PYTHONPATH=/app/IBMTechSupport/scripts ",
        "PYTHONPATH=/app/IBMTechSupport/scripts:/app ",
    )
    dockerfile = replace_once(
        dockerfile,
        "COPY build_context/configs/ ./configs/",
        "COPY build_context/configs/ ./configs/\n"
        "COPY build_context/integrations/ ./integrations/",
    )
    write_text(STAGE / "Dockerfile.multi-model", dockerfile)
    shutil.copyfile(
        HERE / "Dockerfile.multi-model.dockerignore",
        STAGE / "Dockerfile.multi-model.dockerignore",
    )
    shutil.copyfile(HERE / "preflight.py", STAGE / "preflight.py")
    preflight = (HERE / "preflight_multi_model.py").read_text(encoding="utf-8")
    preflight = replace_once(
        preflight,
        "set(REGISTRY) != {'v1','v2'}",
        "set(REGISTRY) != {'v1','v1-lang','v2','v2-lang'}",
    )
    write_text(STAGE / "preflight_multi_model.py", preflight)

    lines = [f"torch=={public}"]
    lines.extend(f"{name}=={value}" for name, value in sorted(versions.items()))
    write_text(STAGE / "requirements.lock.txt", "\n".join(lines) + "\n")
    write_text(
        STAGE / ".env.build",
        f"AGENT_TORCH_VERSION={public}\nAGENT_TORCH_INDEX={index}\n",
    )
    write_text(
        STAGE / "compose.langchain.yaml",
        "services:\n"
        "  agent:\n"
        f"    image: {IMAGE}\n"
        "    build:\n"
        "      context: ./.langchain-build\n"
        "      dockerfile: Dockerfile.multi-model\n",
    )
    print(f"LangChain: {versions['langchain']}")
    print(f"LangChain Core: {versions['langchain-core']}")
    print(f"LangGraph: {versions['langgraph']}")
    print(f"Staged: {STAGE}")


def compose(*args, env, capture=False):
    require((STAGE / ".env.build").is_file(), "Run build first")
    return run([
        "docker", "compose", "--project-name", PROJECT_NAME,
        "--env-file", STAGE / ".env.build",
        "-f", "compose.yaml", "-f", "compose.multi-model.yaml",
        "-f", STAGE / "compose.langchain.yaml", *args,
    ], env=env, capture=capture)


def validate_config(env):
    config = json.loads(compose("config", "--format", "json", env=env, capture=True))
    require(config.get("name") == PROJECT_NAME, "Unexpected Compose project")
    services = config.get("services", {})
    require(set(services) == {"agent"}, "Expected only one agent service")
    agent = services["agent"]
    require(agent.get("image") == IMAGE, "Unexpected image tag")
    build = agent.get("build", {})
    require(Path(build["context"]).resolve() == STAGE.resolve(), "Unexpected build context")
    require(build.get("dockerfile") == "Dockerfile.multi-model", "Unexpected Dockerfile")
    require(not agent.get("privileged") and agent.get("network_mode") != "host", "Unsafe container settings")
    ports = agent.get("ports", [])
    require(len(ports) == 1 and ports[0].get("host_ip") == "127.0.0.1"
            and str(ports[0].get("target")) == "8000"
            and str(ports[0].get("published")) == env["AGENT_HOST_PORT"],
            "Unexpected port mapping")
    mounts = {item.get("target"): item for item in agent.get("volumes", [])}
    for path in ("/app/IBMTechSupport/models", "/app/IBMTechSupport/data", "/assets/hf-hub"):
        item = mounts.get(path, {})
        require(item.get("type") == "bind" and item.get("read_only") is True,
                f"Expected read-only bind: {path}")
    require(config.get("volumes", {}).get("agent_logs", {}).get("name")
            == f"{PROJECT_NAME}_agent_logs", "Unexpected log volume")
    settings = agent.get("environment", {})
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "AGENT_OPTIMIZE_READS": "0"}.items():
        require(str(settings.get(key)) == value, f"Unexpected setting: {key}")


def check_idle(include_current):
    projects = ["docker", "docker-v2"]
    if include_current:
        projects.append(PROJECT_NAME)
    for project in projects:
        running = docker("ps", "-q", "--filter", f"label=com.docker.compose.project={project}", capture=True)
        require(not running, f"Stop running Compose project first: {project}")


def build_image(env):
    check_idle(include_current=True)
    original_tags = (
        "ibm-techsupport-agent:v1",
        "ibm-techsupport-agent:v2",
        "ibm-techsupport-agent:stage7-monitoring",
    )
    before = {tag: optional_image_id(tag) for tag in original_tags}
    prepare()
    validate_config(env)
    compose("build", "agent", env=env)
    require(optional_image_id(IMAGE) is not None, "New image missing")
    for tag, old_id in before.items():
        require(optional_image_id(tag) == old_id, f"Existing image changed: {tag}")
    compose("run", "--rm", "--no-deps", "agent", "python",
            "/opt/deployment/preflight_multi_model.py", env=env)
    compose("run", "--rm", "--no-deps", "agent", "python", "-m",
            "IBMTechSupport.integrations.langchain.pipeline", "--self-test", env=env)
    # RAG 및 Agent 실행 경로를 각각 컨테이너 내부에서 검증한다.
    compose("run", "--rm", "--no-deps", "agent", "python", "-m",
            "IBMTechSupport.integrations.langgraph.graph_pipeline", "--self-test", env=env)
    print(f"Lang Docker Build / Preflight: OK ({IMAGE})")
    print("Native image tags preserved. LangChain image updated. No long-running service started.")


def start_service(env):
    check_idle(include_current=False)
    validate_config(env)
    require(optional_image_id(IMAGE) is not None, "Run build first")
    compose("up", "-d", "--no-build", "--pull", "never", "agent", env=env)
    deadline = time.monotonic() + 360
    port = int(env["AGENT_HOST_PORT"])
    while time.monotonic() < deadline:
        try:
            health = api(port, "health")
            models = api(port, "models")
        except (OSError, ValueError):
            time.sleep(2)
            continue
        if health.get("router_ready") is True and health.get("status") == "ready":
            require(models.get("default") == "v2" and set(models.get("models", {})) == MODELS,
                    "Unexpected service registry")
            print(f"Chat: http://127.0.0.1:{port}/chat")
            print("LangChain Docker Startup: OK")
            return
        time.sleep(2)
    raise RuntimeError("Startup readiness timed out; inspect status and logs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "start", "stop", "status", "logs"))
    args = parser.parse_args()
    try:
        require(docker("info", "--format", "{{.OSType}}", capture=True) == "linux",
                "Docker Desktop Linux engine required")
        env = local_environment()
        if args.action == "build":
            build_image(env)
        elif args.action == "start":
            start_service(env)
        elif args.action == "stop":
            compose("stop", "agent", env=env)
        elif args.action == "status":
            compose("ps", "-a", env=env)
        else:
            compose("logs", "--tail", "100", "agent", env=env)
    except Exception as exc:
        print(f"LangChain deployment failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
