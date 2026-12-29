"""Deploy one Modal Server per entry of [tool.pixeltable.udf] to your Modal workspace.

Writes .modal_env.sh, which exports the servers' URLs and credentials for pixeltable.
"""

import json
import os
import secrets
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.service.udf_servers import HEADERS_VAR, SERVERS_VAR, UDF_SECRET_HEADER_NAME
from pixeltable.serving.modal_server import PORT, UDF_PATH_VAR, UDF_SECRET_VAR

APP_NAME = 'pxt-udf-modal-poc'
PROJECT_ROOT = Path(__file__).resolve().parent


class PxtUdfServer:
    """pixeltable's ModalServer, without its download of the project from Pixeltable Cloud."""

    server: Any

    @modal.enter()
    def enter(self) -> None:
        from pixeltable.serving.udf_server import UdfServer

        self.server = UdfServer(os.environ[UDF_PATH_VAR], os.environ.get('MODAL_TASK_ID'), os.environ[UDF_SECRET_VAR])
        self.server.start(PORT)


def run(*args: str) -> str:
    return subprocess.run(args, cwd=PROJECT_ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout


def write_private(path: Path, text: str) -> None:
    path.touch(mode=0o600)
    path.write_text(text, encoding='utf-8')


def main() -> None:
    Config.init(reinit=True, project_root=PROJECT_ROOT)
    udf_secret = secrets.token_urlsafe(32)

    # Modal's proxy admits only requests with this token; Modal shows its secret once, so keep it for the next deploy
    token_file = PROJECT_ROOT / '.modal_proxy_token.json'
    if not token_file.is_file():
        write_private(token_file, run('modal', 'workspace', 'proxy-tokens', 'create', '--name', APP_NAME, '--json'))
    token = json.loads(token_file.read_text(encoding='utf-8'))

    # the packages of uv.lock, without modal, which Modal adds to the image
    export_args = ('--frozen', '--no-hashes', '--no-header', '--no-annotate', '--no-emit-project')
    requirements = run('uv', 'export', *export_args, '--no-emit-package', 'modal').splitlines()
    # modal 1.7 refuses the 2024.10 image builder that older workspaces still default to
    modal.config.config.override_locally('image_builder_version', '2025.06')
    image = (
        modal.Image.debian_slim(python_version=f'{sys.version_info.major}.{sys.version_info.minor}')
        .apt_install('ffmpeg')
        .uv_pip_install(*requirements, extra_options='--no-deps')
        # platformdirs, which pixeltable imports, refuses a runtime directory under /tmp
        .env({'HF_HOME': '/cache/hf', 'XDG_RUNTIME_DIR': '/root'})
    )
    hf_cache = modal.Volume.from_name('pxt-hf-cache', create_if_missing=True)

    app = modal.App(APP_NAME)
    servers: dict[str, modal.Server] = {}
    for cfg in Env.get().udf_configs().values():
        r = cfg.resources
        servers[cfg.setting_path] = app.server(
            name=cfg.setting_path.removeprefix('pixeltable.functions.').replace('.', '-'),
            image=image,
            serialized=True,
            volumes={'/cache': hf_cache},
            env={UDF_PATH_VAR: cfg.setting_path, UDF_SECRET_VAR: udf_secret},
            port=PORT,
            h2_enabled=True,
            # Modal counts physical cores, each 2 vCPUs
            cpu=None if r.cpu is None else r.cpu / 2,
            memory=r.memory_mb,
            gpu=r.gpu,
            target_concurrency=1,
            max_containers=r.max_containers,
            scaledown_window=60,
            exit_grace_period=r.timeout_seconds,
            startup_timeout=60,
        )(PxtUdfServer)
    with modal.enable_output():
        app.deploy(strategy='recreate')

    urls = {path: server.get_url() for path, server in servers.items()}
    headers = {
        'Modal-Key': token['Modal-Key'],
        'Modal-Secret': token['Modal-Secret'],
        UDF_SECRET_HEADER_NAME: udf_secret,
    }
    write_private(
        PROJECT_ROOT / '.modal_env.sh',
        f'export {SERVERS_VAR}={shlex.quote(json.dumps(urls))}\n'
        f'export {HEADERS_VAR}={shlex.quote(json.dumps(headers))}\n',
    )
    print('Next: source .modal_env.sh')


if __name__ == '__main__':
    main()
