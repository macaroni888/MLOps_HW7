from dataclasses import asdict
import hashlib
import json
import platform
import shutil
import subprocess

import psutil

from config import settings


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def command_output(command):
    result = subprocess.run(command, capture_output=True, text=True,
                            check=True, timeout=30)
    return '\n'.join(part.strip() for part in (result.stdout, result.stderr)
                     if part.strip())


def collect(cfg):
    server = shutil.which(cfg.server)
    if server is None:
        raise FileNotFoundError(f'llama-server не найден: {cfg.server}')

    cpu = platform.processor()
    if platform.system() == 'Darwin':
        cpu = command_output(['sysctl', '-n', 'machdep.cpu.brand_string'])

    model = cfg.stacks[0].model
    return {
        'status': 'prepared',
        'python': platform.python_version(),
        'os': platform.platform(),
        'machine': platform.machine(),
        'cpu': cpu,
        'ram_bytes': psutil.virtual_memory().total,
        'hardware': {
            'cpu_cores': psutil.cpu_count(logical=False),
            'devices': command_output([server, '--list-devices']),
        },
        'engine_version': command_output([server, '--version']),
        'settings': asdict(cfg),
        'models': {
            str(model): {'bytes': model.stat().st_size, 'sha256': sha256(model)},
        },
        'launches': [],
    }


if __name__ == '__main__':
    print(json.dumps(collect(settings()), ensure_ascii=False, indent=2, default=str))
