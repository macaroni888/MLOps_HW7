from contextlib import contextmanager
import socket
import subprocess
import time

import httpx


def launch_command(cfg, stack):
    return [cfg.server, '-m', str(stack.model), '--host', '127.0.0.1',
            '--port', str(cfg.port), '-ngl', stack.gpu_layers,
            '-np', str(cfg.slots), '-c', str(cfg.slots * cfg.context_per_slot),
            '-t', str(cfg.threads), '-tb', str(cfg.threads),
            '-b', '512', '-ub', '128', '-ctk', 'f16', '-ctv', 'f16',
            '-fa', 'off', '--no-kv-offload', '--no-op-offload', '--slots', '--perf',
            '-lv', '4']


@contextmanager
def running_server(cfg, stack, log_path):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', cfg.port))
            sock.listen(1)
        except OSError as exc:
            raise OSError(f'Порт {cfg.port} недоступен: {exc.errno}') from exc
    command = launch_command(cfg, stack)
    with open(log_path, 'x', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + cfg.startup_timeout_s
            with httpx.Client(timeout=2, trust_env=False) as client:
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'Сервер завершился. Лог: {log_path}')
                    try:
                        if client.get(cfg.url + '/health').status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'Сервер не запустился вовремя. Лог: {log_path}')
                    time.sleep(0.25)
            yield process, command
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
