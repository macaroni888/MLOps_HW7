from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Point:
    name: str
    prompt: str
    output_tokens: int
    concurrency: int


POINTS = (
    Point('baseline', 'short', 128, 1),
    Point('long_input', 'long', 128, 1),
    Point('long_output', 'short', 512, 1),
    Point('parallel_2', 'short', 128, 2),
    Point('parallel_3', 'short', 128, 3),
)


@dataclass(frozen=True)
class Stack:
    name: str
    model: Path
    quant: str
    gpu_layers: str


@dataclass(frozen=True)
class Settings:
    server: str
    model_name: str
    model_source: str
    stacks: tuple[Stack, ...]
    threads: int
    repeats: int
    port: int = 8089
    slots: int = 3
    context_per_slot: int = 4096
    short_tokens: int = 100
    long_tokens: int = 3072
    timeout_s: float = 1800
    startup_timeout_s: float = 300
    rss_interval_s: float = 0.02

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}'


def settings(repeats=None):
    required = ('MODEL_PATH', 'MODEL_NAME', 'MODEL_QUANT', 'MODEL_SOURCE')
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError('Не заданы: ' + ', '.join(missing))
    model = Path(os.environ['MODEL_PATH']).expanduser().resolve()
    quant = os.environ['MODEL_QUANT']
    stacks = [Stack('no_gpu_layers', model, quant, '0'),
              Stack('all_gpu_layers', model, quant, 'all')]
    cfg = Settings(os.environ.get('LLAMA_SERVER', 'llama-server'),
                   os.environ['MODEL_NAME'], os.environ['MODEL_SOURCE'], tuple(stacks),
                   int(os.environ.get('THREADS', '4')),
                   repeats if repeats is not None else 3,
                   port=int(os.environ.get('BENCH_PORT', '8089')))
    if cfg.repeats < 3 or cfg.threads < 1 or not 1024 <= cfg.port <= 65535:
        raise ValueError('Нужно: повторы ≥ 3, потоки ≥ 1, порт 1024–65535')
    for stack in stacks:
        if not stack.model.is_file() or stack.model.suffix.lower() != '.gguf':
            raise ValueError(f'GGUF не найден: {stack.model}')
    return cfg
