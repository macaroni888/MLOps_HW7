import argparse
import asyncio
from collections import defaultdict
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from statistics import mean, median
import uuid

import httpx

from bench import batch, prepare_prompts
from config import POINTS, ROOT, Point, settings
from preflight import collect
from servers import running_server


METRICS = ('ttft_s', 'tpot_s', 'latency_s', 'output_tps', 'rss_peak_mib')
CONDITIONS = ['stack', 'model', 'quant', 'model_file', 'model_sha256', 'engine_version',
              'hardware', 'launch_command']
SUMMARY_FIELDS = CONDITIONS + ['point', 'input_tokens', 'requested_output_tokens',
                               'concurrency', 'n_requests', 'n_batches'] + [
    f'{metric}_{stat}' for metric in METRICS for stat in ('mean', 'median')]
CONCURRENCY_FIELDS = CONDITIONS + ['point', 'concurrency', 'n_requests', 'n_batches',
                                  'ttft_s_p50', 'ttft_s_p95', 'latency_s_p50', 'latency_s_p95',
                                  'throughput_tps_mean', 'throughput_tps_median']
CACHE_FIELDS = CONDITIONS + ['cache_stage', 'n_requests', 'input_tokens',
                            'ttft_s_mean', 'ttft_s_median', 'latency_s_mean', 'latency_s_median',
                            'ttft_speedup_vs_first', 'prompt_eval_tokens_mean']


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_result_tables(directory):
    env = json.loads((directory / 'environment.json').read_text(encoding='utf-8'))
    if env['status'] not in ('measured', 'complete'):
        raise ValueError('Прогон не завершён')
    rows = [json.loads(line) for line in (directory / 'raw.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or any(row['status'] != 'ok' for row in rows):
        raise ValueError('Нет данных или есть ошибки запросов')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['stack'], row['phase'], row['point'], row.get('cache_stage', 0))].append(row)
    expected_keys = {(s['name'], 'main', p, 0) for s in env['settings']['stacks']
                     for p in ('baseline', 'long_input', 'long_output', 'parallel_2', 'parallel_3')}
    expected_keys |= {(s['name'], 'cache', 'prompt_cache', stage)
                      for s in env['settings']['stacks'] for stage in (1, 2, 3)}
    if set(groups) != expected_keys:
        raise ValueError('Неверный набор экспериментов')
    stacks = {s['name']: s for s in env['settings']['stacks']}
    launches = {s['stack']: s for s in env['launches']}

    def conditions(name):
        stack = stacks[name]
        return dict(stack=name, model=env['settings']['model_name'], quant=stack['quant'],
                    model_file=stack['model'], model_sha256=env['models'][stack['model']]['sha256'],
                    engine_version=env['engine_version'],
                    hardware=json.dumps({k: env[k] for k in ('os', 'machine', 'cpu', 'ram_bytes', 'hardware')}, ensure_ascii=False),
                    launch_command=json.dumps(launches[name]['command'], ensure_ascii=False))

    summary, concurrent, cached = [], [], []
    for (stack, phase, point, stage), items in sorted(groups.items()):
        batches = defaultdict(list)
        for item in items:
            batches[item['batch_id']].append(item)
        if len(batches) != env['settings']['repeats']:
            raise ValueError(f'Неверное число повторов: {stack}/{point}/{stage}')
        for members in batches.values():
            if len(members) != members[0]['concurrency'] or len({m['slot'] for m in members}) != len(members):
                raise ValueError('Неполная группа или дубли запросов')
        if phase == 'main':
            result = conditions(stack) | dict(point=point, input_tokens=items[0]['input_tokens'],
                requested_output_tokens=items[0]['requested_output_tokens'],
                concurrency=items[0]['concurrency'], n_requests=len(items), n_batches=len(batches))
            for metric in METRICS:
                source = [members[0] for members in batches.values()] if metric.startswith('rss_') else items
                values = [r[metric] for r in source if r.get(metric) is not None]
                result[metric + '_mean'] = mean(values) if values else None
                result[metric + '_median'] = median(values) if values else None
            summary.append(result)
            if items[0]['concurrency'] > 1:
                throughput = [members[0]['batch_throughput_tps'] for members in batches.values()]
                result = conditions(stack) | dict(point=point, concurrency=items[0]['concurrency'],
                    n_requests=len(items), n_batches=len(batches),
                    throughput_tps_mean=mean(throughput), throughput_tps_median=median(throughput))
                for metric in ('ttft_s', 'latency_s'):
                    for q in (50, 95):
                        result[f'{metric}_p{q}'] = percentile([r[metric] for r in items], q / 100)
                concurrent.append(result)
        else:
            first = groups[(stack, 'cache', 'prompt_cache', 1)]
            evaluations = [r['server_timings'].get('prompt_n') for r in items]
            result = conditions(stack) | dict(cache_stage=stage, n_requests=len(items),
                input_tokens=items[0]['input_tokens'],
                ttft_speedup_vs_first=median(r['ttft_s'] for r in first) / median(r['ttft_s'] for r in items),
                prompt_eval_tokens_mean=mean(evaluations) if all(v is not None for v in evaluations) else None)
            for metric in ('ttft_s', 'latency_s'):
                result[metric + '_mean'] = mean(r[metric] for r in items)
                result[metric + '_median'] = median(r[metric] for r in items)
            cached.append(result)
    write_csv(directory / 'summary.csv', summary, SUMMARY_FIELDS)
    write_csv(directory / 'concurrency.csv', concurrent, CONCURRENCY_FIELDS)
    write_csv(directory / 'prompt_cache.csv', cached, CACHE_FIELDS)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def append_rows(path, rows):
    with path.open('a', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()


async def warmup(client, cfg, pid, prompts):
    rows = await batch(client, cfg, pid, prompts['short']['tokens'],
                       Point('warmup', 'short', 16, cfg.slots))
    if any(r['status'] != 'ok' for r in rows):
        raise RuntimeError(f'Ошибка прогрева: {[r.get("error") for r in rows]}')


def resume_cpu(source, out, log_dir, env):
    previous = json.loads((source / 'environment.json').read_text(encoding='utf-8'))
    if previous.get('status') != 'failed':
        raise ValueError('Продолжение доступно только после сбоя')
    for key in ('settings', 'models', 'engine_version', 'os', 'machine', 'cpu', 'ram_bytes', 'python'):
        current = json.loads(json.dumps(env[key], default=str))
        if previous.get(key) != current:
            raise ValueError(f'Условия изменились: {key}')
    raw = (source / 'raw.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    expected = {
        ('main', point.name, repeat, slot, 0)
        for point in POINTS
        for repeat in range(1, env['settings']['repeats'] + 1)
        for slot in range(point.concurrency)
    }
    expected |= {
        ('cache', 'prompt_cache', repeat, 0, stage)
        for repeat in range(1, env['settings']['repeats'] + 1)
        for stage in (1, 2, 3)
    }
    actual = {(r['phase'], r['point'], r['repeat'], r['slot'], r.get('cache_stage', 0)) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError('Нужна полностью завершённая CPU-часть')
    points = {point.name: point for point in POINTS}
    for row in rows:
        if row['stack'] != 'no_gpu_layers' or row['status'] != 'ok':
            raise ValueError('Продолжение поддерживает только успешную CPU-часть')
        point = points[row['point']] if row['phase'] == 'main' else Point('prompt_cache', 'long', 128, 1)
        input_count = env['settings'][point.prompt + '_tokens']
        if (row['output_tokens'] != point.output_tokens or row['input_tokens'] != input_count
                or row['concurrency'] != point.concurrency):
            raise ValueError('Неверные параметры сохранённого запроса')
    launches = previous.get('launches', [])
    if len(launches) != 1 or launches[0]['stack'] != 'no_gpu_layers':
        raise ValueError('Metal-прогон уже начинался')
    prompt_path = source / 'prompts_no_gpu_layers.json'
    prompts = json.loads(prompt_path.read_text(encoding='utf-8'))
    for name in ('short', 'long'):
        tokens = prompts[name]['tokens']
        if len(tokens) != env['settings'][name + '_tokens']:
            raise ValueError('Неверная длина сохранённого входа')
        if hashlib.sha256(json.dumps(tokens).encode()).hexdigest() != prompts[name]['sha256']:
            raise ValueError('Повреждены сохранённые входы')
    old_log = Path(launches[0]['log'])
    if not old_log.is_file():
        raise FileNotFoundError('Не найден лог CPU-прогона')
    new_log = log_dir / 'no_gpu_layers.log'
    shutil.copyfile(old_log, new_log)
    shutil.copyfile(prompt_path, out / prompt_path.name)
    (out / 'raw.jsonl').write_bytes(raw)
    env['launches'] = [dict(launches[0], log=str(new_log))]
    env['resumed_from'] = {
        'directory': str(source), 'run_id': previous.get('run_id'),
        'created_utc': previous.get('created_utc'), 'finished_utc': previous.get('finished_utc'),
        'error': previous.get('error'), 'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'reused_stack': 'no_gpu_layers', 'reused_requests': len(rows),
    }
    return prompts


async def execute(cfg, out, log_dir, env, reference_prompts=None):
    for stack in cfg.stacks:
        if stack.name == 'no_gpu_layers' and env.get('resumed_from'):
            print('CPU: использованы сохранённые замеры', flush=True)
            continue
        log_path = log_dir / f'{stack.name}.log'
        with running_server(cfg, stack, log_path) as (process, command):
            async with httpx.AsyncClient(timeout=cfg.timeout_s, trust_env=False,
                                         limits=httpx.Limits(max_connections=cfg.slots + 2)) as client:
                launch = {'stack': stack.name, 'pid': process.pid, 'command': command,
                          'log': str(log_path)}
                env['launches'].append(launch)
                write_json(out / 'environment.json', env)
                response = await client.get(cfg.url + '/slots')
                response.raise_for_status()
                slots = response.json()
                launch['slots'] = slots
                if len(slots) != cfg.slots or any(s.get('n_ctx', 0) < cfg.context_per_slot for s in slots):
                    raise RuntimeError('Неверное число слотов или размер контекста')
                log_text = log_path.read_text(encoding='utf-8', errors='replace')
                offloads = re.findall(r'offloaded (\d+)/(\d+) layers to GPU', log_text)
                launch['offload_log_matches'] = offloads
                if stack.gpu_layers == 'all':
                    if not offloads:
                        raise RuntimeError(f'Нет данных об офлоаде. Лог: {log_path}')
                    loaded, total = map(int, offloads[-1])
                    if loaded != total or loaded == 0:
                        raise RuntimeError(f'GPU: {loaded}/{total} слоёв. Лог: {log_path}')
                    print(f'GPU: {loaded}/{total} слоёв — подтверждено', flush=True)
                prompts = await prepare_prompts(client, cfg)
                if reference_prompts is None:
                    reference_prompts = prompts
                elif any(prompts[k]['tokens'] != reference_prompts[k]['tokens'] for k in prompts):
                    raise RuntimeError('Входные токены конфигураций не совпадают')
                write_json(out / f'prompts_{stack.name}.json', prompts)
                write_json(out / 'environment.json', env)
                await warmup(client, cfg, process.pid, prompts)
                for point in POINTS:
                    for repeat in range(1, cfg.repeats + 1):
                        print(f'{stack.name}: {point.name} {repeat}/{cfg.repeats} — запуск', flush=True)
                        rows = await batch(client, cfg, process.pid, prompts[point.prompt]['tokens'], point)
                        for row in rows:
                            row.update(stack=stack.name, phase='main', point=point.name,
                                       prompt=point.prompt, concurrency=point.concurrency,
                                       repeat=repeat, batch_id=f'{stack.name}:{point.name}:{repeat}')
                        append_rows(out / 'raw.jsonl', rows)
                        print(f'{stack.name}: {point.name} {repeat}/{cfg.repeats}', flush=True)
                        if any(r['status'] != 'ok' for r in rows):
                            raise RuntimeError('Ошибка запроса. См. raw.jsonl')
                point = Point('prompt_cache', 'long', 128, 1)
                for repeat in range(1, cfg.repeats + 1):
                    for stage in range(1, 4):
                        print(f'{stack.name}: кеш {repeat}/{cfg.repeats}, стадия {stage}/3 — запуск', flush=True)
                        rows = await batch(client, cfg, process.pid, prompts['long']['tokens'],
                                           point, cache=stage > 1)
                        for row in rows:
                            row.update(stack=stack.name, phase='cache', point=point.name,
                                       prompt='long', concurrency=1, repeat=repeat, cache_stage=stage,
                                       batch_id=f'{stack.name}:cache:{repeat}:{stage}')
                        append_rows(out / 'raw.jsonl', rows)
                        if any(r['status'] != 'ok' for r in rows):
                            raise RuntimeError('Ошибка кеш-серии. См. raw.jsonl')
                    print(f'{stack.name}: cache sequence {repeat}/{cfg.repeats}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, help='Новый каталог результатов')
    parser.add_argument('--resume', type=Path, help='Каталог с завершённой CPU-частью')
    args = parser.parse_args()
    cfg = settings(args.repeats)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    out = args.output.resolve() if args.output else ROOT / 'results' / run_id
    out.mkdir(parents=True, exist_ok=False)
    log_dir = ROOT / 'logs' / run_id
    log_dir.mkdir(parents=True, exist_ok=False)
    env = {'status': 'preflight'}
    try:
        env = collect(cfg)
        env.update(run_id=run_id, status='running',
                   created_utc=datetime.now(timezone.utc).isoformat())
        reference_prompts = resume_cpu(args.resume.resolve(), out, log_dir, env) if args.resume else None
        write_json(out / 'environment.json', env)
        asyncio.run(execute(cfg, out, log_dir, env, reference_prompts))
        env['status'] = 'measured'
        write_json(out / 'environment.json', env)
        write_result_tables(out)
        env['status'] = 'complete'
    except BaseException as exc:
        env.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        env['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'environment.json', env)
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
