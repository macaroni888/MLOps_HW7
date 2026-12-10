import asyncio
import hashlib
import json
import threading
import time

import psutil

from config import ROOT


async def prepare_prompts(client, cfg):
    prepared = {}
    for name, target in [('short', cfg.short_tokens), ('long', cfg.long_tokens)]:
        text = (ROOT / 'prompts' / f'{name}.txt').read_text(encoding='utf-8').strip()
        response = await client.post(cfg.url + '/tokenize',
                                     json={'content': text, 'add_special': True})
        response.raise_for_status()
        tokens = response.json()['tokens']
        if len(tokens) < target:
            raise ValueError(
                f'Вход {name}: {len(tokens)} токенов, нужно ≥ {target}'
            )
        tokens = tokens[:target]
        response = await client.post(cfg.url + '/detokenize', json={'tokens': tokens})
        response.raise_for_status()
        prepared[name] = {'tokens': tokens, 'text': response.json()['content'],
                          'token_count': len(tokens),
                          'sha256': hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
    if prepared['short']['tokens'] != prepared['long']['tokens'][:cfg.short_tokens]:
        raise ValueError('Короткий вход не совпадает с началом длинного')
    return prepared


class RSSSampler:
    def __init__(self, pid, interval):
        self.process = psutil.Process(pid)
        self.interval = interval
        self.stop = threading.Event()
        self.samples = []
        self.error = None

    def sample(self):
        try:
            self.samples.append(self.process.memory_info().rss / (1024 ** 2))
        except psutil.Error as exc:
            self.error = str(exc)

    def loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()


async def request(client, cfg, tokens, output_tokens, slot, cache, gate):
    await gate.wait()
    start = time.perf_counter()
    first = last = None
    final = None
    events = []
    payload = {'prompt': tokens, 'n_predict': output_tokens, 'temperature': 0,
               'seed': 42, 'stream': True, 'ignore_eos': True, 'stop': [],
               'cache_prompt': cache, 'id_slot': slot, 'return_tokens': True}
    row = {'slot': slot, 'input_tokens': len(tokens), 'requested_output_tokens': output_tokens,
           'cache_prompt': cache, 'status': 'error', 'start_clock': start}
    try:
        async with client.stream('POST', cfg.url + '/completion', json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                event = json.loads(data)
                if 'error' in event:
                    raise RuntimeError(f"Ошибка сервера: {event['error']}")
                now = time.perf_counter()
                if event.get('tokens') or event.get('content'):
                    first = now if first is None else first
                    last = now
                    events.append({'elapsed_s': now - start, 'tokens': event.get('tokens', []),
                                   'content': event.get('content', '')})
                if event.get('stop') is True:
                    final = event
        end = time.perf_counter()
        if final is None or first is None:
            raise RuntimeError('Неполный ответ сервера')
        count = final.get('tokens_predicted', final.get('timings', {}).get('predicted_n'))
        if not isinstance(count, int) or count != output_tokens:
            raise RuntimeError(f'Токенов: {count}, ожидалось: {output_tokens}')
        if final.get('truncated'):
            raise RuntimeError('Вход обрезан сервером')
        row.update(status='ok', output_tokens=count, ttft_s=first - start,
                   tpot_s=(last - first) / (count - 1) if count > 1 else None,
                   latency_s=end - start, output_tps=count / (end - start),
                   server_timings=final.get('timings', {}), server_final=final)
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    row.update(end_clock=time.perf_counter(), stream_events=events)
    return row


async def batch(client, cfg, pid, tokens, point, cache=False):
    gate = asyncio.Event()
    with RSSSampler(pid, cfg.rss_interval_s) as rss:
        tasks = [asyncio.create_task(request(client, cfg, tokens, point.output_tokens,
                                             slot, cache, gate))
                 for slot in range(point.concurrency)]
        gate.set()
        rows = await asyncio.gather(*tasks)
    elapsed = max(r['end_clock'] for r in rows) - min(r['start_clock'] for r in rows)
    valid = all(r['status'] == 'ok' for r in rows)
    throughput = sum(r['output_tokens'] for r in rows) / elapsed if valid else None
    for row in rows:
        row.update(batch_wall_s=elapsed, batch_throughput_tps=throughput,
                   rss_before_mib=rss.samples[0] if rss.samples else None,
                   rss_peak_mib=max(rss.samples) if rss.samples else None,
                   rss_after_mib=rss.samples[-1] if rss.samples else None,
                   rss_samples=len(rss.samples), rss_error=rss.error)
    return rows
