#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B-Uncensored 聊天 worker（Kaggle 2×T4）。

和出片 worker（main.py）是两个文件、两种模式：站点推哪个文件就决定这个会话干什么。
两个模式共用同一个 kernel（推的是不同版本），所以**绝不能改 kernel 标题** ——
Kaggle 的 slug 跟着标题走，改标题等于换 slug，配置里的旧 slug 立刻 404。

硬件账（2×T4 = 32GB，SM75：无 BF16 / FP8）：
  BF16 原版 113.6GB —— 装不下，必须量化。
  IQ4_XS 35.4GB / Q4_K_M 38.6GB / Q5_K_M 43.7GB —— 都装不下。
  只有 2~3 bit 档能用：IQ2_XXS 23.1GB、IQ2_XS 24.2GB、IQ3_S 31.1GB（十进制 GB）。
  KV cache 不是瓶颈：40 层里 3:1 是 Gated DeltaNet 线性注意力，状态恒定不随上下文涨，
  真正随上下文增长的只有约 10 层稀疏注意力（~40KB/token）→ 128K 也就 5GB。

分层：llama.cpp 的 --split-mode layer + --tensor-split 1,1 把 40 层按显存均摊到两张卡。
为什么不用 tensor parallel：TP 要每层都跨卡通信，T4 之间没有 NVLink（走 PCIe），
MoE 的 256 个专家每层都要 all-reduce，通信开销会吃掉大半收益。layer split 只在层边界
传一次激活，PCIe 也能接受。

显存不够时自动降档：先砍 ctx，再换更小的量化档位。llama-server 日志里出现
"unknown architecture" 这类硬错就直接收工，不在降档链上白耗时间。

站点看不到 Kaggle 的日志（私有 kernel 的 output 接口 404），所以每一步都主动
POST /agent/chat/progress 报回去：下载进度、加载结果、失败原因 + 日志尾巴。
"""

import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

T0 = time.time()


def mark(msg):
    print('[%7.1fs] %s' % (time.time() - T0, msg), flush=True)


# ---------------------------------------------------------------- 凭据

_BOOT = {}


def _bootstrap():
    """一次性引导：站点推代码时在文件头塞了 IB_BOOTSTRAP_URL / IB_BOOTSTRAP_TOKEN。

    站点可能正在重启 / 冷却（免费档会睡），所以这里最多重试 20 分钟；
    被 401/403 明确拒绝就不再试（令牌只有一次机会，猜也没用）。
    """
    if _BOOT:
        return _BOOT
    url = (os.environ.get('IB_BOOTSTRAP_URL') or '').strip()
    tok = (os.environ.get('IB_BOOTSTRAP_TOKEN') or '').strip()
    if not url or not tok:
        return _BOOT
    last = ''
    for i in range(40):
        try:
            req = urllib.request.Request(
                url, data=b'{}', method='POST',
                headers={'Content-Type': 'application/json',
                         'x-bootstrap-token': tok,
                         'User-Agent': 'instabox-chat-worker/1.0'})
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.loads(r.read().decode('utf-8'))
            if isinstance(j, dict):
                for k in ('IB_BASE', 'PC_TOKEN', 'UI_KEY', 'QF_API_KEY'):
                    v = j.get(k)
                    if v:
                        _BOOT[k] = str(v).strip()
            if _BOOT.get('IB_BASE') and _BOOT.get('PC_TOKEN'):
                mark('引导成功（第 %d 次），拿到：%s' % (i + 1, ','.join(sorted(_BOOT))))
                return _BOOT
            last = '响应里没有 IB_BASE/PC_TOKEN'
        except urllib.error.HTTPError as e:
            last = 'HTTP %s' % e.code
            if e.code in (401, 403):
                mark('引导被拒（%s），不再重试' % e.code)
                break
        except Exception as e:
            last = str(e)
        if i == 0 or i % 4 == 0:
            mark('引导失败（第 %d 次）：%s；30 秒后重试' % (i + 1, last))
        time.sleep(30)
    mark('引导最终失败：%s' % last)
    return _BOOT


def secret(name):
    v = (os.environ.get(name) or '').strip()
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient
        v = (UserSecretsClient().get_secret(name) or '').strip()
    except Exception:
        pass
    if v:
        return v
    cands = []
    try:
        cands.append(Path(__file__).with_name('bridge.json'))
    except NameError:
        pass
    cands += [Path(p) for p in glob.glob('/kaggle/input/**/bridge.json', recursive=True)]
    for p in cands:
        try:
            v = (json.loads(p.read_text(encoding='utf-8')) or {}).get(name)
            if v:
                return str(v).strip()
        except Exception:
            pass
    return _bootstrap().get(name, '')


IB_BASE = secret('IB_BASE').rstrip('/')
PC_TOKEN = secret('PC_TOKEN')
if not IB_BASE or not PC_TOKEN:
    mark('!! 缺 IB_BASE / PC_TOKEN，无法继续')
    sys.exit(1)

HDR = {'Content-Type': 'application/json',
       'Authorization': 'Bearer ' + PC_TOKEN,   # 站点 pcAuthed() 认的是这个头，不是 x-pc-token
       'User-Agent': 'instabox-chat-worker/1.0'}


def ib(method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = urllib.request.Request(IB_BASE + path, data=data, method=method, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        if r.status == 204 or not raw:
            return None
        return json.loads(raw.decode('utf-8'))


def report(stage, detail='', pct=None, log=None, error=None):
    """把进度报给站点（失败不影响主流程）。"""
    body = {'stage': stage, 'detail': str(detail)[:400]}
    if pct is not None:
        body['pct'] = max(0, min(100, float(pct)))
    if log:
        body['log'] = str(log)[-2000:]
    if error:
        body['error'] = str(error)[:400]
    try:
        ib('POST', '/agent/chat/progress', body, timeout=20)
    except Exception:
        pass
    mark('%s | %s%s' % (stage, detail, (' %d%%' % pct) if pct is not None else ''))


# ---------------------------------------------------------------- 常量

LLAMA_TAG = os.environ.get('LLAMA_TAG', 'b13016')
LLAMA_URL = ('https://github.com/ggml-org/llama.cpp/releases/download/%s/'
             'llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz' % (LLAMA_TAG, LLAMA_TAG))
CUDART_URL = ('https://github.com/ggml-org/llama.cpp/releases/download/%s/'
              'cudart-llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz' % (LLAMA_TAG, LLAMA_TAG))
HF_REPO = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'
HF_MIRROR = 'https://hf-mirror.com'
# /kaggle/working 只有 20G，权重 23~31GB 放不下；根分区有 967G 可用。
MODEL_ROOT = os.environ.get('CHAT_MODEL_ROOT', '/tmp/qwen4')
LLAMA_DIR = '/tmp/llama'
LOG_PATH = '/tmp/llama-server.log'
PORT = int(os.environ.get('CHAT_PORT', '8080'))
IDLE_TIMEOUT_S = int(os.environ.get('CHAT_IDLE_TIMEOUT_S', '600'))
MAX_RUNTIME_S = int(os.environ.get('CHAT_MAX_RUNTIME_S', str(90 * 60)))

# 预设表必须和站点 chats.js 保持一致（站点按 presetId 下发，worker 按 file 拉权重）。
# size 是模型卡上的十进制 GB，用来算下载进度。
PRESETS = {
    'qwen4-iq2xs-32k':   {'file': 'Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf',
                          'ctx': 32768, 'quant': 'IQ2_XS', 'size': 24.23e9},
    'qwen4-iq2xxs-128k': {'file': 'Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf',
                          'ctx': 131072, 'quant': 'IQ2_XXS', 'size': 23.14e9},
    'qwen4-iq3s-16k':    {'file': 'Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf',
                          'ctx': 16384, 'quant': 'IQ3_S', 'size': 31.09e9},
}
# 降档链：显存不够时按这个顺序退
FALLBACK = ['qwen4-iq2xs-32k', 'qwen4-iq2xxs-128k']

# llama-server 日志里的硬错：出现就直接收工，不在降档链上白耗时间
FATAL_PAT = re.compile(r'unknown (model )?architecture|unsupported architecture|'
                       r'invalid magic|unknown quantization|failed to load model',
                       re.I)
OOM_PAT = re.compile(r'out of memory|cudaMalloc|alloc failed|not enough memory|'
                     r'GGML_ASSERT|failed to allocate', re.I)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def nvidia():
    r = sh('nvidia-smi --query-gpu=index,name,memory.total,memory.used '
           '--format=csv,noheader,nounits')
    out = []
    for line in (r.stdout or '').strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) >= 4:
            out.append({'index': int(p[0]), 'name': p[1],
                        'totalMB': int(float(p[2])), 'usedMB': int(float(p[3]))})
    return out


def log_tail(n=4000):
    try:
        with open(LOG_PATH, 'rb') as f:
            return f.read()[-n:].decode('utf-8', 'replace')
    except Exception:
        return ''


# ---------------------------------------------------------------- 装 llama.cpp

def ensure_llama():
    exe = os.path.join(LLAMA_DIR, 'llama-server')
    if os.path.exists(exe):
        return exe
    os.makedirs(LLAMA_DIR, exist_ok=True)
    report('llama', '下载 llama.cpp %s（CUDA 12.8 预编译）' % LLAMA_TAG, pct=0)
    for i, (url, name) in enumerate(((LLAMA_URL, 'llama.tar.gz'), (CUDART_URL, 'cudart.tar.gz'))):
        dst = os.path.join(LLAMA_DIR, name)
        r = sh('curl -sSL --retry 3 -o %s "%s"' % (dst, url))
        if r.returncode != 0 or not os.path.exists(dst):
            report('error', 'llama.cpp 下载失败', log=(r.stderr or '')[:800],
                   error='下载失败：%s' % url)
            return None
        sh('tar -xzf %s -C %s --overwrite' % (dst, LLAMA_DIR))
        os.remove(dst)
        report('llama', 'llama.cpp 解压 %d/2' % (i + 1), pct=50 * (i + 1))
    # 预编译包可能把可执行文件放在子目录里
    found = sh('find %s -name "llama-server" -type f | head -1' % LLAMA_DIR).stdout.strip()
    if not found:
        report('error', '解压后找不到 llama-server', error='解压后找不到 llama-server')
        return None
    sh('chmod +x "%s"' % found)
    # 依赖的 .so（cudart 包里）在同目录，设 LD_LIBRARY_PATH
    os.environ['LD_LIBRARY_PATH'] = (
        os.path.dirname(found) + ':' + LLAMA_DIR + ':'
        + os.environ.get('LD_LIBRARY_PATH', ''))
    report('llama', 'llama-server 就绪', pct=100)
    return found


# ---------------------------------------------------------------- 拉权重

def _download(url, dst, expect, stage, label):
    """curl 后台下，边下边报进度。返回 True/False。"""
    p = subprocess.Popen(
        ['curl', '-sSL', '--retry', '3', '-C', '-', '-o', dst, url],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    last = 0
    while p.poll() is None:
        time.sleep(5)
        try:
            got = os.path.getsize(dst)
        except OSError:
            continue
        if expect and got != last:
            last = got
            report(stage, label, pct=got * 100.0 / expect)
    err = (p.stderr.read() or b'').decode('utf-8', 'replace') if p.stderr else ''
    ok = p.returncode == 0 and os.path.exists(dst)
    if not ok:
        mark('下载失败：%s' % err[:300])
    return ok


def fetch_model(fname, expect=0):
    os.makedirs(MODEL_ROOT, exist_ok=True)
    dst = os.path.join(MODEL_ROOT, fname)
    if os.path.exists(dst) and (not expect or os.path.getsize(dst) > expect * 0.9):
        mark('权重已在：%s（%.1f GB）' % (fname, os.path.getsize(dst) / 1e9))
        return dst
    label = '下载权重 %s' % fname
    for base in ('https://huggingface.co', HF_MIRROR):
        url = '%s/%s/resolve/main/%s' % (base, HF_REPO, fname)
        report('model', label + ('（镜像）' if base == HF_MIRROR else ''), pct=0)
        t0 = time.time()
        if _download(url, dst, expect, 'model', label):
            got = os.path.getsize(dst)
            report('model', '权重就绪 %.1f GB，用时 %.0fs' % (got / 1e9, time.time() - t0), pct=100)
            return dst
        try:
            os.remove(dst)
        except OSError:
            pass
    report('error', '权重下载失败', error='权重下载失败：%s' % fname)
    return None


# ---------------------------------------------------------------- 起服务

def start_server(exe, model, ctx, ngl=99, ts='1,1'):
    """起 llama-server。返回 (Popen, None) 或 (None, 原因)；原因里 'fatal' 表示别再试了。"""
    log = open(LOG_PATH, 'ab')
    cmd = [
        exe,
        '-m', model,
        '--host', '127.0.0.1', '--port', str(PORT),
        '-c', str(ctx),
        '-ngl', str(ngl),
        '--split-mode', 'layer',
        '--tensor-split', ts,
        '--jinja',
        '-t', '8',
        '-np', '1',
        '-b', '512', '-ub', '512',
        '--cache-type-k', 'f16',
        '--cache-type-v', 'f16',
    ]
    mark('启动：%s' % ' '.join(cmd))
    report('load', '加载模型（ctx=%d，%s）' % (ctx, os.path.basename(model)))
    p = subprocess.Popen(cmd, stdout=log, stderr=log, env=os.environ.copy())
    t0 = time.time()
    while time.time() - t0 < 900:
        if p.poll() is not None:
            tail = log_tail()
            mark('!! llama-server 退出，码 %s' % p.returncode)
            mark(tail[-1500:])
            if FATAL_PAT.search(tail):
                report('error', 'llama.cpp 不认这个模型', log=tail,
                       error='llama-server 报架构/量化不支持：%s'
                             % (FATAL_PAT.search(tail).group(0)))
                return None, 'fatal'
            return None, 'oom' if OOM_PAT.search(tail) else 'exit'
        try:
            with urllib.request.urlopen('http://127.0.0.1:%d/health' % PORT, timeout=3) as r:
                if r.status == 200:
                    report('load', 'llama-server 就绪（%.0fs）' % (time.time() - t0), pct=100)
                    return p, None
        except Exception:
            pass
        if int(time.time() - t0) % 60 < 4:
            report('load', '加载中…（%.0fs）' % (time.time() - t0))
        time.sleep(4)
    report('error', '15 分钟还没就绪', log=log_tail(), error='加载超时')
    p.kill()
    return None, 'timeout'


def boot_preset(exe, pid):
    """按预设起服务；显存不够就沿降档链退。返回 (proc, presetId, model, ctx) 或 None。"""
    chain = [pid] + [x for x in FALLBACK if x != pid]
    for cand in chain:
        spec = PRESETS.get(cand)
        if not spec:
            continue
        model = fetch_model(spec['file'], spec.get('size') or 0)
        if not model:
            continue
        for ctx in (spec['ctx'], spec['ctx'] // 2, min(8192, spec['ctx'])):
            p, why = start_server(exe, model, ctx)
            if p:
                return p, cand, model, ctx
            if why == 'fatal':
                return None
            mark('ctx=%d 起不来（%s），降一档再试' % (ctx, why))
        mark('预设 %s 起不来，换更小的量化' % cand)
    report('error', '所有预设都起不来', log=log_tail(), error='所有预设都起不来（显存不够或模型不支持）')
    return None


def stop_server(proc):
    if not proc:
        return
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    # 等显存真的放掉再起下一个
    for _ in range(15):
        used = sum(g['usedMB'] for g in nvidia())
        if used < 1500:
            return
        time.sleep(2)


# ---------------------------------------------------------------- 推理

def warmup():
    """跑一小段，量一下生成速度（tok/s），顺便确认真的能出字。"""
    t0 = time.time()
    payload = {'messages': [{'role': 'user', 'content': 'hi'}],
               'max_tokens': 24, 'stream': False, 'temperature': 0.7}
    try:
        req = urllib.request.Request(
            'http://127.0.0.1:%d/v1/chat/completions' % PORT,
            data=json.dumps(payload).encode('utf-8'), method='POST',
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read().decode('utf-8'))
        n = int(((j.get('usage') or {}).get('completion_tokens')) or 24)
        dt = max(0.001, time.time() - t0)
        return round(n / dt, 2)
    except Exception as e:
        mark('预热失败：%s' % e)
        return 0


def stream_turn(turn):
    """跑一轮对话，把 token 流式吐回站点。"""
    tid = turn['id']
    msgs = [{'role': 'system', 'content': turn.get('sys') or ''}]
    for m in turn.get('messages') or []:
        if m.get('role') in ('user', 'assistant') and m.get('content'):
            msgs.append({'role': m['role'], 'content': m['content']})
    payload = {
        'messages': msgs,
        'temperature': turn.get('temperature', 0.7),
        'max_tokens': turn.get('maxTokens', 2048),
        'stream': True,
        'cache_prompt': True,
    }
    req = urllib.request.Request(
        'http://127.0.0.1:%d/v1/chat/completions' % PORT,
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
        headers={'Content-Type': 'application/json'})
    seq = 0
    buf = b''
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                buf += line
                if not buf.endswith(b'\n'):
                    continue
                raw, buf = buf, b''
                s = raw.decode('utf-8', 'replace').strip()
                if not s or not s.startswith('data:'):
                    continue
                body = s[5:].strip()
                if body == '[DONE]':
                    break
                try:
                    j = json.loads(body)
                except Exception:
                    continue
                if j.get('usage'):
                    usage = j['usage']
                for ch in j.get('choices') or []:
                    d = ch.get('delta') or {}
                    # 思考过程和正文分开回传，前端可以折叠
                    for kind, key in (('reasoning', 'reasoning_content'), ('content', 'content')):
                        txt = d.get(key)
                        if txt:
                            ib('POST', '/agent/chat/chunk',
                               {'turnId': tid, 'kind': kind, 'text': txt})
                            seq += 1
        ib('POST', '/agent/chat/done', {'turnId': tid, 'usage': usage})
        mark('回合 %s 完成，%d 段' % (tid[-6:], seq))
        return True
    except Exception as e:
        mark('回合 %s 失败：%s' % (tid[-6:], e))
        try:
            ib('POST', '/agent/chat/done', {'turnId': tid, 'error': str(e)[:500]})
        except Exception:
            pass
        return False


# ---------------------------------------------------------------- 主循环

def main():
    mark('=== 聊天 worker 启动 ===')
    gpus = nvidia()
    report('boot', 'GPU：%d 张' % len(gpus))
    mark('GPU：%s' % json.dumps(gpus, ensure_ascii=False))
    if len(gpus) < 2:
        mark('!! 只看到 %d 张卡，分层没意义' % len(gpus))

    exe = ensure_llama()
    if not exe:
        sys.exit(1)

    want = os.environ.get('CHAT_PRESET', 'qwen4-iq2xs-32k')
    booted = boot_preset(exe, want)
    if not booted:
        sys.exit(1)
    proc, pid, model, ctx = booted
    mark('已加载 %s（%s，ctx=%d）' % (pid, os.path.basename(model), ctx))

    speed = warmup()
    gpus = nvidia()
    mark('预热 %s tok/s，显存 %s' % (speed, json.dumps(gpus, ensure_ascii=False)))
    try:
        ib('POST', '/agent/chat/ready',
           {'presetId': pid, 'ctx': ctx, 'quant': PRESETS[pid]['quant'],
            'gpus': gpus, 'speed': speed})
    except Exception as e:
        mark('上报 ready 失败：%s' % e)

    last_active = time.time()
    while time.time() - T0 < MAX_RUNTIME_S:
        if proc.poll() is not None:
            mark('!! llama-server 挂了（码 %s），收工' % proc.returncode)
            report('error', 'llama-server 挂了', log=log_tail(),
                   error='llama-server 意外退出（码 %s）' % proc.returncode)
            break
        if time.time() - last_active > IDLE_TIMEOUT_S:
            mark('已 %d 秒没有对话，收工' % IDLE_TIMEOUT_S)
            break
        # 先只领「和当前档位匹配」的回合；没有再问有没有别的档位在等 ——
        # 有就换档重起（权重要重新下，慢，但不会让用户的话一直挂着）。
        turn = None
        try:
            # wait 上限 8 秒：公网网关 ~20 秒处会 502
            r = ib('GET', '/agent/chat/next?wait=8&caps=%s' % pid, timeout=30)
            if r and r.get('turn'):
                turn = r['turn']
        except Exception as e:
            mark('领回合异常：%s' % e)
            time.sleep(3)
            continue
        if not turn:
            try:
                r = ib('GET', '/agent/chat/next?wait=6', timeout=30)
                if r and r.get('turn'):
                    turn = r['turn']
            except Exception as e:
                mark('领回合异常：%s' % e)
                time.sleep(3)
                continue
        if not turn:
            continue

        last_active = time.time()
        want_id = turn.get('presetId') or pid
        if want_id != pid:
            report('switch', '切换到 %s，重启 llama-server' % want_id)
            stop_server(proc)
            booted = boot_preset(exe, want_id)
            if not booted:
                try:
                    ib('POST', '/agent/chat/done',
                       {'turnId': turn['id'], 'error': '这个档位在 2×T4 上起不来：%s' % want_id})
                except Exception:
                    pass
                sys.exit(1)
            proc, pid, model, ctx = booted
            speed = warmup()
            try:
                ib('POST', '/agent/chat/ready',
                   {'presetId': pid, 'ctx': ctx, 'quant': PRESETS[pid]['quant'],
                    'gpus': nvidia(), 'speed': speed})
            except Exception:
                pass
        stream_turn(turn)
        last_active = time.time()

    mark('收工，关 llama-server')
    stop_server(proc)


if __name__ == '__main__':
    main()
