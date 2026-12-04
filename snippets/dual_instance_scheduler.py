"""
双 GPU 按卡独立启动的调度骨架（可独立运行，无业务依赖）

核心思想
--------
两个 GPU 各跑一个 ComfyUI 进程，谁的模型先下完谁先上岗，另一张卡自己等。
不要在 main 里串行下完所有模型再统一启动——冷启动账单里模型下载占 200+ 秒，
串行让先就绪的那张卡白等几十秒，而且一张卡出问题会拖死另一张。

三个必须同时改对的点（漏一个就不 work）：

1. 能力集必须原地修改，不能整体替换 set 对象。
   producer 线程拿到的是同一个 set 的引用，整体替换后它永远看不到新能力。

2. 能力集为空时 producer 不能去请求服务端。
   空的 caps 参数常被当成「不限预设」，会把没装模型的任务派过来。

3. 信号量按任务类型分开计数，且下载阶段豁免 idle 看门狗。
   否则第一个卡还在下模型时 producer 就按「长时间没活」收工跑了。

领单必须是单线程：两个实例各自 GET /jobs 会抢同一张单。producer 唯一领单，
按类型投本地队列，consumer 从队列取——抢单在结构上不可能发生。

运行：python dual_instance_scheduler.py   （纯演示，不连真实服务）
"""

import queue
import random
import threading
import time

# ── 模拟配置 ──────────────────────────────────────────────────
CAPS = set()                       # 当前已就绪的能力集（原地改！）
CAPS_LOCK = threading.Lock()
BOOT_DONE = threading.Event()
ALL_DONE = threading.Event()

# 每个 GPU 一个 slot：(kind, gpu_index, port, 模拟下载秒数)
SLOTS = [
    ("video", "0", 8188, 4),
    ("image", "1", 8189, 2),       # 故意比 video 快，演示「先好先开工」
]

queues = {k: queue.Queue(maxsize=sum(1 for s in SLOTS if s[0] == k))
          for k in {s[0] for s in SLOTS}}
sems = {k: threading.Semaphore(0) for k in queues}   # ready 一个 release 一个
READY = [0]
EXITED = [0]
stat = {"produced": 0, "consumed": 0}


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def refresh_caps(kind, ready):
    """模拟「按已就绪实例更新能力集」。真实场景这里会拉服务端的预设列表。"""
    with CAPS_LOCK:
        if ready:
            CAPS.add(kind)
        else:
            CAPS.discard(kind)
        log("能力集 → %s" % sorted(CAPS))


def prepare(kind, seconds):
    """模拟下载/链接模型。同 kind 可加 per-kind 锁去重，不同 kind 并行下。"""
    log("[%s] 开始下载模型（预计 %ds）" % (kind, seconds))
    time.sleep(seconds)
    log("[%s] 模型就绪" % kind)


def slot_worker(kind, gpu, port, seconds):
    """每张卡独立跑完整流水线：准备 → 启动 → 上报能力 → 消费。"""
    try:
        prepare(kind, seconds)
        log("[%s/GPU%s] 模型好了，启动 ComfyUI@%d（不等另一张卡）" % (kind, gpu, port))
        refresh_caps(kind, True)
        with CAPS_LOCK:
            READY[0] += 1
            if READY[0] >= len(SLOTS):
                BOOT_DONE.set()
        sems[kind].release()
        log("[%s/GPU%s] 已上岗" % (kind, gpu))

        while not ALL_DONE.is_set():
            try:
                work = queues[kind].get(timeout=5)
            except queue.Empty:
                continue
            if work is None:
                break
            log("[%s/GPU%s] 处理任务 %s" % (kind, gpu, work))
            time.sleep(0.5)
            stat["consumed"] += 1
            sems[kind].release()      # 跑完交还槽位
    finally:
        EXITED[0] += 1
        if EXITED[0] >= len(SLOTS):
            ALL_DONE.set()


def producer_loop():
    """唯一领单者。caps 原地读取；空 caps 不请求；按 kind 等槽位。"""
    while time.time() - T0 < 30 and not ALL_DONE.is_set():
        with CAPS_LOCK:
            caps_snapshot = set(CAPS)
        # 关键：能力集为空时绝不能请求服务端（空 caps 可能被当成不限预设）
        if not caps_snapshot:
            time.sleep(0.3)
            continue
        kind = random.choice(sorted(caps_snapshot))
        if not sems[kind].acquire(timeout=3):
            continue                  # 这个 kind 的实例都忙，等空位
        log("领到任务 → %s 队列（当前能力 %s）" % (kind, sorted(caps_snapshot)))
        queues[kind].put("job-%d" % stat["produced"], timeout=3)
        stat["produced"] += 1
        time.sleep(0.4)
    for q in queues.values():
        try:
            q.put(None, timeout=1)
        except queue.Full:
            pass


if __name__ == "__main__":
    T0 = time.time()
    threads = [threading.Thread(target=slot_worker, daemon=True, args=s)
               for s in SLOTS]
    prod = threading.Thread(target=producer_loop, daemon=True)
    prod.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ALL_DONE.set()
    prod.join(timeout=5)
    log("结束：领单 %d / 完成 %d" % (stat["produced"], stat["consumed"]))
