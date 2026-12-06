# 在 Kaggle 免费双 T4 上跑两个 ComfyUI 实例

> 一份工程实践记录：怎么在 2×T4（各 16GB）上同时跑 Krea-2 文生图和 MiniMax-H3 图生视频，以及过程中踩穿的三个真实障碍。不卖课、不吹参数，只记实测数据和可复用的代码。

Kaggle 免费给的 T4 x2 单张 16GB、合计 30GB 内存。这配置看着能跑 12B 级模型，但真上手会发现：**账面够用，物理不够**——QuantFunc 引擎自己管显存，ComfyUI 看不见；模型加载完 VAE 就没地方了。更麻烦的是，两个实例各占一张卡之后，显存释放、任务调度、模型就绪顺序全都要重做。

这篇记录的是怎么一步步拆掉这些问题的。最终状态：

- 两张 T4 各跑一个 ComfyUI，GPU0 出视频、GPU1 出图，**互不阻塞**
- 视频走「同卡采样 → 引擎级卸载 → 同卡解码」，**5.0–5.5 分钟/条**，比原来的跨卡方案（5.8 分钟）还快，还把 GPU1 空了出来
- 谁的模型先下完谁先开工，冷启动省 30–60 秒

---

## 一、硬件与约束

| 资源 | 实际值 |
|---|---|
| GPU | 2× NVIDIA Tesla T4，各 15360 MiB，**sm75（Turing）** |
| 内存 | 30 GB |
| 工作盘 | `/kaggle/working` 20GB，`/kaggle/input` 20GB |
| 模型体积 | Krea2 int4 8.83GB；H3 DiT int4 12.4GB；H3 编码器 13.3GB；H3 VAE 5.8GB |

两个硬约束决定了后面所有设计：

1. **sm75 没有 FP8 tensor core。** FP8 权重在这张卡上要反量化成 FP16 再算，只省显存不省速度。所以图像档换成 QuantFunc 的 **W4A4 int4 r128**，走原生 int4 计算（官方 4090 实测 denoise 3.13×、端到端 2.6×，画质与 FP8/INT8 ConvRot 持平）。
2. **单卡 16GB 装不下「DiT + VAE + 激活」。** 视频 DiT 引擎占 ~14GB，VAE 要 5.2GB，同卡原子流程必 OOM。要么跨卡，要么想办法在执行中途把 DiT 的显存彻底还回来。

---

## 二、架构

```
                 ┌──────────────────────────────────┐
                 │  单线程 producer（唯一领单者）      │
                 │  按任务类型分流到两个本地队列        │
                 │  信号量 = 真正在跑的实例数          │
                 └───────┬──────────────┬───────────┘
                         ▼              ▼
        ┌────────────────────────┐  ┌────────────────────────┐
        │ GPU0 · ComfyUI:8188    │  │ GPU1 · ComfyUI:8189    │
        │ MiniMax-H3 r2v         │  │ Krea-2 t2i             │
        │ CUDA_VISIBLE_DEVICES=0 │  │ CUDA_VISIBLE_DEVICES=1 │
        │ 采样→卸引擎→同卡解码     │  │ 采样→解码              │
        └────────────────────────┘  └────────────────────────┘
```

### 为什么领单必须单线程

两个实例各自去轮询任务接口，结果是**两个 worker 抢同一张单**——只要服务端的过滤有缝，同一单就派两次。改成 producer 单线程领单、按类型投本地队列，抢单在结构上不可能发生。

信号量槽位等于实例数：consumer 跑完才交还，producer 拿到槽位才去领下一单。这样服务端的「处理中」数量永远等于真正在跑的实例数，不会出现「显示生成中但一直不动」。

---

## 三、障碍一：QuantFunc 引擎的显存隐身术

### 现象

QuantFunc 是独立 C++/CUDA 引擎，自己分配显存，**不进 PyTorch 的 `allocated`/`loaded` 账面**。ComfyUI 日志长这样：

```
loaded completely; 13525.94 MB usable, 0.00 MB loaded, full load: False
```

账面写 0 MB，物理显存其实已经被引擎吃了 11.88GB 权重 + 约 2.4GB 采样期 workspace。后果是 ComfyUI 以为显存全空，VAE 解码申请 168MB 直接撞墙：

```
Currently allocated 266 MiB / Requested 168 MiB / Free (according to CUDA) 22.81 MiB / Device limit 14.56 GiB
```

### 走过的弯路（都是实测）

| 尝试 | 结果 |
|---|---|
| ComfyUI `/free {unload_models:true}` | 返回 200，显存 **14241 → 14241 MB，释放 0** |
| 换 1.04GB lightVAE 原子流程 | 采样 16.6 s/it 史上最快，解码照样 OOM |
| 只调 `unload_vram()` | 只还「可卸载」部分，权重被 handle 绑着，仍释放 0 |

根因查到 ComfyUI 源码里：执行期 clone 的卸载走 `model.detach(unpatch_all=False)`，而 `QFModelPatcher` 只在 `unpatch_all=True` 时才调引擎卸载——`/free` 根本摸不到真持有显存的 handle。

> 顺带记一句：当时有人据此下结论「同卡彻底不行」。这个判断是错的——它只证伪了两条具体分支（靠 `/free` 卸载、不卸载换小 VAE），真正该验的引擎级卸载当时根本没试。别在证据不足时给整条路判死刑。

### 解法

在 ComfyUI 进程内注入一个极小的节点，直接操作插件的 `_PIPELINE_CACHE`：

```python
eng.end_session_if_open()
eng.unload_vram(UINT64_MAX)              # 第一刀：还 workspace
_retire_handle(key, eng, force_shutdown=True)  # 第二刀：连 handle 一起销毁
```

完整可复用代码见 [`snippets/qf_engine_unload.py`](snippets/qf_engine_unload.py)。

阶段边界顺序：**采样 → 引擎卸载 → `/free` → nvidia-smi 验收（<8000MB 直接失败）→ 同卡 VAE 解码**。

实测：

```
resident 11145 MB -> 141 MB, freed 14857 MB
cuda free 670 MB -> 14710 MB
nvidia-smi 14241 MB -> 201 MB（释放 14040 MB）
```

连续两单端到端出片（330s / 300s）。第二单成功说明引擎销毁后能冷重建，**一单失败污染下一单**的老问题也一起解决（此前引擎占着 11.88GB 不放，下一单 4 秒就 `VRAM grow failed`）。

这一步是整个方案的命门：它把同卡从 OOM 死路变成 5.0–5.5 分钟/条，比跨卡还快，且不再占着 GPU1。

### 两个实现细节，踩过坑

1. **找插件模块不能用 `hasattr`。** 有模块实现了 `__getattr__` 会动态返回 torch `_OpNamespace`，拿到的假 `_PIPELINE_CACHE` 没有 `.items()`，节点直接抛异常。必须同时校验「缓存是真 dict」且「qfmp 真有 QFModelPatcher」。
2. **诊断日志必须实时转发到主日志。** 节点里的 resident/freed 数不转出来，失败时只能看到「释放 0 MB」，等于盲测。

---

## 四、障碍二：按卡独立启动的流水线

冷启动账单里，两套模型下载占 200+ 秒。原实现是「两套都下完 → 一起启动」，先就绪的卡白等几十秒，而且一张卡下载失败会拖死另一张。

改成**分工在下载前定死、每个 slot 独立跑完整流水线**：

```
prepare(kind) → start_comfy(port, gpu, outdir) → 置 READY → refresh_caps()
  → release 本 kind 信号量 → consumer_loop
```

可独立运行的骨架见 [`snippets/dual_instance_scheduler.py`](snippets/dual_instance_scheduler.py)。

三个必须同时改对的点：

1. **能力集原地修改，不能整体替换 set 对象。** producer 线程拿的是同一个 set 的引用，整体替换后它永远看不到新能力。这是最隐蔽的一个坑。
2. **能力集为空时 producer 不能请求服务端。** 空的 `caps` 参数常被当成「不限预设」，会把没装模型的任务派过来。
3. **信号量按任务类型分开，下载阶段豁免 idle 看门狗。** 否则第一个卡还在下模型时 producer 就按「长时间没活」收工跑了。

进程隔离用 `CUDA_VISIBLE_DEVICES` 而不是 `--cuda-device`：后者把进程限定单卡，`torch.cuda.device_count()` 只剩 1。两个实例各自绑定一张卡、独立端口、独立输出目录。

实测（脚本启动后计时）：

```
[227.3s] [image] 模型就绪 → GPU1 启动（不等另一张卡）
[260.9s] [video] 模型就绪 → GPU0 启动
[323.4s] 能力集 10 个预设 → [video/GPU0] 上岗
[323.9s] 能力集 11 个预设（+krea2）→ [image/GPU1] 上岗
[326.8s] 领到图单 → image 队列
[327.3s] 领到视频单 → video 队列
```

---

## 五、障碍三：Krea-2 int4 的两个 PDIV 坑

图像档换 QuantFunc W4A4 int4 后连炸两次，错误码都是 `QF:KR_RS_PDIV`，但根因完全不同。

**第一层——采样器。** 沿用老 FP8 模板的 `euler + beta`，而 QuantFunc 官方 Krea2 示例写死 `res_multistep / simple / CFG 1 / 8 步`。改完采样器，错误依旧。

**第二层——分辨率。** 新日志堆栈落在 `_sampling_geometry`，指向 C++ 引擎的几何检查。图单 752×1336，latent 下采样 8 倍是 **94×167**——167 是奇数。Krea2 的 DiT patchify 要求 latent 宽高都是偶数（Go 实现 `golem/krea2` 文档原话：latent of 16×h×w, h and w even；官方 `inference.py` 也写 padded up to a multiple of 16）。

所以像素宽高必须是 **16 的倍数**，只对齐 8 会产出奇数 latent：

```python
# 错：752×1336 → latent 94×167（奇数）→ QF:KR_RS_PDIV
# 对：752×1328 → latent 94×166（全偶数），面积仍 0.999MP
step = 16
w = max(256, round(sqrt(px * r) / step) * step)
h = max(256, round(sqrt(px / r) / step) * step)
```

另外 QF int4 权重不能被普通 `LoraLoaderModelOnly` patch，必须走 `QuantFuncNativeLoRA` 的 in-place hot-swap；不兼容的 LoRA（kohya/LyCORIS/DoRA）读 safetensors 头探测后直接摘掉，别让它拖垮整单。

---

## 六、其它实测结论

- **H3 的 NestedTensor**：上游 `SaveLatent` 调 `.contiguous()` 会炸。给 SaveLatent 打字符串补丁不可靠（源码锚点会漂移），改成自定义节点直接 `torch.save` 原始 sampler 输出。见 [`snippets/qf_latent_io.py`](snippets/qf_latent_io.py)。文件名后缀要去重，否则写成 `.latent.latent`。
- **`--force-fp16`**：sm75 遇到 bf16 权重会退回 fp32 manual cast（8.1 TFLOPS），强制 fp16 走 tensor core（65 TFLOPS）。同架构 2080Ti 实测 46.08s → 13.66s，是单卡最大一笔提速。
- **`--lowvram` + `expandable_segments`**：前者逼模型分层按需上卡，后者治「8 步跑完只占 300MiB 却分配不出 168MiB」的缓存碎片。
- **失败会污染整场会话**：一单在采样末尾炸掉后引擎仍占着显存，下一单 4 秒就 OOM。每单开头和失败后都主动清理是必需的。
- **Kaggle push 会被饿死**：`kaggle kernels push` 只建版本不启动，状态长期 `QUEUED → CANCEL_ACKNOWLEDGED`；网页 Run All 才是可靠启动方式。

---

## 七、仓库内容

```
.
├── README.md                         本文
├── snippets/
│   ├── qf_engine_unload.py           QuantFunc 引擎级显存卸载节点（核心）
│   ├── qf_latent_io.py               H3 NestedTensor latent 存取节点
│   └── dual_instance_scheduler.py    按卡 ready 的双实例调度骨架（可独立运行）
├── krea2_t2i.api.json                Krea-2 文生图 workflow 示例（int4 + QF 原生 LoRA）
└── h3_i2v.api.json                   MiniMax-H3 参考图生视频 workflow 示例
```

`snippets/` 里的三个文件都是**脱离业务、可直接用**的：两个 ComfyUI 自定义节点放到 `custom_nodes/` 即可，调度骨架 `python dual_instance_scheduler.py` 能独立跑演示。

workflow 示例里的模型名按实际下载的文件填，替换成你自己放的路径即可。

---

## 八、复现要点

1. Kaggle 建 script kernel，Accelerator 选 **GPU T4 x2**，Internet 打开。
2. 装 ComfyUI + `ComfyUI-QuantFunc` + `ComfyUI-GGUF`（H3 支持）+ `ComfyUI-MultiGPU`。
3. 模型从 HuggingFace 直拉（Kaggle↔HF 内网 ~150MB/s）。**不要挂 Dataset**——实测 35GB Dataset 挂载要 40 分钟以上，比直拉慢一个数量级。
4. 启动参数带上 `--force-fp16 --lowvram --preview-method none --cache-none`，环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
5. 两个 ComfyUI 进程用 `CUDA_VISIBLE_DEVICES=0/1` 隔离，端口 8188/8189，输出目录分开。
6. 视频两阶段：采样 workflow 末尾用 `QFSaveLatent`；阶段边界提交 `QFEngineUnload` 小图；解码 workflow 用 `QFLoadLatent`，并确认 nvidia-smi 显存已降下来。

没有花哨的 benchmark 表格，上面的数字都是从 kernel 日志里直接抄的。能跑起来的配置比跑分更重要。


---

## 2026-12-05 更新

### 账号池：按队列深度决定拉起几个实例

`SaveKernel` 每次 push 是**新建**一个 session，不会顶掉旧的；单账号最多 2 个并发
batch session。反复 push 会把槽位占满，之后每次新版本都在 Kaggle 队列里干等 ——
手动 Stop 一下就立刻排上，就是这个原因。

唤醒前先查每个账号**最近 3 个版本各占着几个 session**，只挑真有空位的推：

| 队列待办 | 拉起实例数 |
|---|---|
| 1~2 单 | 1 个账号（2 张 T4） |
| 3 单以上 | 2 个账号 |

几个账号都有空位时，挑近 7 天用得最少的。Kaggle 的 API 不给 token 查剩余 GPU 配额
（账号/额度类 RPC 全部 404），所以「用得最少」是站点按「推送时刻 → worker 心跳断开」
自己累加的，滚动 7 天窗口，不是 Kaggle 的数。

### 一次性引导：任何账号都不用配 Kaggle Secrets

worker 启动要读 `IB_BASE` / `PC_TOKEN` / `UI_KEY` / `QF_API_KEY`。原先只能在
Kaggle 网页的 Add-ons → Secrets 手工配，每加一个账号就要再配一遍。

现在站点推 kernel 时往源码头部塞两行 —— **站点地址 + 一次性令牌**（都不是长期凭据），
worker 起来后拿令牌 `POST /agent/bootstrap` 换回四个真值。

- 令牌 256 位随机、**单次有效**（兑换即作废）、**60 分钟过期**
- 无效令牌**不写盘**（这接口在公网上，乱猜的请求量可以很大）
- `IB_BASE` 用 `.env` 里的 `WAKE_PUBLIC_BASE`，**不能**信请求的 Host ——
  公网网关转发时会把 Host 改写成内网地址

### 看门狗：空闲 5 分钟收工

配额按 GPU 秒扣（实测跑一条 3 分钟的片子扣 0.10h = 360 GPU 秒 = 时长 × 2 张卡），
一个 12 分钟的空转会话要烧 1440 GPU 秒 ≈ 0.4h。

两个必须注意的坑：

1. **空闲计时器不能把「正在渲染」算成空闲。** `last_active` 只在领单时刷新，
   一条 8 秒片要渲 20 分钟，producer 会在第 5 分钟就判「没活干」收工。片子不会死
   （哨兵等 consumer 跑完），但这个会话就白瞎了。所以有槽位在忙就按住计时器。
2. **consumer 的兜底看门狗必须比 producer 长**（3 倍）。它的作用是「producer 收工时
   哨兵被丢掉」的保险；设成一样长的话，一个 5 分钟没接到活的槽位会自己退出，
   信号量永远不释放，2 个槽位就只剩 1 个。

### 压测结论

读路径 1800 请求 / 并发 40：0 个 5xx、0 超时。`/healthz` 这种空接口 p50 也是 590ms，
说明这 590ms 是公网网关的固定开销，不是应用慢。

建单链路 200 单 / 并发 40：建单、落库、提交、插队、取消全链路 0 丢单、0 异常；
重复提交 409、重复取消 409、重复插队保留最早时间戳（不会把单子往后推）。

**压测踩出来的真 bug**：容量淘汰原来不分青红皂白按 `updatedAt` 丢「已结束」的单，
而 `done` 是已结束的一种 —— 一口气提交 200 单就会把真正出了片的记录连目录一起删掉
（作品本身在 gallery 里还在，但「刚完成」面板里的条目没了）。已改成两档：先丢
`failed`/`cancelled`/`expired`，只有垃圾丢光还不够时才动 `done`。


---

## 2026-12-05 更新（续）：Qwen4-35B 聊天 worker

### 模型与硬件账

- 模型：`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`（架构 `qwen4exp`，基于
  `Qwen/Qwen4-35B-A3B`，MoE 35B / 激活 3B，Apache 2.0）
- 2×T4 = 32GB（SM75：无 BF16、无 FP8），**只有 2~3 bit 档装得下**（模型卡十进制 GB）：
  IQ2_XXS 23.1 / IQ2_XS 24.2 / IQ3_S 31.1；IQ4_XS 35.4 起全部超
- KV cache 不是瓶颈：40 层里 3:1 是 Gated DeltaNet 线性注意力，状态恒定不随上下文涨；
  真正随上下文增长的只有约 10 层稀疏注意力（~40KB/token）→ 128K 也就 5GB

### 分层而不是张量并行

`--split-mode layer --tensor-split 1,1`：40 层按显存均摊到两张卡。

不用 tensor parallel 的原因：T4 之间没有 NVLink（走 PCIe），而 MoE 的 256 个专家
每层都要 all-reduce，通信开销会吃掉大半收益；layer split 只在层边界传一次激活。

llama.cpp 用官方预编译 `b13016`（CUDA 12.8），该版本的 `llama-arch.h` 里已经有
`LLM_ARCH_QWEN4EXP`。

### 三个预设

| 预设 | 量化 | 上下文 | 权重 | 说明 |
|---|---|---|---|---|
| 均衡 | IQ2_XS | 32K | 24.2GB | 质量和速度平衡，日常首选 |
| 长文 | IQ2_XXS | 128K | 23.1GB | 权重最省，适合贴长文档 |
| 质量 | IQ3_S | 16K | 31.1GB | 画质最好但显存最紧，起不来会自动降档 |

降档链：ctx → ctx/2 → min(8192, ctx) → 换更小的量化档位。llama-server 日志里出现
`unknown architecture` 这类硬错就直接收工，不在降档链上白耗时间。

### 进度回传

站点看不到 Kaggle 的日志（私有 kernel 的 output 接口 404），所以 worker 每一步都
`POST /agent/chat/progress` 报回去：下载 llama.cpp / 权重百分比、加载结果、失败原因
和 llama-server 日志尾巴。网页侧边栏直接显示「云端启动中：下载权重 43%」。

### 踩到的坑：改 kernel 标题 = 换 slug

chat 模式最初给标题加了 `-chat` 后缀，结果两个账号的 kernel 都被 Kaggle 改名成
`…-b-chat`：配置里的旧 slug 全部 404（渲染链路跟着一起哑掉），而且那两次 push
只存了版本、**压根没起会话**。

现在 `wake-cloud.js`：

1. 先解析真实 ref —— `GetKernel` 404 就按 basename 前缀在账号自己的 kernel 列表里找回来；
2. **原样回传标题，绝不再改**；
3. 渲染和聊天共用同一个 kernel，靠推哪个文件区分（`main.py` / `chat_main.py`）；
4. 槽位扫描从最近 3 个版本放宽到 6 个，避免漏掉还在跑的旧会话而误判「有空位」。


---

## 2026-12-06 更新：Kaggle API 行为变了，推完不再自动起会话

### 现象

两个账号各推一版（`SaveKernel` 返回 200 + versionNumber），随后
`GetKernelSessionStatus` 一直回 `{}` —— 版本存下来了，**会话压根没建**。
连一个 `enableGpu: false` 的 CPU 探测 kernel 也是一样，所以不是 GPU 配额问题。

### 真正的原因和解法

`SaveKernel` 现在只存版本，要跑必须再调一次：

```
POST https://api.kaggle.com/v1/kernels.KernelsApiService/CreateKernelSession
{ "slug": "user/kernel-slug", "versionLabel": "v125" }
→ 200 { "name": "operations/create-kernel-session/378693612",
        "metadata": { "kernelSessionId": 378693612 } }
```

### 判断「这一版起没起会话」不能只信状态接口

`GetKernelSessionStatus` 对 `CreateKernelSession` 建的会话**也回 `{}`**，不可信。
可靠的信号是 kernel 列表里的 `lastRunTime` —— 会话一建出来它就变：

```
GET https://www.kaggle.com/api/v1/kernels/list?user=<user>&pageSize=100
```

所以 `pushOne` 的顺序是：`SaveKernel` → 查状态接口 → 状态是 NONE 就等 3 秒再比
`lastRunTime` → 确实没变才 `CreateKernelSession`。这样万一哪天 `SaveKernel`
又开始自己起会话，也不会把单账号的 2 个槽位顶满。

本地用假 Kaggle（`global.fetch` 打桩）跑过 6 组场景共 20 项断言，全绿：
SaveKernel 不起会话 → 恰好申请 1 次；SaveKernel 已起会话（状态可见 / 只有 lastRun 可见）
→ 0 次；账号下找不到 kernel → 绝不推；返回值里不含 token；chat 模式不被渲染心跳拦住。

### 顺带修掉的三个问题

1. **token 泄漏**：`wake()` 的返回值里 `accounts[].acct` 带着 Kaggle token，而它会随
   `/api/chat/say` 直接发给浏览器（实测抓到了）。现在只回脱敏后的字段。
2. **改标题 = 换 slug**（见上一节）：现在原样回传标题，并在 `GetKernel` 404 时按
   basename 前缀把改名后的 ref 找回来；账号下真的找不到就**不推**，避免误建新 kernel。
3. **长轮询上限 8 秒**：公网网关在 ~20 秒处直接 502（`wait=20` 拿到
   "The sandbox service disconnected or is unavailable."），页面和 worker 都降到 8 秒。


---

## 2026-12-06 更正：自动申请会话默认关闭（`WAKE_CREATE_SESSION`）

上一节说「pushOne 会显式 CreateKernelSession」—— 实测下来这件事**必须默认关掉**。

换了新 API key 之后（老 key 读不到会话状态，一直回 `{}`，站点因此以为没有会话、反复推，
把队列堆到 4+2 个），实测结果：

| 场景 | 结果 |
|---|---|
| 老 key 读会话状态 | 永远 `{}`（等于看不见），但会话其实存在 |
| 新 key 读会话状态 | 正常返回（`CANCEL_ACKNOWLEDGED` / `COMPLETE` / `ERROR`） |
| API 建的会话（有历史会话的 kernel） | 约 20 秒后 `CANCEL_ACKNOWLEDGED` |
| API 建的会话（干净的 kernel） | 状态一直是 `NONE`，从不启动 |
| 网页手动起的会话 | 正常跑完（`COMPLETE`） |

而且残留会话会让手动 Run 直接报
`409 There is a session already running with the provided kernel` —— 自动申请反而挡住人。

所以：

- 默认只存版本，`sessionNote` 直接告诉用户「需要去 Kaggle 点一次 Run」；
- 想恢复自动申请，在 `.env` 里加 `WAKE_CREATE_SESSION=1`（等 token 拿到会话权限再开）；
- 判断「这一版有没有会话」依旧用「状态接口 + kernel 列表 `lastRunTime`」双重确认。

本地模拟 7 组场景 23 项断言全绿（含默认关闭、开关打开、SaveKernel 自己起会话的两种形态、
找不到 kernel 绝不推、返回值不含 token、chat 模式不被渲染心跳拦住）。
