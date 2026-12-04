# InstaBox 云端渲染 Worker（2×T4）

把 Kaggle 免费送的 **2 张 T4** 变成一台不花钱、能自动领单出片的渲染机：接 InstaBox 中转站的任务队列，跑 Krea-2 文生图和 MiniMax-H3 参考图生视频，出完直接回传。全程出站 HTTPS，不需要公网 IP、不需要隧道、不需要内网穿透。

单卡 16GB，跑的是 12B 级模型 + 32B 视觉编码器 + 3D VAE。这套东西能跑起来、还能两张卡同时满载，靠的不是堆硬件，而是把三个真实的工程障碍逐个拆掉。下面按「做了什么 → 难在哪 → 怎么解决」讲。

---

## 一、整体架构

```
                    ┌──────────────────────────────────────┐
                    │  InstaBox 中转站（任务队列 + 预设）     │
                    └───────────────┬──────────────────────┘
                                    │ GET /agent/jobs（长轮询）
                                    ▼
                    ┌──────────────────────────────────────┐
                    │  producer（单线程唯一领单者）           │
                    │  · 按 preset 分流到 image / video 队列 │
                    │  · 信号量控制并发 = 真正在跑的实例数     │
                    └───────┬──────────────────┬───────────┘
                            ▼                  ▼
              ┌─────────────────────┐  ┌─────────────────────┐
              │ GPU0 · ComfyUI:8188 │  │ GPU1 · ComfyUI:8189 │
              │ MiniMax-H3 r2v      │  │ Krea-2 t2i          │
              │ CUDA_VISIBLE_DEVICES│  │ CUDA_VISIBLE_DEVICES│
              │   =0                │  │   =1                │
              └─────────────────────┘  └─────────────────────┘
```

**关键设计：谁先准备好谁先开工。** 两套模型从 HuggingFace 并行下载（Kaggle↔HF 内网 ~150MB/s）。图像模型下完，GPU1 立刻启动 ComfyUI、上报「我会出图」并开始领图单；此时 GPU0 还在下视频模型，自己等，互不阻塞。能力集（`caps`）随每张卡就绪动态追加，没就绪的预设不会派过来。

### 领单为什么必须是单线程

早期版本两个实例各自 `GET /agent/jobs`，结果是**两个 worker 抢同一张单**——服务端只要 caps 过滤有缝就派重复。现在 producer 是唯一领单者，按 preset 投本地队列，抢单在结构上不可能发生。信号量槽位 = 实例数，consumer 跑完才交还，所以服务端的「处理中」数量永远等于真正在跑的实例数，不会出现「网页显示生成中但一直不动」。

---

## 二、难点一：QuantFunc 引擎的显存「隐身术」

### 现象

QuantFunc 是独立 C++/CUDA 推理引擎，自己管显存，**不进 PyTorch 的 `allocated`/`loaded` 账面**。ComfyUI 日志显示：

```
loaded completely; 13525.94 MB usable, 0.00 MB loaded, full load: False
```

账面写 0MB，物理显存其实被引擎吃了 11.88GB 权重 + ~2.4GB 采样期 workspace。后果是 ComfyUI 以为显存全空，VAE 解码时申请 168MB 直接 OOM：

```
Currently allocated 266 MiB / Requested 168 MiB / Free (according to CUDA) 22.81 MiB
```

### 走过的弯路（都是实测，不是猜）

| 尝试 | 结果 |
|---|---|
| ComfyUI `/free {unload_models:true}` | 返回 200，显存 **14241 → 14241 MB，释放 0** |
| 换 1.04GB lightVAE 原子流程 | 采样 16.6 s/it 史上最快，解码照样 OOM |
| 只调 `unload_vram()` | 只还「可卸载」部分，仍释放 0（权重被 handle 绑着） |

根因查到 ComfyUI 源码：执行期 clone 的卸载走 `model.detach(unpatch_all=False)`，而 `QFModelPatcher` 只在 `unpatch_all=True` 时才调引擎卸载——`/free` 根本摸不到真正持有显存的 handle。

### 解法

在 ComfyUI 进程内注入一个极小的 `QFEngineUnload` 节点，直接操作插件模块级 `_PIPELINE_CACHE` 里的真 handle：

```python
for key, eng in engines:
    eng.end_session_if_open()
    eng.unload_vram(UINT64_MAX)
    _retire_handle(key, eng, force_shutdown=True)  # pop 缓存 + qf_xfm_destroy
```

阶段边界顺序：**采样 → 引擎卸载 → `/free` → nvidia-smi 验收（<8000MB 直接失败）→ 同卡 VAE 解码**。

实测效果：

```
resident 11145 MB -> 141 MB, freed 14857 MB
cuda free 670 MB -> 14710 MB
显存占用 14241 MB -> 201 MB（释放 14040 MB）
```

连续两单端到端出片（330s / 300s），第二单成功证明引擎销毁后能冷重建，一单失败污染下一单的老问题也一起解决。

> 这一步是整套方案的命门：它把「同卡采样 + 同卡解码」从 OOM 死路变成了比跨卡更快的可行路径（5.0–5.5 分钟/条 vs 跨卡 5.8 分钟/条），还顺手把 GPU1 空出来当第二个 worker。

---

## 三、难点二：按卡独立启动的流水线

模型下载是冷启动里最贵的一段（两套约 43GB，200+ 秒）。原实现是「两套都下完 → 一起启动」，均值白等 30–60 秒，而且一张卡出问题会拖死另一张。

v134 重构为**分工在下载前定死、每个 slot 独立跑完整流水线**：

```
prepare(kind) → start_comfy(port,gpu,outdir) → 置 READY → refresh_caps()
  → release 本 kind 信号量 → consumer_loop
```

三个必须一起改的点，漏一个就不work：

1. **`refresh_caps()` 必须原地改 `CAPS_IDS`**。原来是整体替换 set 对象，producer 线程拿着旧引用永远看不到新能力集。
2. **能力集为空时 producer 不能请求 `/agent/jobs`**。空 `caps` 参数可能被服务端当成「不限预设」，把没装权重的单派过来。
3. **producer 的信号量按 kind 分开**，且下载阶段豁免 idle 看门狗，否则图像卡还在下模型时 producer 就收工跑了。

实测日志（v134）：

```
[227.3s] [image] 模型就绪 → GPU1 启动（不等另一张卡）
[260.9s] [video] 模型就绪 → GPU0 启动
[323.4s] 云端能力集（10 个预设）… [video/GPU0] 已上岗
[323.9s] 云端能力集（11 个预设，+krea2-t2i）… [image/GPU1] 已上岗
[326.8s] 领到图单 → image 队列
[327.3s] 领到视频单 → video 队列
```

---

## 四、难点三：Krea-2 int4 的两个坑

图像档从 FP8 换成 QuantFunc 的 **W4A4 int4 r128**。T4 是 Turing（sm75），没有 FP8 tensor core——FP8 权重得反量化成 FP16 算，只省显存不省速度；int4 走原生 W4A4，官方 4090 实测 denoise 3.13×、端到端 2.6×，画质与 FP8/INT8 ConvRot 持平。

换引擎后连炸两次，错误码都是 `QF:KR_RS_PDIV`，但根因完全不同：

**第一层——采样器。** 沿用老 FP8 模板的 `euler + beta`，而 QuantFunc 官方 Krea2 示例写死 `res_multistep / simple / CFG 1 / 8 步`。改完采样器后错误依旧。

**第二层——分辨率。** 新日志的堆栈落在 `_sampling_geometry`，指向 C++ 引擎的几何检查。图单 752×1336，latent 下采样 8 倍后是 **94×167**——167 是奇数。Krea2 的 DiT patchify 要求 latent 的 h/w 都是偶数（Go 实现 `golem/krea2` 文档原话：`latent of 16 × h × w, h and w even`；官方 `inference.py` 也写「padded up to a multiple of 16」）。所以像素宽高必须是 **16 的倍数**，只对齐 8 会产出奇数 latent，引擎直接拒掉。

```python
# 错：752×1336 → latent 94×167（奇数）→ PDIV
# 对：752×1328 → latent 94×166（全偶数），面积仍 0.999MP
step = 16
w = max(256, round(sqrt(px * r) / step) * step)
h = max(256, round(sqrt(px / r) / step) * step)
```

另外 QF int4 权重不能被普通 `LoraLoaderModelOnly` patch，必须走 `QuantFuncNativeLoRA` 的 in-place hot-swap；`_qf_lora_ok()` 读 safetensors 头探测格式，kohya/LyCORIS/DoRA 之类不兼容的直接摘掉，避免整单失败。`KREA2_NO_LORA=1` 可强制摘掉所有 LoRA 做隔离排查。

---

## 五、其它实测结论（省得后来人重踩）

- **H3 NestedTensor**：上游 `SaveLatent` 对 H3 的 `NestedTensor` 报 `'NestedTensor' object has no attribute 'contiguous'`。注入 `QFSaveLatent`/`QFLoadLatent` 直接 `torch.save` sampler 输出的原始对象绕开转换。`;latent` 后缀要去重，否则写出来是 `.latent.latent`。
- **T4 上的 `--force-fp16`**：sm75 遇到 bf16 权重会退回 fp32 manual cast（8.1 TFLOPS），强制 fp16 走 tensor core（65 TFLOPS）。实测 2080Ti 同架构 46.08s → 13.66s，是单卡上最大的一笔提速。
- **`--lowvram` + `expandable_segments`**：前者逼模型分层按需上卡，后者治「8 步跑完只占 300MiB 却分配不出 168MiB」的缓存碎片。
- **不要传 `--cuda-device`**：它把进程限定单卡，`torch.cuda.device_count()` 只剩 1，跨卡 VAE 的 device 列表里就没有 `cuda:1`。双实例改用进程级 `CUDA_VISIBLE_DEVICES`。
- **失败会污染整场会话**：一单在采样末尾炸掉后引擎仍占 11.88GB，下一单 4 秒就 `VRAM grow failed`。每单开头 `/free(pre)`、失败后 `/free(fail)` 是必需的。
- **Kaggle push 会被饿死**：`kaggle kernels push` 只建版本不启动，状态 `QUEUED → CANCEL_ACKNOWLEDGED` 是常态；网页 Run All 才是可靠的启动方式。

---

## 六、部署

### Kaggle 侧（一次性）

1. 建 **private** script kernel，Accelerator = **GPU T4 ×2**，Internet = On。
2. `kernel-metadata.json` 的 `id` 改成你自己的 kernel slug。
3. Add-ons → Secrets 加 4 条：

   | Secret | 说明 |
   |---|---|
   | `IB_BASE` | 中转站地址，不带末尾斜杠 |
   | `PC_TOKEN` | worker 令牌 |
   | `UI_KEY` | 站点 UI key |
   | `QF_API_KEY` | QuantFunc 引擎 API key |

4. 把 `main.py` 作为 kernel 代码上传，网页点 **Run All**。

> 代码本身可以 public——它不含任何凭据，4 条 secret 存在 Kaggle 里。

### 本机（可选，用于 push / 建测试单）

仓库不带的本机文件，放到 `main.py` 同目录：

- `bridge.env`：`IB_BASE` / `PC_TOKEN` / `UI_KEY`（`wake-kaggle.js` 和 `test-submit*.js` 读）
- `bridge.json`：同上 4 条，含 `QF_API_KEY`（`main.py` 本机调试时读）
- `r2v-frame.png`：视频测试用首帧图

也可以用环境变量 `BRIDGE_ENV` / `R2V_FRAME` 指向别处，不一定要放同目录。

```bash
node wake-kaggle.js push --slot b1 --force   # 推 kernel
node wake-kaggle.js status --slot b1         # 看状态
node wake-kaggle.js logs --slot b1           # 看日志
node test-submit-image.js                    # 建一张 krea2 图单
node test-submit.js                          # 建一条 H3 r2v 视频单
```

### 主要开关

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODE` | `both` | `auto` / `both` / `image` / `video` |
| `DUAL_GPU` | `1` | 两卡双实例 |
| `DUAL_MODE` | `auto` | 两套都有→split；只有一套→两卡都跑同一套 |
| `KREA2_DIT` | `qf` | `qf`(int4 r128) / `fp8`(DesireX) |
| `H3_DIT` | `qf` | `qf`(W4A4) / `int8` |
| `H3_TWO_STAGE` | `1` | 同卡「采样→引擎卸载→解码」 |
| `VAE_DEVICE` | 空 | 空=同卡解码；`cuda:1`=历史跨卡方案 |
| `IDLE_TIMEOUT_S` | `720` | 多少秒没活就收工 |

---

## 七、当前边界

- **插队功能未实现**。原始需求是「所有用户可自由调节下一个是哪个单子」，归属站点端（队列排序 + 前端按钮），worker 只按 `/agent/jobs` 返回顺序领单，不用改这里。
- **多 Kaggle 账号 4 GPU 动态调度未实现**。设想是 ≤2 单只起一个账号，排队 >3 单再拉第二个。
- `worker_loop()` 是单卡时代留下的死代码，v134 后所有路径都走 producer/consumer，保留仅作历史参考。
