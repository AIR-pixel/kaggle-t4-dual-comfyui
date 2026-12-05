#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InstaBox Bridge · Kaggle 云端渲染 worker（2×T4）

跑在 Kaggle script kernel 里，一次性批处理：
  起两个 ComfyUI（各占一张 T4）→ HF 直拉权重 → 连中转站领单
  → 多预设文生图（Krea2 int4/fp8、MOSS-Image、MIAOKA Anima）/ MiniMax-H3 参考图生视频 → 回传成品
  → 队列连续空 N 轮主动退出，让 commit run 正常 COMPLETE。

不需要公网入站、不需要隧道。所有请求都是本端主动发起的出站 HTTPS。

Kaggle 侧需要：
  1. Settings → Accelerator = GPU T4 x2、Internet = On（metadata 里已写死）
  2. Add-ons → Secrets 加 4 条：IB_BASE（不带末尾斜杠）、PC_TOKEN、UI_KEY、QF_API_KEY
  3. 权重从 HuggingFace 直拉到 /kaggle/working（Kaggle↔HF 内网 ~150MB/s），
     不挂 Dataset——实测 35GB Dataset 挂载要 40 分钟以上。
  4. kernel 可以是 public：代码里没有任何凭据。

本机用 wake-kaggle.js push 触发；凭据走环境变量或本机 bridge.json（不进 git）。

运行开关（全是环境变量，不设就走默认）：
  MODE=both             auto(按队列决定) | both(默认,两套都装) | image | video
  DUAL_GPU=1            起两个 ComfyUI（GPU0 / GPU1），各自 CUDA_VISIBLE_DEVICES 隔离。
  DUAL_MODE=auto        auto(默认:两套都有→split,只有一套→两卡都跑同一套)
                        | split(GPU0 视频 / GPU1 图像) | video | image
  IMAGE_PRESET         默认生图预设；可选 krea2-t2i-int4 / krea2-t2i-fp8 /
                       moss-image-int4 / anima-realskin / anima-harem
  MODEL_SWITCH_ON_DEMAND=1  槽位空闲时按下一单预设自动换模型（含视频↔图像）
  KREA2_DIT=qf          兼容旧开关：qf 用 int4，fp8 用原版
  KREA2_NO_LORA=0       设为 1 摘掉图像 LoRA，用于隔离排查
  H3_DIT=qf             视频 DiT：qf(默认,QuantFunc W4A4) | int8
  H3_TE=int4            视频编码器：int4(默认,12.39GiB,原生 CLIPLoader) | gguf(19.5GiB)
  H3_TWO_STAGE=1        视频走「同卡采样 → 引擎级卸载 → 同卡解码」。默认开。
  VAE_DEVICE=''         留空 = 同卡解码；cuda:1 = 历史跨卡方案（需 DUAL_GPU=0）
  MAX_VIDEO_FRAMES=192  视频帧数安全上限。8 秒 = 192 帧。
  PORT_B=8189           双实例时第二个 ComfyUI 的端口。
  CLIP_DEVICE=cpu       只有图像档的 CLIPLoader 认这个；视频档用 H3_TE_DEVICE。
"""

import glob
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

# Kaggle 镜像一般自带 requests；万一没有，先装再导入（这行在 pip 装 ComfyUI 依赖之前执行）
try:
    import requests
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'requests'], check=True)
    import requests

T0 = time.time()
# 2026-12-03 阶段 0：默认行为已从"跨卡 VAE 单实例"改成"同卡两阶段"，
# 旧标签 v124-crossgpu-final 不再准确，改成能反映这次改动的名字。
# 这只是日志里的人类可读标签，不是 Kaggle 的 kernel 版本号——
# 后者由 Kaggle 在每次 push 时自动分配（v124 之后应该是 v125）。
CODE_VERSION = 'v137-scheduler-hardening'


def mark(msg):
    print('[%7.1fs] %s' % (time.time() - T0, msg), flush=True)


# ---------------------------------------------------------------- 配置

WORK_DIR = '/kaggle/working'
# 这版 Kaggle script kernel 没有 /kaggle/tmp，只有 20G 的 /kaggle/working。
# 模型走 /kaggle/input 的软链不占这块空间，装 ComfyUI + 输出完全够。
COMFY_DIR = WORK_DIR + '/ComfyUI'
MODEL_ROOT = COMFY_DIR + '/models'
PORT = 8188
PORT_B = int(os.environ.get('PORT_B', '8189'))
COMFY = 'http://127.0.0.1:%d' % PORT

# 双实例：Kaggle 给 2xT4，ComfyUI 单进程只吃一张卡。起两个实例各占一张卡，
# 吞吐翻倍且不牺牲画质。2026-12-04 同卡两阶段跑通后，跨卡 VAE 不再需要空着
# GPU1，双实例的限制解除——默认打开。
# 领单走 producer 单线程 + 本地队列分流，结构上不可能抢错单（见 producer_loop）。
DUAL_GPU = os.environ.get('DUAL_GPU', '1') == '1'
# 双实例怎么分工：
#   auto（默认） 按这次实际装好的模型决定：两套都有走 split；只有视频就两卡都跑视频；
#                只有图像就两卡都跑图。队列 0 图 5 视频是最常见的场景，别再让一张卡闲着。
#   split        强制 GPU0 视频 / GPU1 图像
#   video        两张卡都跑视频
#   image        两张卡都跑图像
DUAL_MODE = os.environ.get('DUAL_MODE', 'auto').lower()

# comfy() 是多实例的唯一出口：base url 按线程取，process() 一条都不用改。
_TLS = threading.local()

# /agent/jobs 连续空几轮就退出（每轮约 15-20s）。
#
# 2026-11-11 实测冷启动账单（kernel 日志）：
#   6.5s   torch/CUDA 就绪
#  74.6s   clone ComfyUI + pip 装依赖（68s）
#  152.6s  下完 Krea2 17.33 GB（78s）
#  348.0s  下完 H3 39.14 GB（195s）
#  393.1s  ComfyUI API 就绪，开始领单
# 也就是说每次重开会话都要重下 56.7 GB 权重 —— 因为 /tmp 和根分区都不跨 session，
# 而 /kaggle/working 只有 20G。
#
# 2026-12-05 air 要求把空闲收工压到 5 分钟，理由是「极致调度会浪费额度」：
# 配额按 GPU 秒扣（实测跑一条 3 分钟的片子扣 0.10h = 360 GPU 秒 = 时长 × 2 张卡），
# 一个 12 分钟的空转会话要烧 1440 GPU 秒 ≈ 0.4h，30h/周撑不住几个。
# 5 分钟把空转浪费砍到 1/3。代价是隔一会儿再用要重付 6.5 分钟冷启动 —— 这是
# air 权衡后的选择，不是笔误。
IDLE_ROUNDS = 20
# 看门狗：多少秒没有任何实质进展就收工。不能只数轮次——acquire 超时、请求异常、
# 非 200/204 这几条 continue 路径都不计入轮次，实测空转到 2 小时才被手动停。
IDLE_TIMEOUT_S = int(os.environ.get('IDLE_TIMEOUT_S', '300'))   # 5 分钟
# consumer 的兜底看门狗必须比 producer 长：它的作用是「producer 收工时哨兵被丢掉」
# 的保险，正常流程里 producer 一定先收工。设成一样长的话，一个 5 分钟没接到活的
# 槽位会自己退出，sem 永远不 release，2 个槽位就只剩 1 个。
CONSUMER_IDLE_S = max(IDLE_TIMEOUT_S * 3, 900)
MAX_RUNTIME_S = 90 * 60   # 兜底上限：3 小时太长了，空转一直在烧配额
# CPU 解码 124 帧的 3D VAE 会很慢（可能 20-40 分钟），给足时间
RENDER_TIMEOUT_S = int(os.environ.get('RENDER_TIMEOUT_S', '3600'))
# T4 16GB：把 4B 文本编码器放 CPU（Kaggle 有 ~29GB RAM），显存全留给 12.25GB 的 UNET。
# 原生 CLIPLoader 的 device 只认 "default" / "cpu"；想用 T4#1 得装 ComfyUI-MultiGPU
# 换成 CLIPLoaderMultiGPU，那是第二阶段的事。
CLIP_DEVICE = os.environ.get('CLIP_DEVICE', 'cpu')
# 默认不推预设，避免和本机 agent 的 presetsCache 互相覆盖。
# 中转站刚重启、网页显示「还没有预设」时，临时设成 1 再 push 一次即可。
PUBLISH_PRESETS = os.environ.get('PUBLISH_PRESETS', '1') == '1'

# 默认生图预设。网页上会同时发布下面 IMAGE_MODEL_SPECS 里的全部型号，
# 用户按预设 ID 选；槽位空闲时可按下一单预设换模型。
IMAGE_PRESET = os.environ.get('IMAGE_PRESET', 'krea2-t2i-int4')
MODEL_SWITCH_ON_DEMAND = os.environ.get('MODEL_SWITCH_ON_DEMAND', '1') == '1'

# 用户把文字留空时用的默认描述。预设的 system 会把这句话扩写成完整成稿，
# 所以它只要给出「处理素材、别改构图」这个意思就够。
DEFAULT_TEXT = '按这个预设的要求处理素材，保持素材原有的构图、主体与光线。'

# 模型来源：auto（先看 /kaggle/input，命中就只做软链）| hf（强制从 HuggingFace 直拉）。
# auto 是默认：/kaggle/input 里挂的是 ibpack-* 那几个打包 kernel 的输出（见下方注释），
# 命中就完全不用下载，冷启动从 6.5 分钟降到 1.5 分钟左右。
MODEL_SOURCE = os.environ.get('MODEL_SOURCE', 'hf')
# 根分区 overlay 实测有 967G 可用，模型放这里，别塞进只有 20G 的 /kaggle/working
HF_CACHE = '/tmp/hf_models'

# hsiq98/comfyui-krea2 实际挂载的 6 个权重（2026-11-28 真机验证可出清晰图，0 下载）。
COMMUNITY_DATASET = [
    ('dataset', 'diffusion_models/sickOllie_krea2_full_fp8.safetensors', 'diffusion_models'),
    ('dataset', 'text_encoders/Huihui-Qwen3-VL-4B-Instruct-abliterated-fp8_scaled.safetensors', 'text_encoders'),
    ('dataset', 'vae/qwen_image_vae.safetensors', 'vae'),
    ('dataset', 'loras/Verite_realism.safetensors', 'loras'),
    ('dataset', 'loras/isagirl.safetensors', 'loras'),
    ('dataset', 'loras/lenovo_krea2.safetensors', 'loras'),
]

# krea2 图像档 DiT：
#   qf  = QuantFunc W4A4 int4 r128（8.3GB）。T4(sm75) 没有 FP8 tensor core，
#         fp8 权重得反量化成 fp16 算，只省显存不省速度；int4 走原生 W4A4
#         tensor core，官方 4090 实测 denoise 3.13x / 端到端 2.6x，低显存卡
#         最高 11x，画质与 FP8/INT8 ConvRot 基本持平。默认走 qf。
#   fp8 = 原来的 BSSDesirexKrea2 fp8，留作画质对比回退。
KREA2_DIT = os.environ.get('KREA2_DIT', 'qf').lower()
HF_KREA2_QF = [
    ('QuantFunc/Krea-2-QuantFunc-4bit', 'krea2-turbo-quantfunc-int4-r128.safetensors', 'diffusion_models'),
    ('DreamFast/Qwen3-VL-4b-Heretic-ComfyUI', 'qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors', 'text_encoders'),
    ('wikeeyang/Krea2-Turbo-HD-V1', 'Krea2-HD-vae.safetensors', 'vae'),
    ('WarmBloodAban/krea2-photorealistic-style-collection', 'Krea2_DreamCos_Realism.safetensors', 'loras'),
]
HF_KREA2_FP8 = [
    ('RunningHubAI/rh-bss-desirex-krea2-unet', 'BSSDesirexKrea2_xStandalone_fp8.safetensors', 'diffusion_models'),
    ('DreamFast/Qwen3-VL-4b-Heretic-ComfyUI', 'qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors', 'text_encoders'),
    ('wikeeyang/Krea2-Turbo-HD-V1', 'Krea2-HD-vae.safetensors', 'vae'),
    ('WarmBloodAban/krea2-photorealistic-style-collection', 'Krea2_DreamCos_Realism.safetensors', 'loras'),
]

# 2026-12-04：HF 核查结论——没找到 QuantFunc 官方/引擎版 MOSS-Image。
# 能直接用的是 ComfyUI 原生 ConvRot W4A4（toxicdog 的 SFT DiT）+ Comfy-Org 官方 TE/VAE；
# 它不是 QuantFunc C++ 引擎，不能套 QFEngineUnload 那条显存路径。
HF_MOSS_INT4 = [
    ('toxicdog/MOSS-Image-SFT-INT4-ConvRot-ComfyUI',
     'diffusion_models/moss_image_sft_int4_convrot.safetensors', 'diffusion_models'),
    # T4 16GB 用 w4a8_gptq 文本编码器；int8 那份 9.75GB，跟 DiT/VAE 同驻太紧。
    ('Comfy-Org/MOSS-Image', 'text_encoders/qwen3.5_9b_w4a8_gptq.safetensors', 'text_encoders'),
    ('Comfy-Org/MOSS-Image', 'vae/flux2-vae.safetensors', 'vae'),
]

# MIAOKA Anima：HF 上确实有人传了。Harem 用公开模型仓库；RealSkin 在 HF bucket 的
# Stable-diffusion 分支里，靠 hf_fetch 的第 4 段 extra 参数带 revision。
HF_ANIMA_HAREM = [
    ('0x00cxcxer/anima-main-workflow',
     'models/diffusion_models/miaomiaoHarem_anima12.safetensors', 'diffusion_models'),
    ('circlestone-labs/Anima', 'split_files/text_encoders/qwen_3_06b_base.safetensors', 'text_encoders'),
    ('circlestone-labs/Anima', 'split_files/vae/qwen_image_vae.safetensors', 'vae'),
]
HF_ANIMA_REALSKIN = [
    ('ACCC1380/molab-checkpoints', 'miaomiaoRealskin_anima13.safetensors',
     'diffusion_models', {'revision': 'Stable-diffusion'}),
    ('circlestone-labs/Anima', 'split_files/text_encoders/qwen_3_06b_base.safetensors', 'text_encoders'),
    ('circlestone-labs/Anima', 'split_files/vae/qwen_image_vae.safetensors', 'vae'),
]

# 生图型号表：id 就是网页预设 id，也是用户看到的型号。
# family 决定工作流补丁；loader=qf 才走 QuantFunc 原生节点。
IMAGE_MODEL_SPECS = {
    'krea2-t2i-int4': {
        'name': 'Krea2 Turbo',
        'note': '8 步 · 最快',
        'hf': HF_KREA2_QF, 'family': 'krea2', 'loader': 'qf',
        'template': 'krea2_t2i.api.json', 'steps': 8, 'cfg': 1,
        'sampler': 'res_multistep', 'scheduler': 'simple',
    },
    'krea2-t2i-fp8': {
        'name': 'Krea2 DesireX',
        'note': '原版 FP8 · 8 步',
        'hf': HF_KREA2_FP8, 'family': 'krea2', 'loader': 'unet',
        'template': 'krea2_t2i.api.json', 'steps': 8, 'cfg': 1,
        'sampler': 'euler', 'scheduler': 'beta',
    },
    'moss-image-int4': {
        'name': 'MOSS-Image',
        'note': '50 步 · 细节更足',
        'hf': HF_MOSS_INT4, 'family': 'moss', 'loader': 'unet',
        'template': 'krea2_t2i.api.json', 'steps': 50, 'cfg': 3,
        'sampler': 'euler', 'scheduler': 'sgm_uniform', 'clip_type': 'moss_image',
    },
    'anima-realskin': {
        'name': 'Anima RealSkin',
        'note': '30 步 · 写实',
        'hf': HF_ANIMA_REALSKIN, 'family': 'anima', 'loader': 'unet',
        'template': 'krea2_t2i.api.json', 'steps': 30, 'cfg': 4.5,
        'sampler': 'euler', 'scheduler': 'normal',
        'clip_type': os.environ.get('ANIMA_CLIP_TYPE', 'stable_diffusion'),
    },
    'anima-harem': {
        'name': 'Anima Harem',
        'note': '30 步 · 二次元',
        'hf': HF_ANIMA_HAREM, 'family': 'anima', 'loader': 'unet',
        'template': 'krea2_t2i.api.json', 'steps': 30, 'cfg': 4.5,
        'sampler': 'euler', 'scheduler': 'normal',
        'clip_type': os.environ.get('ANIMA_CLIP_TYPE', 'stable_diffusion'),
    },
}
IMAGE_PRESET_ALIASES = {'krea2-t2i': 'krea2-t2i-int4'}
IMAGE_PRESET_IDS = set(IMAGE_MODEL_SPECS)


def canon_image_pid(pid):
    """旧预设 id 归一到具体型号，避免老单继续走死路。"""
    pid = IMAGE_PRESET_ALIASES.get(pid, pid)
    return pid if pid in IMAGE_MODEL_SPECS else IMAGE_PRESET


def is_image_pid(pid):
    return pid in IMAGE_MODEL_SPECS or pid in IMAGE_PRESET_ALIASES


def kind_for_pid(pid):
    return 'image' if is_image_pid(pid) else 'video'


# 旧 KREA2_DIT 开关保留：只决定默认型号，不再决定能不能接别的型号。
# （原来的条件是 `IMAGE_PRESET not in IMAGE_MODEL_SPECS`，默认型号就是 int4，
#   恒为 False —— 文档里承诺的「KREA2_DIT=fp8 回退原版」其实从来没生效过。）
if KREA2_DIT == 'fp8':
    IMAGE_PRESET = 'krea2-t2i-fp8'
IMAGE_PRESET = canon_image_pid(IMAGE_PRESET)
# 视频链第二轮：官方 repo 里 ref2va 的 int8_convrot / nvfp4 / VAE 全都有
HF_H3_REF2VA = [
    ('Comfy-Org/MiniMax-H3', 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    # 用回标准的 video_vae：解码前会强制卸载 DiT，14.56GiB 全给它，2.62GB 绰绰有余。
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_fp16.safetensors', 'vae'),
    # Kijai 的轻量视频 VAE：1.04 GB，解码快 1.3-2 倍，先用它把链路跑通
    ('Kijai/MiniMax-H3-experimental', 'minimax_h3_lightvae_lite_vae_int8_convrot.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
]

# ── 视频档：T4 可行组合（社区实测路线 2026-11-10）────────────────────
# int8_convrot 主模型 + nvfp4 文本编码器（不需要 Blackwell，装不下就放 CPU）+ 4 步 turbo LoRA
# 一个 kernel 同时服务两个档位，按 presetId 分流。
# MODE=image / video 可临时只开一档（省下载），默认 both。
# 2026-12-04：图+视频双实例验证期强制两套都装，DUAL_MODE=auto 才会走 split
# （GPU0 视频 / GPU1 图像）。否则 auto 按队列只装一套，双实例退化成单卡。
MODE = os.environ.get('MODE', 'both').lower()
ENABLE_IMAGE = MODE in ('both', 'image')
ENABLE_VIDEO = MODE in ('both', 'video')
VIDEO_PRESET = 'h3-r2v-v2'
HF_H3_I2V = [
    ('Comfy-Org/MiniMax-H3', 'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_fp16.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors', 'loras'),
]
# ── 视频档权重清单 ────────────────────────────────────────────────
# DiT 走官方 pruned_int8_convrot（19.5GiB）。
# 2026-12-02 实测回退：换过 w6a8（14.9GiB）反而更慢——sm75 上 w6a8 走的是
# 「解包 6bit → fp32 算」，680 s/it；而 int8_convrot 走原生 int8 tensor core
# （int8_tensorwise，130 TOPS），203 s/it。**量化路径原生与否比体积更重要**。
# 19.5GiB 装不进 15GB 会 offload，但 offload 的代价远小于丢掉 int8 加速。
# 注：unsloth 的 H3 GGUF 缺 general.architecture 元数据，ComfyUI-GGUF 的
# detect_arch 会直接报 "Unknown model architecture!"，所以 DiT 用不了 GGUF。
#
# 编码器两条路，用 H3_TE 切：
#   int4（默认）：Merserk 的 INT4 ConvRot，12.39GiB，原生 CLIPLoader(type=minimax)。
#       比 GGUF 那套省 7.1GiB；12.39 < 16GB，编码阶段不再溢出显存。视觉投影
#       已经打包在同一文件里，不需要 mmproj 侧车。它是 Comfy-Org int8_convrot
#       的进一步量化（28.14GB -> 13.30GB），同一 convrot 家族、同一套 comfy_kitchen
#       内核，属于官方兼容的 drop-in。
#       代价：视觉 mlp.fc2 那 27 层用 nvfp4（K=4304 不能被 64 整除），T4 上 emulated，
#       只在参考图视觉编码时走一次。
#   gguf：joeygambino Q4_K_M + mmproj，19.5GiB，走 H3ClipLoaderAny。
#       这是原来跑通的老路，int4 出问题时 H3_TE=gguf 一行回退。
H3_TE_MODE = os.environ.get('H3_TE', 'int4').lower()
# 编码器放哪：default=GPU（12.39GiB 装得下，编码快）/ cpu=完全不占显存
H3_TE_DEVICE = os.environ.get('H3_TE_DEVICE', 'default')

# ── QuantFunc 4bit（2026-12-02 接入）────────────────────────────────
# W4A4（权重+激活都 INT4），SVDQuant r128 / group 64，12.4GB。
# 官方硬件清单明确包含 compute capability 7.5（T4），引擎按 SM 架构单独下发；
# README 的 "SM75 performance: faster inference on Turing GPUs" 就是为这个。
# 4090 上单步 3.2s vs int8_convrot 8.5s（2.66x）。T4 有 260 TOPS INT4，
# 而 int8_convrot 走 fp32 manual cast，这才是 203→26 分钟那段的根因。
#
# 权重已融合 8 步加速 LoRA，不需要再挂 minimax_h3_ref2v_turbo_4step。
# API key 不能写进 workflow：明文会被拒，只认本进程签发的 qfk: 引用。
# Kaggle 读不到自定义环境变量，所以落到 plugins 的 bin/linux/config.json。
H3_DIT = os.environ.get('H3_DIT', 'qf').lower()      # qf（QuantFunc W4A4）| int8（回退）
# 两阶段（采样/解码拆开提交）——这是原始方案，尚未真正验证完。
# 2026-12-04 只证伪了「ComfyUI /free」这条路：采样段能跑完，阶段边界
# POST /free 返回 200 后显存 14241 -> 14241（释放 0 MB）。查 ComfyUI 源码
# 找到原因：执行期 clone 的卸载走 model.detach(unpatch_all=False)，
# 而 QFModelPatcher 只在 unpatch_all=True 时才调引擎 unload_vram()；
# unload_all_models() 未必碰得到持有引擎的那个 patcher。
# 所以 v129 改成在 ComfyUI 进程内直接调 QF 引擎的 unload_vram()，
# 这才是原方案缺的那一环，不能凭 /free 失败就说整条路不成立。
H3_TWO_STAGE = os.environ.get('H3_TWO_STAGE', '1') == '1'
# 跨卡 VAE：VAE 放 GPU1，采样时 DiT 独占 GPU0（历史跑通配置，5.8 分钟/条）。
# 留空 = 同卡模式。v129 验的就是原始方案：同卡采样 → 引擎级卸载 → 同卡解码。
# 解码阶段 DiT 已还回显存，fp16 VAE 5.21GB 装得下，不需要 lightVAE。
VAE_DEVICE = os.environ.get('VAE_DEVICE', '').strip()
_BOOT = {}


def _bootstrap():
    """一次性引导：站点推代码时在文件头塞了 IB_BOOTSTRAP_URL / IB_BOOTSTRAP_TOKEN，
    拿这个令牌回站点换四个凭据。

    这是 Kaggle Secrets 的替代方案 —— 那个面板在 script kernel 上很难找，每加一个
    号池账号都要手工配一遍。令牌是 256 位随机、单次有效、60 分钟过期，用完即废，
    所以留在 Kaggle 的版本历史里也没有价值。

    只在前三条路径（环境变量 / Kaggle Secrets / bridge.json）都没命中时才走到这里。
    """
    if _BOOT:
        return _BOOT
    url = (os.environ.get('IB_BOOTSTRAP_URL') or '').strip()
    tok = (os.environ.get('IB_BOOTSTRAP_TOKEN') or '').strip()
    if not url or not tok:
        return _BOOT
    try:
        import urllib.request
        req = urllib.request.Request(
            url, data=b'{}', method='POST',
            headers={'Content-Type': 'application/json',
                     'x-bootstrap-token': tok,
                     'User-Agent': 'instabox-worker/1.0'})
        with urllib.request.urlopen(req, timeout=30) as r:
            j = json.loads(r.read().decode('utf-8'))
        if isinstance(j, dict):
            for k in ('IB_BASE', 'PC_TOKEN', 'UI_KEY', 'QF_API_KEY'):
                v = j.get(k)
                if v:
                    _BOOT[k] = str(v).strip()
        mark('引导成功，拿到：%s' % (','.join(sorted(_BOOT)) or '（空）'))
    except Exception as e:
        mark('引导失败：%s' % e)
    return _BOOT


def secret(name):
    """读凭据，优先级：环境变量 → Kaggle Secrets → 同目录 bridge.json（本地兜底）
    → 站点一次性引导（IB_BOOTSTRAP_URL / IB_BOOTSTRAP_TOKEN）。

    公开仓库不含任何 token。Kaggle script kernel 只上传 code_file，附属文件带不上去，
    所以老路子是在 Kaggle 网页 Add-ons → Secrets 配 4 条：
      IB_BASE / PC_TOKEN / UI_KEY / QF_API_KEY
    现在站点推代码时会自动注入一次性令牌（见 _bootstrap），不用再手工配。
    本机调试把同样 4 条写进同目录 bridge.json（已在 .gitignore）。
    """
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        from kaggle_secrets import UserSecretsClient
        v = UserSecretsClient().get_secret(name)
        if v:
            return v.strip()
    except Exception:
        pass
    try:
        cands = [Path(__file__).with_name('bridge.json')]
    except NameError:          # notebook 执行时没有 __file__
        cands = []
    cands += [Path(p) for p in glob.glob('/kaggle/input/**/bridge.json', recursive=True)]
    for p in cands:
        try:
            v = (json.loads(p.read_text(encoding='utf-8')) or {}).get(name)
            if v:
                return str(v).strip()
        except Exception:
            pass
    return _bootstrap().get(name, '')


QF_REPO = 'QuantFunc/Minimax-H3-Quantfunc-4bit'
QF_FILE = 'minimax_h3_ref2va_8steps_quantfunc_int4_r128.safetensors'
QF_API_KEY = secret('QF_API_KEY')
QF_SERVER = 'https://service.quantfunc.com'


def video_dit():
    """返回 (repo, 文件名, 子目录)。"""
    if H3_DIT == 'qf':
        return (QF_REPO, QF_FILE, 'diffusion_models')
    return ('Comfy-Org/MiniMax-H3',
            'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            'diffusion_models')


_BASE_VIDEO = [
    video_dit(),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_fp16.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
    # v128 试过的 lightVAE 已移除：用户早就验证过它不可行，v129 回到原始方案
    # （fp16 VAE + 阶段边界引擎级卸载），不再拿小 VAE 烧 Kaggle 配额。
]
# 老的 4 步 turbo LoRA 只在 int8 路径下需要；QuantFunc 权重已融合 LoRA
if H3_DIT != 'qf':
    _BASE_VIDEO.append(
        ('Comfy-Org/MiniMax-H3',
         'loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors', 'loras'))

_TE_INT4 = [
    ('Merserk/MiniMax-H3-Image-Text-Encoder-INT4-ConvRot',
     'qwen3vl_32b_minimax_h3_int4_convrot.safetensors', 'text_encoders'),
]
_TE_GGUF = [
    # unsloth 的 qwen3vl GGUF 没有 mmproj，原生 CLIPLoaderGGUF 不认 qwen3vl，
    # 实测报 "This gguf file is incompatible with llama.cpp"。
    ('joeygambino/MiniMax-H3-encoder-GGUF', 'MiniMax-H3-encoder-Q4_K_M.gguf', 'text_encoders'),
    ('joeygambino/MiniMax-H3-encoder-GGUF', 'MiniMax-H3-encoder-mmproj-F16.gguf', 'text_encoders'),
]


def video_dataset():
    """按 H3_TE 返回视频档要拉的文件清单。"""
    return _BASE_VIDEO + (_TE_GGUF if H3_TE_MODE == 'gguf' else _TE_INT4)


# 兼容老引用点
GGUF_H3_DATASET = video_dataset()
# 只用 ComfyUI 核心节点（图从 air 本机 r2v 模板改造：换 i2v 节点、去 KJNodes 与 Sage）
H3_I2V_FALLBACK = r'''{
 "92": {
  "class_type": "SaveVideo",
  "inputs": {
   "video": [
    "130",
    0
   ],
   "filename_prefix": "video/MiniMax_H3",
   "format": "auto"
  },
  "_meta": {
   "title": "SaveVideo"
  }
 },
 "119": {
  "class_type": "VAELoader",
  "inputs": {
   "vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"
  },
  "_meta": {
   "title": "VAELoader"
  }
 },
 "120": {
  "class_type": "VAELoader",
  "inputs": {
   "vae_name": "minimax_h3_audio_vae_fp32.safetensors"
  },
  "_meta": {
   "title": "VAELoader"
  }
 },
 "121": {
  "class_type": "VAEDecodeAudio",
  "inputs": {
   "samples": [
    "125",
    0
   ],
   "vae": [
    "120",
    0
   ]
  },
  "_meta": {
   "title": "VAEDecodeAudio"
  }
 },
 "122": {
  "class_type": "VAEDecode",
  "inputs": {
   "samples": [
    "125",
    0
   ],
   "vae": [
    "119",
    0
   ]
  },
  "_meta": {
   "title": "VAEDecode"
  }
 },
 "123": {
  "class_type": "KSamplerSelect",
  "inputs": {
   "sampler_name": "res_multistep"
  },
  "_meta": {
   "title": "KSamplerSelect"
  }
 },
 "124": {
  "class_type": "BasicScheduler",
  "inputs": {
   "model": [
    "151",
    0
   ],
   "scheduler": "simple",
   "steps": 8,
   "denoise": 1
  },
  "_meta": {
   "title": "BasicScheduler"
  }
 },
 "125": {
  "class_type": "SamplerCustomAdvanced",
  "inputs": {
   "noise": [
    "129",
    0
   ],
   "guider": [
    "126",
    0
   ],
   "sampler": [
    "123",
    0
   ],
   "sigmas": [
    "124",
    0
   ],
   "latent_image": [
    "136",
    1
   ]
  },
  "_meta": {
   "title": "SamplerCustomAdvanced"
  }
 },
 "126": {
  "class_type": "BasicGuider",
  "inputs": {
   "model": [
    "151",
    0
   ],
   "conditioning": [
    "136",
    0
   ]
  },
  "_meta": {
   "title": "BasicGuider"
  }
 },
 "127": {
  "class_type": "UNETLoader",
  "inputs": {
   "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
   "weight_dtype": "default"
  },
  "_meta": {
   "title": "UNETLoader"
  }
 },
 "128": {
  "class_type": "H3ClipLoaderAny",
  "inputs": {
   "clip_name": "MiniMax-H3-encoder-Q4_K_M.gguf",
   "type": "minimax",
   "mmproj_name": "MiniMax-H3-encoder-mmproj-F16.gguf"
  },
  "_meta": {
   "title": "H3 CLIP Loader (GGUF + mmproj)"
  }
 },
 "129": {
  "class_type": "RandomNoise",
  "inputs": {
   "noise_seed": 392389168017541
  },
  "_meta": {
   "title": "RandomNoise"
  }
 },
 "130": {
  "class_type": "CreateVideo",
  "inputs": {
   "images": [
    "122",
    0
   ],
   "audio": [
    "121",
    0
   ],
   "fps": 24,
   "bit_depth": 8,
   "color_space": "sRGB",
   "codec": "none"
  },
  "_meta": {
   "title": "CreateVideo"
  }
 },
 "136": {
  "class_type": "MiniMaxH3ImageToVideo",
  "inputs": {
   "clip": [
    "128",
    0
   ],
   "vae": [
    "119",
    0
   ],
   "prompt": "",
   "width": 480,
   "height": 864,
   "length": 124,
   "first_frame": [
    "150",
    0
   ]
  }
 },
 "148": {
  "class_type": "LoraLoaderModelOnly",
  "inputs": {
   "model": [
    "127",
    0
   ],
   "lora_name": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
   "strength_model": 1
  },
  "_meta": {
   "title": "LoraLoaderModelOnly"
  }
 },
 "150": {
  "class_type": "LoadImage",
  "inputs": {
   "image": "first_frame.png"
  }
 },
 "151": {
  "class_type": "MiniMaxH3SigmaShift",
  "inputs": {
   "model": [
    "148",
    0
   ],
   "shift_video": 6,
   "shift_audio": 3
  }
 }
}'''

# r2v 精简模板：核心 ReferenceToVideo + ref_image_0 参考图；
# 无 SageAttention/TESpeed/PreviewOverride/VHS，T4 原生可跑。
H3_R2V_FALLBACK = r'''{
 "92": {
  "class_type": "SaveVideo",
  "inputs": {
   "video": [
    "130",
    0
   ],
   "filename_prefix": "video/MiniMax_H3",
   "format": "auto"
  },
  "_meta": {
   "title": "SaveVideo"
  }
 },
 "119": {
  "class_type": "VAELoader",
  "inputs": {
   "vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"
  },
  "_meta": {
   "title": "VAELoader"
  }
 },
 "120": {
  "class_type": "VAELoader",
  "inputs": {
   "vae_name": "minimax_h3_audio_vae_fp32.safetensors"
  },
  "_meta": {
   "title": "VAELoader"
  }
 },
 "121": {
  "class_type": "VAEDecodeAudio",
  "inputs": {
   "samples": [
    "125",
    0
   ],
   "vae": [
    "120",
    0
   ]
  },
  "_meta": {
   "title": "VAEDecodeAudio"
  }
 },
 "122": {
  "class_type": "VAEDecode",
  "inputs": {
   "samples": [
    "125",
    0
   ],
   "vae": [
    "119",
    0
   ]
  },
  "_meta": {
   "title": "VAEDecode"
  }
 },
 "123": {
  "class_type": "KSamplerSelect",
  "inputs": {
   "sampler_name": "res_multistep"
  },
  "_meta": {
   "title": "KSamplerSelect"
  }
 },
 "124": {
  "class_type": "BasicScheduler",
  "inputs": {
   "model": [
    "148",
    0
   ],
   "scheduler": "simple",
   "steps": 8,
   "denoise": 1
  },
  "_meta": {
   "title": "BasicScheduler"
  }
 },
 "125": {
  "class_type": "SamplerCustomAdvanced",
  "inputs": {
   "noise": [
    "129",
    0
   ],
   "guider": [
    "126",
    0
   ],
   "sampler": [
    "123",
    0
   ],
   "sigmas": [
    "124",
    0
   ],
   "latent_image": [
    "136",
    1
   ]
  },
  "_meta": {
   "title": "SamplerCustomAdvanced"
  }
 },
 "126": {
  "class_type": "BasicGuider",
  "inputs": {
   "model": [
    "148",
    0
   ],
   "conditioning": [
    "136",
    0
   ]
  },
  "_meta": {
   "title": "BasicGuider"
  }
 },
 "127": {
  "class_type": "UNETLoader",
  "inputs": {
   "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
   "weight_dtype": "default"
  },
  "_meta": {
   "title": "UNETLoader"
  }
 },
 "128": {
  "class_type": "H3ClipLoaderAny",
  "inputs": {
   "clip_name": "MiniMax-H3-encoder-Q4_K_M.gguf",
   "type": "minimax",
   "mmproj_name": "MiniMax-H3-encoder-mmproj-F16.gguf"
  },
  "_meta": {
   "title": "H3 CLIP Loader (GGUF + mmproj)"
  }
 },
 "129": {
  "class_type": "RandomNoise",
  "inputs": {
   "noise_seed": 392389168017541
  },
  "_meta": {
   "title": "RandomNoise"
  }
 },
 "130": {
  "class_type": "CreateVideo",
  "inputs": {
   "images": [
    "122",
    0
   ],
   "audio": [
    "121",
    0
   ],
   "fps": 24,
   "bit_depth": 8,
   "color_space": "sRGB",
   "codec": "none"
  },
  "_meta": {
   "title": "CreateVideo"
  }
 },
 "136": {
  "class_type": "MiniMaxH3ReferenceToVideo",
  "inputs": {
   "clip": [
    "128",
    0
   ],
   "vae": [
    "119",
    0
   ],
   "prompt": "",
   "width": 480,
   "height": 864,
   "length": 124,
   "ref_image_size": "match",
   "ref_images.ref_image_0": [
    "150",
    0
   ]
  }
 },
 "150": {
  "class_type": "LoadImage",
  "inputs": {
   "image": "first_frame.png"
  }
 },
 "148": {
  "class_type": "LoraLoaderModelOnly",
  "inputs": {
   "model": [
    "127",
    0
   ],
   "lora_name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
   "strength_model": 1
  },
  "_meta": {
   "title": "LoraLoaderModelOnly"
  }
 }
}'''


VIDEO_SYSTEM = r'''你是 MiniMax H3 参考图生视频（Ref2VA）提示词工程师。用户给一句画面描述和一张参考图，你把它写成一条可直接送进 H3 的提示词。

【输出格式：严格遵守】
三行固定标签，各占一行，顺序不变；不加 Markdown、不加编号、不加代码块、不加任何解释：
integrated_multimodal_description:
overall_soundscape:
non_diegetic_music:

【内容规则】
- integrated_multimodal_description 用英文写：先主体与动作，再场景与光线，最后机位运动（推近/拉远/横移/环绕，写明速度，如 slowly pushes in）。首帧图是 <Picture 1>，正文要指代它负责什么（外观、构图、起始姿态）。
- 时长、帧数、分辨率、比例一律不写进正文——这些由 API 参数决定。
- 画面里可见的文字（招牌、标签、屏幕）用英文双引号原样引用，不翻译。
- overall_soundscape：画内音（环境声、动作物理音、非语言人声）。只有确实没有声音时才单独写 None.；有内容时绝不要在后面追加 None.
- non_diegetic_music：画外配乐，只写器乐、速度、节奏、力度，不写抽象情绪词。只有确实没有配乐时才单独写 None.；有内容时绝不要追加 None.
- 全文不要出现「8 秒」「1080p」「16:9」这类技术参数。'''

# 文生图档的提示词工程师（krea2-t2i 等）。保证不管哪个 worker 接单，
# 提示词都过云端 OpenRouter，不会把用户原话直接送进 ComfyUI。
IMAGE_SYSTEM = r'''你是 Krea 2 文生图提示词工程师。用户给一句画面想法，你把它写成一条可直接送进 Krea 2 的英文提示词。

- 只输出提示词正文，一整段，不要解释、不要标题、不要 Markdown、不要编号。
- 顺序：主体与细节 -> 场景与背景 -> 光线与氛围 -> 构图与镜头 -> 画质与风格。
- 用具体可画的名词和短语，不写抽象情绪词，不堆砌 8k / masterpiece 这类套话。
- 不写比例、分辨率、步数、时长等技术参数，这些由工作流决定。
- 用户原文里的专有名词、品牌、画面中可见的文字保持原样。'''

WANT = {
    'BSSDesirexKrea2_amateurSoft.safetensors': 'diffusion_models',
    'Krea2_DreamCos_Realism-MJ.safetensors': 'loras',
    'Krea_2_in_real_krea2_3320272_epoch_20.safetensors': 'loras',
    'qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors': 'text_encoders',
    'Krea2-HD-vae.safetensors': 'vae',
}

def make_image_preset(pid):
    spec = IMAGE_MODEL_SPECS[pid]
    return {
        'id': pid,
        'worker': 'cloud',
        'name': spec['name'],
        'kind': 'image',
        'needs': 'none',
        'note': spec['note'],
        'aspect': '3:4 (Portrait Standard)',
        'aspects': ['1:1 (Square)', '2:3 (Portrait Photo)',
                    '3:4 (Portrait Standard)', '4:3 (Standard)',
                    '16:9 (Widescreen)', '9:16 (Portrait Widescreen)'],
        'megapixels': [1, 1.5, 2, 2.5],
        'system': IMAGE_SYSTEM,
    }


IMAGE_PRESET_OBJS = [make_image_preset(pid) for pid in IMAGE_MODEL_SPECS]

VIDEO_PRESET_OBJ = {
    'id': VIDEO_PRESET,
    'worker': 'cloud',
    'name': 'MiniMax H3',
    'kind': 'video',
    'needs': 'image',
    'note': '参考图驱动 · 8 步',
    'aspect': '9:16 (Portrait Widescreen)',
    'aspects': ['9:16 (Portrait Widescreen)', '16:9 (Widescreen)', '1:1 (Square)'],
    'megapixels': [0.4, 0.6],
    # 用户要多久就给多久：4 步 turbo 下 5 秒约 13.5 分钟，8 秒约 21 分钟，
    # 都在 2400s 超时内。别用砍时长的方式「加速」。
    'seconds': [3, 5, 8],
    'system': VIDEO_SYSTEM,
}
PRESETS = []
if ENABLE_IMAGE:
    PRESETS.extend(IMAGE_PRESET_OBJS)
if ENABLE_VIDEO:
    PRESETS.append(VIDEO_PRESET_OBJ)

# 领单时声明自己能接哪些预设，服务端按这个过滤，
# 免得把「人物微动」这类本机专属单抢过来又判失败。
CAPS = ','.join(p['id'] for p in PRESETS)
CAPS_IDS = set(p['id'] for p in PRESETS)

# 「我真会渲染的预设」和「我对外声明能接的预设」必须分开。
#
# refresh_caps() 会把 CAPS_IDS 换成站点上全部 worker != 'local' 的预设（那是为了
# 让槽位空下来时能接任意型号的单），但路由不能拿它当依据：任何第三方 cloud 预设
# 都会满足 `pid in CAPS_IDS`，于是被套上 H3 ref2va 模板出片 —— 用错模型、静默
# 出一段没人要的片子。路由一律看 OWN_PRESET_IDS。
OWN_PRESET_IDS = set(p['id'] for p in PRESETS) | set(IMAGE_PRESET_ALIASES)
# CAPS_IDS 会被 refresh_caps() 原地改，producer 线程同时在 sorted() 它；
# 两边都走这把锁，否则会撞上「Set changed size during iteration」。
CAPS_LOCK = threading.Lock()

# 这次会话到底装了哪一套权重。auto 模式按队列决定，只装一套时另一套的单子
# 既不该领（能力集要排除），也不该硬跑（模板里的模型根本没链接）。
IMAGE_READY = False
VIDEO_READY = False

# v136：槽位状态是运行时换模型的依据。producer 只关心「哪张卡现在空着」，
# consumer 拿到单后再决定要不要把这张卡切到另一个模型。
SLOT_STATE = {}

# 各预设的 system 是 R2V 写法（<Video 1> 等），云端跑的是首帧 FL2VA，
# 追加这段让 LLM 把提示词适配到只有一张首帧图的场景。
I2V_ADAPT = '''

【当前运行环境：参考图生视频 Ref2VA】
- 只提供一张参考图 <Picture 1>，没有 <Video 1>、没有多张参考图、没有参考音频。
- 原文中出现的 <Video 1> 一律按 <Picture 1> 理解；正文不要输出 <Video 1> 标签。
- 三段固定标签 integrated_multimodal_description / overall_soundscape / non_diegetic_music 仍各占一行。
- 参考图决定主体外观与构图；动作描述从参考图起步，不写依赖参考视频才能确定的镜头切换。'''


def caps_query(caps):
    """把能力集拼成 /agent/jobs?caps= 的值。

    refresh_caps() 会原地改 CAPS_IDS，producer 线程同时在 sorted() 它 —— 不加锁会
    撞上「Set changed size during iteration」（原来被 except 吞掉，只是多睡 3 秒，
    但那一轮的单就白丢了）。
    """
    with CAPS_LOCK:
        return ','.join(sorted(caps))


def refresh_caps():
    """从站点拉全量预设，只报「这一刻真的装好了」的那些。

    能力集是要报给站点做派单过滤的：只装了视频权重却报上出图能力，
    站点会把出图单派过来，然后必然失败。所以按 IMAGE_READY / VIDEO_READY 过滤。

    2026-12-04 v134：改成原地改 CAPS_IDS，不再整体替换 set 对象。
    producer_loop 拿到的是这个 set 的引用，分阶段启动时图像卡先 ready 会
    调用本函数；如果整体替换，producer 手里的旧引用永远看不到新能力集。
    """
    global CAPS
    base = set(CAPS_IDS)
    try:
        r = ib('GET', '/api/presets', headers={'x-ui-key': UI_KEY}, timeout=20)
        if r.ok:
            ids = [x.get('id') for x in ((r.json() or {}).get('list') or [])
                   if x.get('id') and x.get('worker', 'cloud') != 'local']
            if ids:
                base = set(ids)
    except Exception as e:
        mark('读预设能力集失败，用本地默认：%s' % e)

    # v136：开了按需换模型后，能力集代表「这张卡空下来就能接」，
    # 不代表这一刻权重已经驻留。否则两个槽位都是视频时，后面的生图单永远进不来。
    if not MODEL_SWITCH_ON_DEMAND:
        if not IMAGE_READY:
            base = {i for i in base if i not in IMAGE_PRESET_IDS}
        if not VIDEO_READY:
            base = {i for i in base if i in IMAGE_PRESET_IDS}
    # 只声明自己真会渲染的预设。
    #
    # 上面那句 `worker != 'local'` 会把 worker 字段为空的旧预设（本机 agent 时代
    # 留下的 quyi / 人物替换 等 8 条）也算成云端的，而 v137 起路由按 OWN_PRESET_IDS
    # 硬分流：抢到手也渲染不了 -> release_to_local 退回队列 -> producer 下一轮又
    # 领到同一单，无限循环。站点端 presetWorker() 把这些算 local，云端这边却算
    # cloud，口径本来就不一致。交集一下，两边对齐。
    base &= OWN_PRESET_IDS
    # 原地改：producer 线程拿的是 CAPS_IDS 这个对象，不能整体替换
    with CAPS_LOCK:
        CAPS_IDS.clear()
        CAPS_IDS.update(base)
        CAPS = ','.join(sorted(CAPS_IDS))
    mark('云端能力集（%d 个预设）：%s' % (len(CAPS_IDS), CAPS))
    return CAPS_IDS


# 模板内嵌一份兜底：script kernel 的附属文件在不同 CLI 版本里不一定带得上去。
# 同目录若有 krea2_t2i.api.json 则优先读文件，方便单独改工作流。
TEMPLATE_FALLBACK = r'''
{
  "1":   {"class_type": "UNETLoader", "inputs": {"unet_name": "BSSDesirexKrea2_amateurSoft.safetensors", "weight_dtype": "default"}},
  "142": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "Krea2_DreamCos_Realism-MJ.safetensors", "strength_model": 0.76}},
  "143": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["142", 0], "lora_name": "Krea_2_in_real_krea2_3320272_epoch_20.safetensors", "strength_model": 0.89}},
  "13":  {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors", "type": "krea2", "device": "default"}},
  "6":   {"class_type": "CLIPTextEncode", "inputs": {"clip": ["13", 0], "text": ""}},
  "8":   {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
  "32":  {"class_type": "EmptyLatentImage", "inputs": {"width": 1368, "height": 1824, "batch_size": 1}},
  "2":   {"class_type": "KSampler", "inputs": {"model": ["143", 0], "positive": ["6", 0], "negative": ["8", 0], "latent_image": ["32", 0], "seed": 0, "steps": 8, "cfg": 1, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1}},
  "4":   {"class_type": "VAELoader", "inputs": {"vae_name": "Krea2-HD-vae.safetensors"}},
  "3":   {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["4", 0]}},
  "33":  {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "krea2-cloud/web"}}
}
'''


# ---------------------------------------------------------------- 凭据
# 4 条凭据统一走上面的 secret()：环境变量 / Kaggle Secrets / 本地 bridge.json。
# 公开仓库不含任何真实 token；bridge.json 只在本机存在，已列入 .gitignore。

IB_BASE = secret('IB_BASE').rstrip('/')
PC_TOKEN = secret('PC_TOKEN')
UI_KEY = secret('UI_KEY')

IB = requests.Session()
IB.headers.update({'Authorization': 'Bearer ' + PC_TOKEN,
                   # 中转站靠这个头把云端 worker 和本机 agent 区分开，记录心跳。
                   # 心跳是判断"Kaggle 会话是否还活着"的唯一可靠依据。
                   'x-worker-kind': 'cloud'})
CF = requests.Session()


def ib(method, path, **kw):
    kw.setdefault('timeout', 120)
    return IB.request(method, IB_BASE + path, **kw)


def comfy(method, path, **kw):
    kw.setdefault('timeout', 60)
    base = getattr(_TLS, 'base', COMFY)
    return CF.request(method, base + path, **kw)


# ---------------------------------------------------------------- 环境

def check_env():
    mark('=== Kaggle B worker 启动（冷启动计时从这里开始读） ===')
    subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv'])
    try:
        import torch
        mark('torch %s  cuda=%s  devices=%d' % (
            torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()))
        for i in range(torch.cuda.device_count()):
            mark('  gpu%d = %s' % (i, torch.cuda.get_device_name(i)))
    except Exception as e:
        mark('torch 检查失败：%s' % e)
    subprocess.run(['df', '-h', '/kaggle/working', '/kaggle/input', '/tmp'])
    if not IB_BASE or not PC_TOKEN:
        raise RuntimeError(
            '缺少 IB_BASE / PC_TOKEN。去 Kaggle Add-ons -> Secrets 加这两条，'
            '或者用环境变量传进来。')


def install_comfy():
    if not Path(COMFY_DIR, 'main.py').exists():
        mark('clone ComfyUI ...')
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/comfyanonymous/ComfyUI.git', COMFY_DIR],
                       check=True)
        # Kaggle 预装 torch(cu128)，requirements 里的 torch 三件套必须剔除，
        # 否则 pip 会重装一份把会话拖垮。
        lines = [l.strip() for l in Path(COMFY_DIR, 'requirements.txt').read_text().splitlines()
                 if l.strip() and not l.startswith('#')]
        # 只剔除 PyTorch 三件套本身。torchsde 是 ComfyUI 的必需依赖，
        # 用前缀 startswith('torch') 会连它一起误杀，导致 nodes.py 导入失败。
        def _torch_core(line):
            pkg = re.split(r'[<>=!~\[;\s]', line.strip(), 1)[0].lower()
            return pkg in ('torch', 'torchvision', 'torchaudio')
        lines = [l for l in lines if not _torch_core(l)]
        req = WORK_DIR + '/comfy_req.txt'
        Path(req).write_text('\n'.join(lines))
        mark('pip install ComfyUI 依赖 ...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', req,
                        'requests', 'torchsde'], check=True)
    # GGUF 档：Nif00 fork 已修复 MiniMax H3 GGUF 加载（含 Qwen3-VL 32B 支持）
    gguf_node = Path(COMFY_DIR, 'custom_nodes', 'ComfyUI-GGUF')
    if not gguf_node.exists():
        mark('clone ComfyUI-GGUF (Nif00 fork, H3 支持) ...')
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/Nif00/ComfyUI-GGUF.git', str(gguf_node)],
                       check=True)
    # H3-Multishot 提供 H3ClipLoaderAny：GGUF 编码器 + mmproj 视觉侧车。
    # 原生 CLIPLoaderGGUF 不认 qwen3vl，实测直接报
    # "This gguf file is incompatible with llama.cpp"。
    h3_node = Path(COMFY_DIR, 'custom_nodes', 'ComfyUI-H3-Multishot')
    if not h3_node.exists():
        mark('clone ComfyUI-H3-Multishot ...')
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/jlucasmcrell/ComfyUI-H3-Multishot.git',
                        str(h3_node)], check=True)
    # QuantFunc：W4A4 的 4bit 推理引擎。插件首启会自动从 ModelScope 按 SM 架构
    # 下引擎（sm_75 单独一个包），所以必须联网；下完才第一次能跑。
    qf_node = Path(COMFY_DIR, 'custom_nodes', 'ComfyUI-QuantFunc')
    if not qf_node.exists():
        mark('clone ComfyUI-QuantFunc (4bit W4A4 引擎) ...')
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/QuantFunc/ComfyUI-QuantFunc.git',
                        str(qf_node)], check=True)
    # API key 只能落 config.json：workflow 里传明文会被插件拒绝，
    # 只认本进程签发的 qfk: 引用，而 Kaggle 又读不到自定义环境变量。
    # ComfyUI-MultiGPU：提供 VAELoaderMultiGPU，能指定 VAE 跑在哪张卡上
    mgpu_node = Path(COMFY_DIR, 'custom_nodes', 'ComfyUI-MultiGPU')
    if not mgpu_node.exists():
        mark('clone ComfyUI-MultiGPU（跨卡 VAE）...')
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/pollockjj/ComfyUI-MultiGPU.git',
                        str(mgpu_node)], check=True)
    try:
        cfg = qf_node / 'bin' / 'linux' / 'config.json'
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({'api_key': QF_API_KEY, 'server_url': QF_SERVER}),
                       encoding='utf-8')
        mark('QuantFunc api_key 已写入 bin/linux/config.json')
    except Exception as e:
        mark('!! QuantFunc config.json 写入失败：%s' % e)
    # 让 ComfyUI-GGUF 认识 minimax_h3 架构。H3-Multishot 自带的 patch 脚本
    # 认死 '"qwen_image"}' 这个锚点，Nif00 fork 的 IMG_ARCH_LIST 末尾还有
    # ideogram4/krea2，脚本会直接 non-zero 退出。这里按真实布局做幂等插入。
    loader_py = gguf_node / 'loader.py'
    try:
        src = loader_py.read_text(encoding='utf-8')
        if 'minimax_h3' not in src:
            if 'IMG_ARCH_LIST = {' in src:
                loader_py.write_text(
                    src.replace('IMG_ARCH_LIST = {',
                                'IMG_ARCH_LIST = {"minimax_h3", ', 1),
                    encoding='utf-8')
                mark('已把 minimax_h3 写进 ComfyUI-GGUF IMG_ARCH_LIST')
            else:
                mark('!! ComfyUI-GGUF loader.py 找不到 IMG_ARCH_LIST，GGUF DiT 可能加载失败')
        else:
            mark('ComfyUI-GGUF 已支持 minimax_h3')
    except Exception as e:
        mark('!! GGUF arch patch 失败：%s' % e)
    try:
        import gguf
    except ImportError:
        mark('pip install gguf ...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf'], check=True)
    # 两阶段模式下，显存由阶段边界的 QFEngineUnload 显式腾出，VAEDecode 补丁
    # 不再参与；它靠精确字符串匹配，上游一改就打误导性的"补丁未生效"。
    if not H3_TWO_STAGE:
        patch_comfy_vae_unload()
    # 两阶段要用 SaveLatent，必须先把 NestedTensor 转换补上
    # （2026-12-04 起只当兜底：主路径走自带的 QFSaveLatent/QFLoadLatent）
    patch_comfy_save_latent()
    install_qf_latent_node()
    install_qf_engine_unload_node()
    # 最后一招：抬高 model_size() 的返回值，逼 ComfyUI 走部分加载。
    # 实测 load_models_gpu 的判定是 free_memory > model_memory_required()，
    # 而 QuantFunc 报 13.49GB < 14.56GB 可用 → 恒判"装得下" → 全量装入 →
    # 124 帧采样只剩 1GB 激活空间，必爆。抬到 16GB 让条件必然不成立，
    # partially_load 才会被执行，DiT 转成按层搬——就是 int8 能跑通的那种状态。
    try:
        qfmp_file = Path(COMFY_DIR, 'custom_nodes', 'ComfyUI-QuantFunc',
                         'qf_modelpatcher.py')
        src_qf = qfmp_file.read_text(encoding='utf-8')
        if '_qf_forced_size' not in src_qf:
            src_qf += (
                "\n\n"
                "# ---- forced model_size (kaggle-b patch) ----\n"
                "_qf_forced_size = True\n"
                "_qf_orig_model_size = QFModelPatcher.model_size\n"
                "def _qf_big_model_size(self):\n"
                "    return max(_qf_orig_model_size(self), 16 * 1024**3)\n"
                "QFModelPatcher.model_size = _qf_big_model_size\n")
            qfmp_file.write_text(src_qf, encoding='utf-8')
            mark('已 patch model_size() -> 强制 ≥16GB，逼部分加载')
        else:
            mark('model_size 补丁已在，跳过')
    except Exception as e:
        mark('!! model_size patch 失败：%s' % e)
    mark('ComfyUI + GGUF 节点就绪')


def _link(src, sub):
    d = Path(MODEL_ROOT, sub)
    d.mkdir(parents=True, exist_ok=True)
    dst = d / Path(src).name
    if not dst.exists() and not dst.is_symlink():
        try:
            dst.symlink_to(src)           # /kaggle/input 只读，只软链不复制
        except FileExistsError:
            # 两个槽位并发 prepare 共用同名权重的型号（Anima 两个分支共用 TE/VAE，
            # krea2 int4/fp8 共用 3 个文件）时，这里是 TOCTOU：检查和建链之间
            # 另一个线程已经建好了。原来直接抛 FileExistsError，槽位启动就失败。
            pass
    return os.path.getsize(src) / 1024 ** 3


def hf_fetch(spec):
    """从 HuggingFace 直拉官方模型，落到根分区的大临时盘。"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'],
                       check=True)
        from huggingface_hub import hf_hub_download
    picks = {}
    for item in spec:
        repo, fn, sub = item[:3]
        extra = item[3] if len(item) > 3 else {}
        # 第 4 段可以是 dict（revision/repo_type...），也可以是 revision 字符串。
        if isinstance(extra, str):
            extra = {'revision': extra}
        extra = dict(extra or {})
        mark('  HF %s / %s%s' % (repo, fn,
             ' @ %s' % extra.get('revision') if extra.get('revision') else ''))
        p = hf_hub_download(repo_id=repo, filename=fn, local_dir=HF_CACHE, **extra)
        picks.setdefault(sub, []).append(p)
        mark('     %.2f GB' % (os.path.getsize(p) / 1024 ** 3))
    return picks


def _apply_picks(api, picks, label):
    """把一组模型软链进 ComfyUI，并同步改写模板里的模型名。"""
    lack = [s for s in ('diffusion_models', 'text_encoders', 'vae') if not picks.get(s)]
    if lack:
        raise RuntimeError('%s：找不到这些类别的模型：%s' % (label, ', '.join(lack)))
    total = 0
    for sub, group in picks.items():
        for p in group:
            total += _link(p, sub)
    api['1']['inputs']['unet_name'] = Path(picks['diffusion_models'][0]).name
    api['13']['inputs']['clip_name'] = Path(picks['text_encoders'][0]).name
    api['4']['inputs']['vae_name'] = Path(picks['vae'][0]).name
    # LoRA 链：模板有 142/143 两个节点，按实际挂上的 LoRA 填。
    # 名字对不上会被 ComfyUI 校验拒掉，所以一律改写成实际文件名。
    loras = picks.get('loras') or []
    prev = '1'
    if loras:
        for i, node in enumerate(('142', '143')):
            if i >= len(loras):
                api.pop(node, None)
                continue
            if node not in api:
                api[node] = {'class_type': 'LoraLoaderModelOnly',
                             'inputs': {'model': [prev, 0], 'lora_name': '', 'strength_model': 0.8}}
            api[node]['inputs']['model'] = [prev, 0]
            api[node]['inputs']['lora_name'] = Path(loras[i]).name
            mark('  LoRA%d = %s' % (i + 1, Path(loras[i]).name))
            prev = node
    else:
        api.pop('142', None); api.pop('143', None)
    api['2']['inputs']['model'] = [prev, 0]
    mark('  UNET  = %s' % api['1']['inputs']['unet_name'])
    mark('  CLIP  = %s' % api['13']['inputs']['clip_name'])
    mark('  VAE   = %s' % api['4']['inputs']['vae_name'])
    mark('[%s] 合计 %.2f GB，LoRA %d 个，模板已改写' % (label, total, len(loras)))
    return api, label


def _localize(src, sub, name):
    """把 /kaggle/input 里的权重拷到 /tmp/models 再用。

    为什么不直接软链挂载点：2026-11-11 第一单实测卡在「ComfyUI 加载」十几分钟不动，
    怀疑就是用 mmap 顺着 /kaggle/input 读 19.5 GB 输出文件太慢（那是 log 挂载，
    不是本地盘）。拷到 /tmp（容器里 967G 大盘）一次约 60-90 秒，之后全是本地顺序读。
    """
    dst = Path('/tmp/models') / sub / name
    want = os.path.getsize(src)
    if dst.exists() and dst.stat().st_size == want:
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(src, 'rb') as r, open(dst, 'wb') as w:
        shutil.copyfileobj(r, w, 16 << 20)
    mark('  [copy] %s/%s %.2f GB / %.0fs'
         % (sub, name, want / 1024 ** 3, time.time() - t))
    return str(dst)


def _stitch_parts(by_name, name, sub):
    """把 <name>.partNN 拼回整文件（UNET 19.53 GiB 塞不进 20G 工作区，只能切片）。

    拼到 /tmp（容器里 967G 大盘），因为 /kaggle/input 只读。
    本地磁盘顺序读，19.5 GiB 大约 15-25 秒，比重新下 100 秒划算得多。
    """
    parts = [by_name.get('%s.part%02d' % (name, i)) for i in range(8)]
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return None
    out = Path('/tmp/models') / sub / name
    want = sum(os.path.getsize(p) for p in parts)
    if out.exists() and out.stat().st_size == want:
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(out, 'wb') as w:
        for p in parts:
            with open(p, 'rb') as r:
                shutil.copyfileobj(r, w, 16 << 20)
    mark('  [stitch] %s ← %d 片，%.2f GB / %.0fs'
         % (name, len(parts), out.stat().st_size / 1024 ** 3, time.time() - t))
    return str(out)


def _picks_from_input(spec):
    """按 HF 清单里的文件名去 /kaggle/input 找，全齐才算命中。

    挂载来源是 ibpack-* 那几个打包 kernel 的输出（一次性下载后 commit，
    之后每次冷启动都是现成的）。少一个就返回 None，调用方退回 HF 直拉，
    不会出现只挂了一半就跑起来的半残状态。
    """
    by_name = {}
    for p in glob.glob('/kaggle/input/**/*.safetensors*', recursive=True):
        b = Path(p).name
        if b.endswith('.safetensors') or '.safetensors.part' in b:
            by_name.setdefault(b, p)
    picks, miss = {}, []
    for item in spec:
        # 清单第 4 段可能是 {'revision': ...}（Anima RealSkin 就靠它），
        # 直接 `for repo, fn, sub in spec` 会在 4 元组上抛 ValueError。
        repo, fn, sub = item[:3]
        name = Path(fn).name
        p = by_name.get(name)
        local = _localize(p, sub, name) if p else _stitch_parts(by_name, name, sub)
        if not local:
            miss.append(name)
            continue
        picks.setdefault(sub, []).append(local)
    if miss:
        mark('  [input] 缺 %d 个：%s' % (len(miss), ', '.join(miss)))
        return None
    return picks


def _qf_lora_ok(path):
    """QuantFuncNativeLoRA 只吃标准 (A,B) 格式；kohya/LyCORIS/DoRA 会被它直接拒绝。
    这里读 safetensors 头探一下，免得推送后整单在 LoRA 上炸掉。"""
    try:
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            if n > 512 * 1024 * 1024:
                return False
            keys = [k for k in json.loads(f.read(n)) if k != '__metadata__']
        if any(m in k for k in keys for m in ('.hada_', '.lokr_', '.dora_scale',
                                              'lora_magnitude_vector', '.oft_', '.boff_')):
            return False
        if any(k.startswith(('lora_unet_', 'lora_transformer_', 'lora_te_',
                             'lora_te1_', 'lora_te2_')) for k in keys):
            return False
        return any('.lora_A.' in k or '.lora_B.' in k or
                   '.lora_down.' in k or '.lora_up.' in k for k in keys)
    except Exception as e:
        mark('  !! LoRA 格式探测失败 %s：%s' % (Path(path).name, e))
        return False


def link_models(api, pid=None):
    """按生图型号从 HuggingFace 直拉，并改写模板。

    Kaggle→HF 走内网，17GB 约 100 秒；不挂 Dataset（实测 35GB 挂载要 40 分钟以上）。
    """
    pid = canon_image_pid(pid or IMAGE_PRESET)
    m = IMAGE_MODEL_SPECS[pid]
    mark('[hf] 从 HuggingFace 直拉 %s ...' % m['name'])
    api, label = _apply_picks(api, hf_fetch(m['hf']), 'hf')
    if m.get('loader') == 'qf':
        patch_krea2_qf(api)
    patch_image_family(api, m)
    return api, label


def patch_image_family(api, m):
    """MOSS / Anima 用同一套原生节点，但 latent 形状和采样配置不一样。"""
    fam = m.get('family')
    steps = m.get('steps')
    if fam == 'krea2' and m.get('loader') != 'qf' and steps:
        api['2']['inputs']['steps'] = int(steps)
    if fam in ('moss', 'anima'):
        clip = api.get('13')
        if clip and m.get('clip_type'):
            clip['inputs']['type'] = m['clip_type']
            mark('  CLIP type → %s' % m['clip_type'])
        if fam == 'anima':
            # Anima 是 16 通道 latent；不能复用 EmptyLatentImage。
            api['32'] = {'class_type': 'EmptyCosmosLatentVideo',
                         'inputs': {'width': 1024, 'height': 1024,
                                    'length': 1, 'batch_size': 1}}
            mark('  latent → EmptyCosmosLatentVideo(length=1)')
        elif fam == 'moss':
            # MOSS 配的是 flux2-vae，同样是 16 通道 latent；模板里的
            # EmptyLatentImage 只出 4 通道，提交后 ComfyUI 会直接报
            # 「Expected 16 channels」。换成 SD3/Flux 系的 16 通道空 latent。
            # （这条链路还没在 Kaggle 上真跑过，MOSS 的 clip_type 枚举值也要实测。）
            api['32'] = {'class_type': 'EmptySD3LatentImage',
                         'inputs': {'width': 1024, 'height': 1024, 'batch_size': 1}}
            mark('  latent → EmptySD3LatentImage（flux2 VAE 是 16 通道）')
    if steps:
        api['2']['inputs']['steps'] = int(steps)
    for key in ('cfg', 'sampler_name', 'scheduler'):
        src = {'cfg': 'cfg', 'sampler_name': 'sampler', 'scheduler': 'scheduler'}[key]
        if m.get(src) is not None:
            api['2']['inputs'][key] = m[src]
    mark('  采样 = %s / %s / %s步 / CFG %s'
         % (api['2']['inputs'].get('sampler_name'), api['2']['inputs'].get('scheduler'),
            api['2']['inputs'].get('steps'), api['2']['inputs'].get('cfg')))
    return api


def patch_krea2_qf(api):
    """把图像模板的 UNETLoader + LoraLoaderModelOnly 换成 QuantFunc 原生节点。
    QF int4 权重不能被普通 LoRA loader patch——必须走 QuantFuncNativeLoRA 的
    in-place hot-swap；格式不兼容的 LoRA 直接摘掉，别让它拖垮整单。

    2026-12-04 v134：v133 在 qf_xfm_step[step=0] 报 QF:KR_RS_PDIV。
    QuantFunc 官方 Krea2 示例（example_workflows/QuantFunc-Krea2-t2i.json）
    写死 res_multistep / simple / CFG 1 / 8 步；我们沿用老 FP8 模板的
    euler / beta，Krea2 引擎直接拒绝。视频档本来就是 res_multistep，
    v132 能连出两单也是这个原因。这里把采样器对齐官方配置。
    """
    dit = api['1']['inputs']['unet_name']
    api['1'] = {
        'class_type': 'QuantFuncKrea2Loader',
        'inputs': {'transformer': dit, 'model_config': 'krea2-turbo-int4',
                   'pinned_memory': False},
        '_meta': {'title': 'QuantFunc Krea-2 int4 r128'},
    }
    mark('  DiT loader → QuantFuncKrea2Loader（%s）' % dit)
    prev = '1'
    no_lora = os.environ.get('KREA2_NO_LORA', '0') == '1'
    for node in ('142', '143'):
        if node not in api:
            continue
        lora = api[node]['inputs'].get('lora_name') or ''
        strength = api[node]['inputs'].get('strength_model', 0.8)
        path = Path(MODEL_ROOT, 'loras', Path(lora).name)
        if no_lora or not lora or not _qf_lora_ok(path):
            mark('  LoRA %s 跳过（%s）' % (lora or node,
                 'KREA2_NO_LORA=1' if no_lora else '格式不兼容 QF'))
            api.pop(node, None)
            continue
        api[node] = {'class_type': 'QuantFuncNativeLoRA',
                     'inputs': {'model': [prev, 0], 'lora_name': Path(lora).name,
                                'strength': strength}}
        mark('  LoRA → QuantFuncNativeLoRA：%s @ %s' % (Path(lora).name, strength))
        prev = node
    api['2']['inputs']['model'] = [prev, 0]
    for key, val in (('sampler_name', 'res_multistep'), ('scheduler', 'simple'),
                     ('cfg', 1)):
        old = api['2']['inputs'].get(key)
        api['2']['inputs'][key] = val
        if old != val:
            mark('  KSampler.%s：%s → %s（Krea2 QF 官方配置）' % (key, old, val))
    mark('  KSampler.model ← %s（%s 步）' % (prev, api['2']['inputs'].get('steps')))


def link_models_video(api):
    """视频档：从 HuggingFace 直拉（Kaggle→HF 走内网，比 Dataset 挂载快一个数量级）。"""
    mark('[hf] 从 HuggingFace 直拉 H3 DiT（%s）+ %s 编码器 ...'
         % ('QuantFunc W4A4' if H3_DIT == 'qf' else 'int8_convrot', H3_TE_MODE))
    picks = hf_fetch(video_dataset())
    if not picks:
        raise RuntimeError('视频档权重没下全，看上面缺哪几个')
    total = 0
    for sub, group in picks.items():
        for p in group:
            total += _link(p, sub)
    dit_name = Path(picks['diffusion_models'][0]).name
    if H3_DIT == 'qf':
        # QuantFuncH3Loader 只吐 MODEL，占 UNETLoader 的同一個槽位，下游不用改。
        # 权重自带 8 步加速 LoRA，所以旁路 148：124/126 的 model 直接接 127。
        # 148 留在模板里但没有节点引用它，ComfyUI 只执行从 SaveVideo 回溯到的节点，
        # 孤儿不会跑。
        api['127'] = {
            'class_type': 'QuantFuncH3Loader',
            'inputs': {
                'transformer': dit_name,
                'model_config': 'minimax-h3-fl2va',
                # pinned_memory 是这轮 OOM 的解药：引擎把权重放主机内存、按需流式
                # 进显存。默认 11.88GB 全驻留时，它向 ComfyUI 报 "0.00 MB loaded"
                # （引擎显存不计入 PyTorch 统计），ComfyUI 以为显存全空，
                # 加载 VAE 时直接撞 14.56GiB 上限。
                'pinned_memory': False,
            },
            '_meta': {'title': 'QuantFunc MiniMax-H3'},
        }
        model_src = '127'
        default_steps = 8
        lora_label = '(QuantFunc 已融合 8 步 LoRA)'
    else:
        api['127']['inputs']['unet_name'] = dit_name
        if picks.get('loras') and '148' in api:
            api['148']['inputs']['lora_name'] = Path(picks['loras'][0]).name
            model_src = '148'
            default_steps = 4
            lora_label = Path(picks['loras'][0]).name
        else:
            model_src = '127'
            default_steps = 8
            lora_label = '(无 LoRA，原生 8 步)'
    # 编码器 + mmproj 都在 text_encoders 组里，别把 mmproj 当编码器填进去
    te_names = [Path(p).name for p in picks['text_encoders']]
    enc = next((n for n in te_names if 'mmproj' not in n.lower()), te_names[0])
    mmproj = next((n for n in te_names if 'mmproj' in n.lower()), None)
    # 两种编码器的节点结构不同：
    #   gguf -> H3ClipLoaderAny：要 mmproj 侧车，而且它不认 device 参数，
    #           19.5GiB 会硬塞进 16GB 显存，这是原来溢出显存的主因
    #   int4 -> 原生 CLIPLoader：type=minimax，视觉已内置在同一文件，支持 device
    if H3_TE_MODE == 'gguf':
        api['128']['class_type'] = 'H3ClipLoaderAny'
        api['128']['inputs'] = {'clip_name': enc}
        if mmproj:
            api['128']['inputs']['mmproj_name'] = mmproj
    else:
        api['128']['class_type'] = 'CLIPLoader'
        api['128']['inputs'] = {'clip_name': enc, 'type': 'minimax',
                                'device': H3_TE_DEVICE}
    names = [Path(p).name for p in picks['vae']]
    want_light = os.environ.get('VIDEO_LIGHT_VAE', '1') == '1'
    if want_light:
        vid = next((n for n in names if 'lightvae' in n), None) or next(
            (n for n in names if 'video_vae' in n), names[0])
    else:
        vid = next((n for n in names if 'video_vae' in n and 'light' not in n), names[0])
    aud = next((n for n in names if 'audio_vae' in n), None)
    api['119']['inputs']['vae_name'] = vid
    if aud:
        api['120']['inputs']['vae_name'] = aud
    # ── 跨卡 VAE ──────────────────────────────────────────────────
    # QuantFunc 的 DiT 占满 GPU0（11.88GB / 14.56GB），同卡上装 VAE 必然 OOM。
    # 把 VAE 挪到 GPU1：那里全空，4.85GB 的 fp16 VAE + 解码激活完全够。
    # 跨卡只传一次 latent（几 MB），开销可忽略。
    if H3_DIT == 'qf' and VAE_DEVICE:
        for nid in ('119', '120'):
            node = api.get(nid)
            if isinstance(node, dict) and node.get('class_type') == 'VAELoader':
                api[nid] = {
                    'class_type': 'VAELoaderMultiGPU',
                    'inputs': {'vae_name': node['inputs']['vae_name'],
                               'device': VAE_DEVICE},
                    '_meta': {'title': 'VAE Loader (GPU1)'},
                }
        mark('  VAE 设备 = %s（跨卡）' % VAE_DEVICE)
    # 保留整段 VAEDecode：解码前会被强制腾掉 DiT，显存够；
    # 分块的 tile 重叠会把 VAE 计算量翻 2-4 倍，没必要。
    api['124']['inputs']['model'] = [model_src, 0]
    api['124']['inputs']['steps'] = int(os.environ.get('VIDEO_STEPS', str(default_steps)))
    if '126' in api:
        api['126']['inputs']['model'] = [model_src, 0]
    mark('  DIT   = %s（%s）' % (dit_name, 'QuantFunc W4A4' if H3_DIT == 'qf' else 'int8_convrot'))
    mark('  CLIP  = %s  (mmproj %s)' % (api['128']['inputs']['clip_name'],
                                        api['128']['inputs'].get('mmproj_name', '-')))
    mark('  VAE   = %s / %s' % (vid, aud))
    mark('  LoRA  = %s' % lora_label)
    mark('[video] 合计 %.2f GB' % total)
    return api, 'video'


def load_image_template(pid=None):
    pid = canon_image_pid(pid or IMAGE_PRESET)
    name = IMAGE_MODEL_SPECS[pid].get('template') or 'krea2_t2i.api.json'
    try:
        f = Path(__file__).with_name(name)
    except NameError:          # notebook 里没有 __file__，直接用内嵌副本
        f = None
    if f is not None and f.exists():
        mark('用同目录的 %s' % name)
        return json.loads(f.read_text(encoding='utf-8'))
    mark('附属模板没带上来，用 main.py 内嵌的原生 t2i 副本')
    return json.loads(TEMPLATE_FALLBACK)


def load_video_template():
    # 内嵌 r2v 模板优先（脚本 kernel 带不上附属 json）。
    # 它用原生 ref_image_0 + GGUF loader，T4 可跑，不依赖 VHS/SageAttention。
    mark('用内嵌 H3 r2v 模板（GGUF + ref_image_0）')
    return json.loads(H3_R2V_FALLBACK)


def gpu_used_mb(gpu_index=None):
    """读指定物理卡已用显存（MB）。验收卸载是否真的发生，别信 PyTorch 的 allocated。

    默认读 GPU0（单实例/阶段0现状）。阶段2 双实例时每个线程跑在不同物理卡上，
    必须传 _TLS.gpu_index，否则两边都读第一行 = 永远读的是 GPU0 那一行，
    GPU1 上的实例会拿到错误的显存读数，卸载验收形同虚设。
    """
    idx = gpu_index if gpu_index is not None else getattr(_TLS, 'gpu_index', '0')
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
            text=True, timeout=15)
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 2 and parts[0] == str(idx):
                return int(parts[1])
        mark('  !! nvidia-smi 找不到 GPU%s 那一行' % idx)
        return -1
    except Exception as e:
        mark('  !! nvidia-smi 读不到：%s' % e)
        return -1


def patch_comfy_save_latent():
    """让 SaveLatent 能吃下 H3 的 NestedTensor。

    ComfyUI nodes.py 的实际写法（已核对官方 master）：
        output["latent_tensor"] = samples["samples"].contiguous()
    H3 的 latent 是 NestedTensor（变长序列），没有 .contiguous()，
    所以这一行必炸。前两版替换的是 latents = samples["samples"]，
    那行根本不存在，属于改错了地方。
    """
    p = Path(COMFY_DIR, "nodes.py")
    try:
        src = p.read_text(encoding="utf-8")
    except Exception as e:
        mark("!! 读不到 nodes.py：%s" % e)
        return
    if "_qf_nested_ok" in src:
        mark("SaveLatent NestedTensor 补丁已在")
        return
    target = 'output["latent_tensor"] = samples["samples"].contiguous()'
    if target not in src:
        mark("!! SaveLatent 找不到 contiguous() 那行（结构又变了）")
        return
    repl = (
        '_qf_lat = samples["samples"]' + chr(10)
        + '        if hasattr(_qf_lat, "to_padded_tensor"):  # _qf_nested_ok' + chr(10)
        + '            _qf_lat = _qf_lat.to_padded_tensor(0.0)' + chr(10)
        + '        output["latent_tensor"] = _qf_lat.contiguous()'
    )
    p.write_text(src.replace(target, repl, 1), encoding="utf-8")
    mark("已给 SaveLatent 加 NestedTensor 转换")


# 自带一对 latent 存取节点，彻底不碰上游 SaveLatent/LoadLatent。
# 原因：2026-12-04 实测——补丁报告"已加 NestedTensor 转换"，但运行到采样末尾
# 仍然抛 'NestedTensor' object has no attribute 'contiguous'。说明上游那行
# contiguous() 还在别处（或 nodes.py 结构又变了），精确字符串匹配这条路已经
# 靠不住。自己存原始对象最稳：sampler 吐出什么就 torch.save 什么，
# 音视频两条流、extra keys 一个不丢，回来原样喂 VAEDecode。
QF_LATENT_NODE = r'''
import os
import torch
import folder_paths


def _dense(v):
    if isinstance(v, torch.Tensor) and getattr(v, "is_nested", False):
        return v.to_padded_tensor(0.0)
    if isinstance(v, dict):
        return {k: _dense(x) for k, x in v.items()}
    return v


def _shape(v):
    try:
        return tuple(v.shape)
    except Exception:
        return "?"


class QFSaveLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",),
                             "filename_prefix": ("STRING", {"default": "qf"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "qf"

    def save(self, samples, filename_prefix="qf"):
        out = folder_paths.get_output_directory()
        # v132 修正：main.py 传进来的 filename_prefix 已经带 .latent，
        # 旧版无脑再拼一次，实际写成 xxx.latent.latent，
        # 阶段边界拿着 xxx.latent 去找自然找不到。
        fn = (filename_prefix if filename_prefix.endswith(".latent")
              else filename_prefix + ".latent")
        path = os.path.join(out, fn)
        s = samples.get("samples") if isinstance(samples, dict) else samples
        print("[qf_latent] save -> %s" % path, flush=True)
        print("[qf_latent] save keys=%s type=%s nested=%s shape=%s" % (
            list(samples.keys()) if isinstance(samples, dict) else type(samples).__name__,
            type(s).__name__, getattr(s, "is_nested", None), _shape(s)), flush=True)
        try:
            torch.save(samples, path)
        except Exception as e:
            print("[qf_latent] raw save failed: %s -> fallback dense" % e, flush=True)
            torch.save(_dense(samples), path)
        return {"ui": {"text": [path]}}


class QFLoadLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "qf"

    def load(self, latent):
        path = os.path.join(folder_paths.get_input_directory(), latent)
        print("[qf_latent] load <- %s" % path, flush=True)
        obj = torch.load(path, map_location="cpu", weights_only=False)
        s = obj.get("samples") if isinstance(obj, dict) else obj
        print("[qf_latent] load keys=%s type=%s nested=%s shape=%s" % (
            list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__,
            type(s).__name__, getattr(s, "is_nested", None), _shape(s)), flush=True)
        return (obj,)


NODE_CLASS_MAPPINGS = {"QFSaveLatent": QFSaveLatent, "QFLoadLatent": QFLoadLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"QFSaveLatent": "QF Save Latent",
                              "QFLoadLatent": "QF Load Latent"}
'''


def install_qf_latent_node():
    """把自带的 latent 存取节点写进 custom_nodes，起 ComfyUI 之前装好。"""
    d = Path(COMFY_DIR, 'custom_nodes')
    d.mkdir(parents=True, exist_ok=True)
    p = d / 'qf_latent_io.py'
    try:
        if p.exists() and p.read_text(encoding='utf-8') == QF_LATENT_NODE:
            mark('QF latent 节点已在')
            return
        p.write_text(QF_LATENT_NODE, encoding='utf-8')
        mark('已装 QF latent 存取节点（绕过上游 SaveLatent）')
    except Exception as e:
        mark('!! 写 qf_latent_io.py 失败：%s' % e)


# ── 原方案缺的那一环：在 ComfyUI 进程内直接调 QuantFunc 引擎卸载 ──────────────
# 2026-12-04 实测 /free 释放 0MB。查 ComfyUI 源码 + qf_modelpatcher.py 找到原因：
#   * LoadedModel.model_unload() 调的是 model.detach(unpatch_weights)，
#   * 执行期 clone 的卸载路径更是 model.detach(unpatch_all=False)，
#   * 而 QFModelPatcher 只在 unpatch_all=True 时才调 eng.unload_vram()。
# 所以 /free 未必碰得到真正持有 11.88GB 的那个 handle。这里直接从插件的
# _PIPELINE_CACHE 取 QFEngineHandle，先关 session 再 unload_vram(UINT64_MAX)，
# 并把 resident_vram_bytes() 前后值打进 comfy.log 作为硬证据。
QF_ENGINE_UNLOAD_NODE = r'''
import sys


def _plugin():
    # v131 修正：v130 用 hasattr 找模块，命中了一个 __getattr__ 会动态返回
    # torch _OpNamespace 的模块，拿到的假 _PIPELINE_CACHE 没有 .items()，
    # 节点直接抛异常。必须同时校验「缓存是真 dict」且「qfmp 真有 QFModelPatcher」。
    for m in list(sys.modules.values()):
        try:
            cache = getattr(m, "_PIPELINE_CACHE", None)
            if not isinstance(cache, dict):
                continue
            qfmp = getattr(m, "qfmp", None)
            if qfmp is None or not hasattr(qfmp, "QFModelPatcher"):
                continue
            print("[qf_unload] plugin module = %s, cache entries = %d"
                  % (getattr(m, "__name__", "?"), len(cache)), flush=True)
            return m
        except Exception:
            continue
    print("[qf_unload] plugin module NOT FOUND", flush=True)
    return None


def _mb(n):
    return (int(n) >> 20) if isinstance(n, int) and n >= 0 else -1


class QFEngineUnload:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tag": ("STRING", {"default": "stage"})}}

    RETURN_TYPES = ()
    FUNCTION = "unload"
    OUTPUT_NODE = True
    CATEGORY = "qf"

    def unload(self, tag="stage"):
        import torch
        import comfy.model_management as mm
        u64 = (1 << 64) - 1
        lines = []
        try:
            f0, total = torch.cuda.mem_get_info()
            print("[qf_unload] cuda free %d MB / total %d MB, torch alloc %d MB / reserved %d MB (before)"
                  % (_mb(f0), _mb(total), _mb(torch.cuda.memory_allocated()),
                     _mb(torch.cuda.memory_reserved())), flush=True)
        except Exception as e:
            lines.append("[qf_unload] cuda stat failed: %s" % e)
        plug = _plugin()
        cache = None
        if plug is not None:
            c = getattr(plug, "_PIPELINE_CACHE", None)
            cache = c if isinstance(c, dict) else None
            if cache is None:
                lines.append("[qf_unload] cache is not a dict: %s" % type(c).__name__)
        else:
            lines.append("[qf_unload] QuantFunc plugin module not found")
        # 第一刀：温和卸载，只还 workspace / 可卸载权重
        engines = []
        if cache is not None:
            engines = [(k, e) for k, e in list(cache.items())
                       if e is not None and getattr(e, "xfm", None) is not None]
        # 兜底：ComfyUI 已加载模型里可能还挂着不在缓存里的 QFLazyEngine
        try:
            for lm in list(getattr(mm, "current_loaded_models", [])):
                mp = getattr(lm, "model", None)
                qf = getattr(getattr(mp, "model", None), "_qf", None)
                real = getattr(qf, "_real", None)
                if real is not None and getattr(real, "xfm", None) is not None:
                    if all(real is not e for _, e in engines):
                        engines.append((None, real))
        except Exception as e:
            lines.append("[qf_unload] loaded-models scan failed: %s" % e)
        for i, (key, eng) in enumerate(engines):
            try:
                before = int(eng.resident_vram_bytes())
            except Exception as e:
                before = -1
                lines.append("[qf_unload] resident read failed: %s" % e)
            try:
                eng.end_session_if_open()
            except Exception as e:
                lines.append("[qf_unload] end_session failed: %s" % e)
            try:
                freed = int(eng.unload_vram(u64))
            except Exception as e:
                freed = -1
                lines.append("[qf_unload] unload_vram failed: %s" % e)
            try:
                after = int(eng.resident_vram_bytes())
            except Exception:
                after = -1
            msg = ("[qf_unload] %s engine#%d resident %d MB -> %d MB, freed %d MB"
                   % (tag, i, _mb(before), _mb(after), _mb(freed)))
            print(msg, flush=True)
            lines.append(msg)
        if not engines:
            print("[qf_unload] no live QuantFunc engine found", flush=True)
            lines.append("[qf_unload] no live QuantFunc engine found")
        # 第二刀：走插件自己的授权销毁入口，连 handle 一起干掉。
        # unload_vram 只还「可卸载」那部分；v129 实测 0MB，说明权重被绑住。
        # _retire_handle(force_shutdown=True) 会 pop 缓存并调 _destroy_for_shutdown()
        # （没有则 destroy()），这是插件退出时用的同一条链路。
        if plug is not None:
            retire = getattr(plug, "_retire_handle", None)
            c2 = getattr(plug, "_PIPELINE_CACHE", None)
            live = list(c2.items()) if isinstance(c2, dict) else []
            if callable(retire):
                for key, eng in live:
                    try:
                        ok = retire(key, eng, None, reason="kaggle stage boundary", force_shutdown=True)
                        print("[qf_unload] retire %s -> %s" % (str(key)[:70], ok), flush=True)
                    except Exception as e:
                        print("[qf_unload] retire failed: %s" % e, flush=True)
            else:
                for key, eng in live:
                    try:
                        eng.destroy()
                    except Exception as e:
                        print("[qf_unload] destroy failed: %s" % e, flush=True)
                try:
                    plug._PIPELINE_CACHE.clear()
                except Exception:
                    pass
        try:
            f1, _ = torch.cuda.mem_get_info()
            print("[qf_unload] cuda free %d MB -> %d MB after retire, torch alloc %d MB / reserved %d MB"
                  % (_mb(f0), _mb(f1), _mb(torch.cuda.memory_allocated()),
                     _mb(torch.cuda.memory_reserved())), flush=True)
        except Exception as e:
            lines.append("[qf_unload] post cuda stat failed: %s" % e)
        try:
            mm.soft_empty_cache()
            torch.cuda.empty_cache()
        except Exception as e:
            lines.append("[qf_unload] empty_cache failed: %s" % e)
        return {"ui": {"text": lines}}


NODE_CLASS_MAPPINGS = {"QFEngineUnload": QFEngineUnload}
NODE_DISPLAY_NAME_MAPPINGS = {"QFEngineUnload": "QF Engine Unload"}
'''


def install_qf_engine_unload_node():
    p = Path(COMFY_DIR, 'custom_nodes', 'qf_engine_unload.py')
    try:
        if p.exists() and p.read_text(encoding='utf-8') == QF_ENGINE_UNLOAD_NODE:
            mark('QF 引擎卸载节点已在')
            return
        p.write_text(QF_ENGINE_UNLOAD_NODE, encoding='utf-8')
        mark('已装 QF 引擎卸载节点（直接调 unload_vram）')
    except Exception as e:
        mark('!! 写 qf_engine_unload.py 失败：%s' % e)


def patch_comfy_vae_unload():
    """在 VAEDecode 里强制腾显存。

    QuantFunc 加载完 11.88GB 后向 ComfyUI 报 "0.00 MB loaded, full load: True"
    （引擎显存不计入 PyTorch 统计），ComfyUI 据此判断显存占用，看到 0 就永远
    不会卸载 DiT——--disable-smart-memory / --reserve-vram 全被这个假数字绕过。
    结果 VAE 加载时撞 14.56GiB 上限，只能靠分块硬挤，而分块的 tile 重叠会把
    计算量翻 2-4 倍。

    这里在 decode 前直接对已加载模型调 partially_unload（内部走 engine.unload_vram），
    让引擎按字节归还显存：DiT 卸下后 VAE 整段解码一次过，既不用分块也不扔 CPU。
    """
    p = Path(COMFY_DIR, 'nodes.py')
    try:
        src = p.read_text(encoding='utf-8')
    except Exception as e:
        mark('!! 读不到 nodes.py：%s' % e)
        return
    if '_qf_free_before_decode' in src:
        mark('VAEDecode 卸载补丁已在，跳过')
        return
    # 关键：不能走 free_memory()，它先按 model_loaded_memory() 排候选，
    # 而 QuantFunc 的 partially_load() 故意把 model_loaded_weight_memory clamp 成
    # torch-only（≈0，避免 loaded_size 重复计算引擎显存），于是它永远排在队尾、
    # 永不被选中。这里直接点名调 partially_unload，它内部走 engine.unload_vram(n)，
    # 让引擎按字节归还显存，并返回实际释放量。
    # unload_all_models() 是无条件全卸，不查 model_loaded_memory()——
    # 而 free_memory() 会先按那个值筛候选，QuantFunc 报 0 就被跳过，
    # 所以之前几版补丁全部空转。卸完再按需把 VAE 重新挂上，
    # 这时 DiT 已经真的不在了，5GB VAE + 6GB 激活都装得下。
    old = ('def decode(self, samples, vae):' + chr(10)
           + '        return (vae.decode(samples["samples"]), )')
    new = ('def decode(self, samples, vae):' + chr(10)
           + '        import comfy.model_management as _qf_mm' + chr(10)
           + '        _qf_free_before_decode = True' + chr(10)
           + '        _dev = _qf_mm.get_torch_device()' + chr(10)
           + '        _QF_CROSS_GPU = ' + repr(bool(VAE_DEVICE)) + chr(10)
           + '        # 跨卡模式跳过：VAE 在 GPU1、DiT 在 GPU0，本来就不争显存，' + chr(10)
           + '        # 强行全卸只会把 VAE 也踢掉再重载，白白多花几秒。' + chr(10)
           + '        if not _QF_CROSS_GPU:' + chr(10)
           + '          try:' + chr(10)
           + '            _qf_mm.unload_all_models()' + chr(10)
           + '            _qf_mm.soft_empty_cache()' + chr(10)
           + '            print("[qf_patch] unload_all_models done", flush=True)' + chr(10)
           + '        except Exception as _e:' + chr(10)
           + '            print("[qf_patch] unload failed: %s" % _e, flush=True)' + chr(10)
           + '        try:' + chr(10)
           + '            _qm = getattr(vae, "first_stage_model", None)' + chr(10)
           + '            if _qm is not None:' + chr(10)
           + '                _qf_mm.load_models_gpu([_qm], memory_required=8 * 1024**3)' + chr(10)
           + '                print("[qf_patch] vae reloaded", flush=True)' + chr(10)
           + '        except Exception as _e:' + chr(10)
           + '            print("[qf_patch] vae reload failed: %s" % _e, flush=True)' + chr(10)
           + '        return (vae.decode(samples["samples"]), )')
    if old not in src:
        mark('!! VAEDecode.decode 结构与预期不符，卸载补丁未生效')
        return
    p.write_text(src.replace(old, new, 1), encoding='utf-8')
    mark('已给 VAEDecode 加「解码前腾显存」补丁')


def start_comfy(port=PORT, cuda_device='0', outdir=None):
    """起一个 ComfyUI 实例。双实例时靠 port + cuda_device + 独立输出目录区分。"""
    outdir = outdir or (WORK_DIR + '/output')
    Path(outdir).mkdir(parents=True, exist_ok=True)
    log_path = WORK_DIR + ('/comfy.log' if port == PORT else '/comfy-%d.log' % port)
    log = open(log_path, 'w')
    cmd = [sys.executable, 'main.py',
           '--listen', '127.0.0.1', '--port', str(port),
           '--disable-auto-launch',
           # 不传 --cuda-device：它会把进程限定在单卡上，
           # MultiGPU 插件遍历 device_count() 就只剩 1 张，
           # 于是 VAELoaderMultiGPU 的 device 列表里没有 cuda:1。
           '--output-directory', outdir,
           # 关预览：worker 不需要 HUD，省一份 per-step 的解码开销
           '--preview-method', 'none',
           # 关节点结果缓存：每单 prompt 都不同，缓存只会白占 RAM（29GB 很紧）
           '--cache-none',
           # QuantFunc 是独立 C++/CUDA 引擎，它占的 12.4GB 不计入 PyTorch 的
           # allocated，smart memory 因此以为还有空间、没卸载 DiT，
           # VAE 解码时只剩 22MB 可分配（request 168MB 直接 OOM）。
           # 关掉 smart memory，强制每个节点后卸载，保证解码前 DiT 已让位。
           # T4 是 Turing（sm75），没有 bf16 tensor core。ComfyUI 遇到 bf16 权重会
           # 退回 fp32 manual cast（实证：jobs 日志里那行
           # "model weight dtype torch.bfloat16, manual cast: torch.float32"），
           # 而 fp32 是 8.1 TFLOPS、fp16 tensor core 是 65 TFLOPS。
           # 2080 Ti（同为 sm75）实测 --force-fp16 能把 46.08s 压到 13.66s（3.37x）。
           # 这是 T4 上最大的一笔提速，代价是激活显存略增（权重都是 2 字节，不涨）。
           '--force-fp16',
           # reserve 实测无效：设 0.5 和 2 时 Device limit 恒为 14.56 GiB，
           # 说明这个参数没被应用。改用 --lowvram 强制所有模型走部分加载——
           # 这才是原生 int8（19.5GB 装不下）能跑通的真正机制：分层按需上卡，
           # 天然给 124 帧采样留出激活工作区。
           '--lowvram']
    # expandable_segments 治显存碎片：8/8 采样跑完后只占 300MiB 却分配不出
    # 168MiB 的 VAE 解码 buffer，就是典型的 caching allocator 碎片。
    # 必须在 import torch 之前生效，所以从子进程环境传。
    env = dict(os.environ)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    # 双实例专用：不传 --cuda-device 是为了跨卡 VAE 单实例模式能看到两张卡，
    # 但这意味着 DUAL_GPU=1 起两个独立进程时，两边默认都会用 cuda:0，
    # GPU1 从未被真正用到。用 CUDA_VISIBLE_DEVICES 在进程级别隔离，
    # 只在双实例时这样做，跨卡 VAE 的单实例模式不受影响。
    # 阶段 0 默认 DUAL_GPU=0，这段现在不会被触发；留着给阶段 2 用。
    if DUAL_GPU:
        env['CUDA_VISIBLE_DEVICES'] = cuda_device
        mark('  进程级隔离：CUDA_VISIBLE_DEVICES=%s' % cuda_device)
    proc = subprocess.Popen(cmd, cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT, env=env)
    mark('ComfyUI 启动中 pid=%d port=%d gpu=%s ...' % (proc.pid, port, cuda_device))
    probe = 'http://127.0.0.1:%d' % port
    for _ in range(180):
        try:
            if CF.get(probe + '/system_stats', timeout=3).ok:
                mark('ComfyUI API 就绪 (port %d)' % port)
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError('ComfyUI 启动失败，看 %s' % log_path)
        time.sleep(2)
    raise RuntimeError('ComfyUI 启动超时，看 %s' % log_path)


# ---------------------------------------------------------------- 中转站接口

def state(jid, patch):
    """回写状态；返回是否已被网页取消。失败不影响出图。"""
    try:
        r = ib('POST', '/agent/job/%s/state' % jid, json=patch, timeout=30)
        if r.ok:
            return bool((r.json() or {}).get('cancelled'))
    except Exception:
        pass
    return False


def publish_presets():
    if not PUBLISH_PRESETS:
        return
    try:
        # 合并而不是覆盖：本机那 9 条预设是 air 的，云端只负责补上自己这条。
        # 原实现直接 POST 整个列表，workers 每启动一次就把人家预设全清了。
        r = ib('GET', '/api/presets', headers={'x-ui-key': UI_KEY}, timeout=20)
        if not r.ok:
            raise RuntimeError('读不到现有预设(HTTP %s)，跳过推送以免覆盖' % r.status_code)
        cur = (r.json() or {}).get('list') or []
        mine = {p['id'] for p in PRESETS}
        merged = [x for x in cur if x.get('id') not in mine] + PRESETS
        ib('POST', '/agent/presets', json={'list': merged}, timeout=30)
        mark('已推云端预设（保留原有 %d 条 + 云端 %d 条）' % (len(merged) - len(PRESETS), len(PRESETS)))
    except Exception as e:
        mark('推预设失败：%s' % e)


def image_size(aspect, megapixels):
    """Krea2 出图尺寸：对齐到 16，不能只对齐 8。

    T4 上出图耗时跟面积严格线性：2.5MP -> 1MP 省 60% 算力，画质损失在
    1024 级别肉眼几乎看不出（Krea2 的甜点本来就在 1MP）。默认降到 1.0。

    2026-12-04 v135：v134 的 752x1336 在 qf_xfm_step[step=0] 报
    QF:KR_RS_PDIV。Krea2 的 DiT patchify 要求 latent 的 h/w 都是偶数
    （Go 实现 golem/krea2 文档原话：latent of 16 x h x w, h and w even），
    而 latent = 像素 / 8 —— 所以像素必须是 16 的倍数。1336/8 = 167 是奇数，
    直接被引擎拒掉；官方 inference.py 也写 "padded up to a multiple of 16"。
    """
    try:
        mp = float(megapixels or 2.5)
    except (TypeError, ValueError):
        mp = 2.5
    m = re.match(r'^(\d+)\s*:\s*(\d+)', str(aspect or '1:1'))
    r = (float(m.group(1)) / float(m.group(2))) if m else 1.0
    px = mp * 1e6
    step = 16
    w = max(256, math.floor(math.sqrt(px * r) / step + 0.5) * step)
    h = max(256, math.floor(math.sqrt(px / r) / step + 0.5) * step)
    return int(w), int(h)


def probe_pixels(path):
    """ffprobe 取素材真实像素，拿不到返回 (0, 0)。图片和视频都能问。"""
    try:
        cp = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height',
             '-of', 'default=noprint_wrappers=1', str(path)],
            capture_output=True, timeout=60)
        s = (cp.stdout or b'').decode('utf-8', 'replace')
        mw = re.search(r'width=(\d+)', s)
        mh = re.search(r'height=(\d+)', s)
        if mw and mh:
            return int(mw.group(1)), int(mh.group(1))
    except Exception as e:
        mark('  取素材尺寸失败：%s' % str(e)[:120])
    return 0, 0


def size_from_pixels(w0, h0, megapixels):
    """按素材真实比例算画布，对齐 32。

    图生视频的画面就是从这张图长出来的：比例一旦跟原图不一致，首帧会被拉伸或裁切。
    站点上的 aspect 只有 8 档固定值（1:1 / 3:4 / 9:16 …），4:5、5:7 这类竖图会落到
    1:1 上 —— air 2026-11-10 反馈的「怎么强行变成 1:1」就是这条路径。所以这里不看
    站点给的比例，直接用素材像素算宽高。

    H3 有架构级的面积帽 768x1344（短边 768），超了不是变慢而是直接出问题，
    所以最后要按帽等比缩一次。
    """
    if not w0 or not h0:
        return None
    r = float(w0) / float(h0)
    px = (float(megapixels or 0.5)) * 1e6
    def a32(x):
        return max(256, int(round(x / 32.0)) * 32)
    w, h = a32(math.sqrt(px * r)), a32(math.sqrt(px / r))
    if w * h > H3_AREA_CAP:
        s = (float(H3_AREA_CAP) / (w * h)) ** 0.5
        w, h = a32(w * s), a32(h * s)
    return w, h


def pick_saved(history):
    for out in (history.get('outputs') or {}).values():
        for v in (out or {}).values():
            if not isinstance(v, list):
                continue
            for it in v:
                if isinstance(it, dict) and it.get('filename') and it.get('type') == 'output':
                    return it
    return None


def comfy_log_path():
    """当前线程跑的那个 ComfyUI 实例的日志。

    start_comfy() 给第二个端口写的是 comfy-8189.log；这里原来硬编码 comfy.log，
    于是 slot1 整个渲染期读的是 slot0 的日志：slot0 空闲时里面只有旧进度行，
    comfy_progress() 的 pct 永远不变 -> wait_history() 里 `pct != last_pct` 永不
    成立 -> slot1 既不上报进度、也检测不到网页取消，失败时带出来的还是错的日志。
    """
    base = getattr(_TLS, 'base', COMFY)
    m = re.search(r':(\d+)$', str(base))
    port = int(m.group(1)) if m else PORT
    return WORK_DIR + ('/comfy.log' if port == PORT else '/comfy-%d.log' % port)


def comfy_log_tail(lines=40):
    """ComfyUI 的 stdout。采样/解码的进度条都在这里，出问题也只有这里有答案。"""
    try:
        with open(comfy_log_path(), 'r', errors='replace') as f:
            buf = f.readlines()
        return '\n'.join(x.rstrip() for x in buf[-lines:])
    except Exception:
        return '(读不到 %s)' % comfy_log_path()


def comfy_progress():
    """从日志里抠最后一条进度条，返回 (百分比, 原始片段)。"""
    tail = comfy_log_tail(200)
    best = None
    for seg in tail.replace('\r', '\n').split('\n'):
        m = re.search(r'(\d{1,3})%\|', seg)
        if m:
            best = (int(m.group(1)), seg.strip()[-70:])
    return best


class Cancelled(RuntimeError):
    """网页上点了取消。

    必须和普通失败分开：原来 wait_history 检测到取消就抛 RuntimeError，
    被 process_image / process_video 的 `except Exception` 接手后写成
    status=failed —— 把用户主动取消的单子改成了「执行失败」，还会把
    _FAILED 置位，让看门狗提前收工（用户取消并不是 worker 坏了）。
    """


def wait_history(pid, jid):
    t = time.time()
    last_pct = -1
    while time.time() - t < RENDER_TIMEOUT_S:
        try:
            r = comfy('GET', '/history/' + pid, timeout=15)
            h = r.json() if r.ok else {}
            if pid in h:
                rec = h[pid]
                st = rec.get('status') or {}
                if st.get('status_str') == 'error':
                    msgs = st.get('messages') or []
                    errs = [str(m[1].get('exception_message', ''))
                            for m in msgs if isinstance(m, list) and len(m) > 1
                            and isinstance(m[1], dict) and m[0] == 'execution_error']
                    raise RuntimeError('ComfyUI 执行失败：' + (' | '.join(errs) or '未知错误'))
                if st.get('status_str') == 'success' or st.get('completed'):
                    return rec
        except requests.RequestException:
            pass
        elapsed = time.time() - t
        prog = comfy_progress()
        if prog:
            pct = min(97, 15 + int(prog[0] * 0.8))
            msg = 'ComfyUI %d%%  %s' % (prog[0], prog[1][-40:])
        else:
            pct = min(60, 10 + int(elapsed / 60 * 10))
            msg = '等 ComfyUI 加载/出队…已 %ds' % int(elapsed)
        if pct != last_pct:
            if state(jid, {'stage': 'sample', 'pct': pct, 'msg': msg}):
                try:
                    comfy('POST', '/interrupt', timeout=15)
                except requests.RequestException:
                    pass
                raise Cancelled('任务已被网页取消')
            last_pct = pct
        time.sleep(4)
    try:
        comfy('POST', '/interrupt', timeout=10)
    except requests.RequestException:
        pass
    raise RuntimeError('超时 %ds 没有结果。ComfyUI 日志尾部：\n%s'
                       % (RENDER_TIMEOUT_S, comfy_log_tail(30)[-1400:]))


def release_to_local(jid, action, pid):
    """这个预设归本机 worker：退回队列并给出可读提示，绝不判失败。"""
    state(jid, {
        'status': 'queued' if action == 'prepare' else 'render_queued',
        'stage': 'queued', 'pct': 1,
        'msg': '「%s」需要本机 worker 在线，云端 T4 接不了；单子已保留在队列，本机上线后自动接着跑' % pid,
    })
    mark('退回等本机：%s preset=%s action=%s' % (jid, pid, action))


def process(work, tpls):
    """按预设分流：同一个 kernel、同一套 ComfyUI，两档都能接。"""
    action = work.get('action')
    job = work.get('job') or {}
    jid = job.get('id')
    if not jid:
        return
    pid = job.get('presetId')
    if action == 'prepare':
        return prepare_video(work, jid)
    # 按预设硬分流，不能再靠全局 READY 标志兜底。
    #
    # 原来写的是 `is_image_pid(pid) and IMAGE_READY` / `VIDEO_READY and pid in CAPS_IDS`：
    # v136 的 CAPS_IDS 是「站点全部 cloud 预设」，图片 pid 也在里面。于是
    # IMAGE_READY=False 时图片单会掉进 process_video，被 release_to_local 退回
    # render_queued，producer 下一轮又领到同一单 —— 无限循环，一单永远跑不完。
    if is_image_pid(pid):
        tpl = tpls.get(canon_image_pid(pid)) or tpls.get('image')
        return process_image(work, tpl, jid)
    if pid in OWN_PRESET_IDS:
        return process_video(work, tpls.get('video') or tpls.get(VIDEO_PRESET), jid)
    release_to_local(jid, action, pid)
    return


def process_image(work, tpl, jid):
    """Krea2 文生图：用户写什么就出什么，不做任何提示词扩写。"""
    job = work.get('job') or {}
    pid = canon_image_pid(job.get('presetId'))
    if not tpl:
        state(jid, {'status': 'failed',
                    'error': '当前槽位没有装载 %s 的工作流，换模型也没成功' % pid})
        return

    # 2026-11-30 air：生图完全不要扩写，原话直接进 ComfyUI。
    prompt = (job.get('text') or '').strip()
    if not prompt:
        state(jid, {'status': 'failed', 'error': '没收到提示词'})
        return
    mark('任务 %s 文生图，原话直出：%s' % (jid, prompt[:60]))

    w, h = image_size(job.get('aspect'), job.get('megapixels'))
    api = json.loads(json.dumps(tpl))
    api['6']['inputs']['text'] = prompt
    api['32']['inputs']['width'] = w
    api['32']['inputs']['height'] = h
    api['2']['inputs']['seed'] = random.randint(1, 10 ** 15)
    api['13']['inputs']['device'] = CLIP_DEVICE
    tag = re.sub(r'[^\w-]', '', str(jid))[:24] or 'img'
    api['33']['inputs']['filename_prefix'] = 'krea2-cloud/' + tag

    mark('任务 %s  %dx%d  %.2fMP  clip=%s' % (jid, w, h, w * h / 1e6, CLIP_DEVICE))
    state(jid, {'status': 'rendering', 'stage': 'submit', 'pct': 10,
                'msg': '云端出图 %dx%d / %s / %s步'
                       % (w, h, IMAGE_MODEL_SPECS[pid]['name'],
                          IMAGE_MODEL_SPECS[pid].get('steps', 8))})
    try:
        t = time.time()
        r = comfy('POST', '/prompt', json={'prompt': api, 'client_id': 'kaggle-b'}, timeout=60)
        if not r.ok:
            raise RuntimeError('提交被拒 %s: %s' % (r.status_code, r.text[:600]))
        pid = r.json()['prompt_id']
        mark('  已入队 prompt_id=%s' % pid)
        hist = wait_history(pid, jid)
        saved = pick_saved(hist)
        if not saved:
            raise RuntimeError('任务结束但没找到产出文件')
        # 采样期间没来得及看到取消（pct 没变就不会探），出片前再问一次：
        # 取消之后还把几百 MB 成品传回去，纯属白花带宽和磁盘 IO。
        if state(jid, {}):
            raise Cancelled('任务已被网页取消')
        img = comfy('GET', '/view', params={
            'filename': saved['filename'],
            'subfolder': saved.get('subfolder', ''),
            'type': saved.get('type', 'output'),
        }, timeout=600)
        if not img.ok:
            raise RuntimeError('取回成品失败 HTTP %s' % img.status_code)
        up = ib('POST', '/agent/job/%s/result?ext=png' % jid,
                data=img.content, headers={'Content-Type': 'image/png'}, timeout=600)
        if not up.ok:
            raise RuntimeError('回传成品失败 HTTP %s %s' % (up.status_code, up.text[:200]))
        mark('  完成 %.2f MB / %.1fs' % (len(img.content) / 1048576, time.time() - t))
    except Cancelled as e:
        # 用户主动取消：服务端已经是 cancelled 终态，别再写 failed 覆盖它，
        # 也别把它算成 worker 故障（那会让看门狗提前收工）。
        mark('  已取消：%s' % e)
        try:
            free_comfy('cancel')
        except Exception:
            pass
    except Exception as e:
        # process_* 自己吞了异常，handle_one 收不到，_FAILED 也就永远不置位，
        # 会话会空转到 MAX_RUNTIME_S。这里显式标记一下，让看门狗提前收工。
        _FAILED[0] = True
        mark('  失败：%s' % e)
        # 失败后立刻把已加载模型清掉，否则下一单会在几秒内 VRAM grow failed。
        try:
            free_comfy('fail')
        except Exception:
            pass
        detail = (str(e)[:300] + chr(10) + diag_text()
                  + chr(10) + '--- comfy.log ---' + chr(10) + comfy_tail())
        state(jid, {'status': 'failed', 'error': detail[:1800]})


# ---------------------------------------------------------------- 主循环

# H3 的架构级面积帽：短边 768px、长宽乘积 <= 768x1344（约 1.03MP）。
# 超了不是变慢，是直接出问题。视频档的 megapixels 档位本来就在帽内，
# 这里当安全网用。
H3_AREA_CAP = 768 * 1344

# T4 上帧数是最直接的成本项（耗时跟帧数线性）。124 帧实测 203s/步 = 27 分钟，
# 必然撞 1800s 超时；73 帧（3 秒）配合 4 步能落进 5-8 分钟。要更长改这个上限。
MAX_VIDEO_FRAMES = int(os.environ.get('MAX_VIDEO_FRAMES', '192'))


def snap_frames(seconds):
    """H3 的帧数走 17k+5 网格（24fps）。3 秒 → 73 帧；5 秒 → 124 帧。

    超过 MAX_VIDEO_FRAMES 就向下取到网格内的最大合法值，不再往上爬。
    """
    f = max(5, int(round(float(seconds or 3) * 24)))
    n = 17 * int(math.ceil((f - 5) / 17.0)) + 5
    if n > MAX_VIDEO_FRAMES:
        n = 17 * int(math.floor((MAX_VIDEO_FRAMES - 5) / 17.0)) + 5
    return max(22, n)


def clean_prompt(t):
    """去掉围栏代码块标记与首尾空白。围栏字符用 chr(96) 拼，免得源码里出现三连反引号。"""
    t = (t or '').strip()
    fence = chr(96) * 3
    if t.startswith(fence):
        t = t[len(fence):]
        nl = t.find('\n')
        if -1 < nl < 20:
            t = t[nl + 1:]
    if t.rstrip().endswith(fence):
        t = t.rstrip()[:-len(fence)]
    return t.strip()


def system_for(preset_id):
    return VIDEO_SYSTEM if preset_id == VIDEO_PRESET else IMAGE_SYSTEM


def llm_rewrite(system, text, max_tokens=1600, temperature=0.7, tries=2):
    """调云端 /api/llm/chat；免费模型偶发空正文，重试一次再放弃。"""
    last = None
    for i in range(max(1, tries)):
        try:
            return _llm_rewrite_once(system, text, max_tokens, temperature)
        except Exception as e:
            last = e
            if i + 1 < tries:
                mark('提示词优化失败，2s 后重试：%s' % str(e)[:160])
                time.sleep(2)
    raise last


def _llm_rewrite_once(system, text, max_tokens=1600, temperature=0.7):
    """单次请求：调云端 /api/llm/chat（OpenRouter 直连）写成稿提示词。"""
    r = requests.post(IB_BASE + '/api/llm/chat',
                      headers={'Authorization': 'Bearer ' + PC_TOKEN,
                               'Content-Type': 'application/json'},
                      json={'messages': [
                                {'role': 'system', 'content': system},
                                {'role': 'user', 'content': text}],
                            'max_tokens': max_tokens, 'temperature': temperature},
                      timeout=180, stream=True)
    if not r.ok:
        raise RuntimeError('提示词服务 HTTP %s %s' % (r.status_code, r.text[:300]))
    buf = ''
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if not payload or payload == '[DONE]':
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        ch = ev.get('choices') or []
        if ch and ch[0].get('delta', {}).get('content'):
            buf += ch[0]['delta']['content']
    out = clean_prompt(buf)
    if not out:
        raise RuntimeError('提示词服务没有返回内容')
    return out


def prepare_video(work, jid):
    """把用户一句话写成成稿提示词，回写站点等确认。一律走云端 OpenRouter。"""
    job = work.get('job') or {}
    # prepare 阶段只负责写提示词，视频档和文生图档都能接（按预设选 system）。
    # 真正出片由 render 阶段按能力分流，别在写词这一步就把别的预设判死。
    pid = job.get('presetId')
    if pid not in CAPS_IDS:
        release_to_local(jid, 'prepare', pid)
        return
    # 素材齐了但文字留空是允许的（网页上写得很清楚），空着就直接判死会让用户
    # 等完冷启动只收到一句「没收到画面描述」。给一句默认描述让模型照预设扩写。
    text = (job.get('text') or '').strip() or DEFAULT_TEXT

    # 图片档不扩写：即使走到旧 prepare 路径，也直接原话排到出图。
    if is_image_pid(pid):
        state(jid, {'status': 'render_queued', 'prompt': text, 'pct': 50,
                    'stage': 'queued', 'msg': '原话直出，排队出图',
                    'needsReview': False, 'pendingAction': 'render'})
        return

    mark('任务 %s 写提示词：%s' % (jid, text[:50]))
    state(jid, {'stage': 'chat', 'pct': 20, 'msg': '云端正在写提示词…'})
    t0 = time.time()
    try:
        system = (job.get('presetSystem') or system_for(pid)) + I2V_ADAPT
        prompt = llm_rewrite(system, text,
                             max_tokens=int(job.get('presetMaxTokens') or 1600),
                             temperature=float(job.get('presetTemperature') or 0.7))
        mark('  提示词就绪 %d 字符 / %.1fs' % (len(prompt), time.time() - t0))
        # 2026-11-30 air：不再人工确认，提示词生成后直接排到出片。
        state(jid, {'status': 'render_queued', 'prompt': prompt, 'pct': 50,
                    'stage': 'queued',
                    'msg': '提示词已生成（%d 字符），自动排队出片' % len(prompt),
                    'needsReview': False, 'pendingAction': 'render'})
    except Exception as e:
        mark('  写提示词失败：%s' % e)
        detail = (str(e)[:300] + chr(10) + diag_text()
                  + chr(10) + '--- comfy.log ---' + chr(10) + comfy_tail())
        state(jid, {'status': 'failed', 'error': detail[:1800]})



def comfy_tail(n=18):
    """取 comfy.log 尾部若干行，拼进 error 上报。

    interactive session 的容器日志用户翻不到，所以失败时把关键上下文
    （补丁有没有装、VAE 有没有被 Requested、OOM 的确切数字）塞进 error，
    从中转站的 /api/job 就能直接读到。
    """
    try:
        p = Path(comfy_log_path())
        lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
        keep = [l for l in lines[-400:]
                if any(k in l for k in ('qf_native', 'Requested to load',
                                        'loaded completely', 'loaded partially',
                                        'OOM', 'memory', 'manual cast',
                                        'dtype', 'QuantFunc', 'Traceback',
                                        'Error', 'error',
                                        # 引擎侧的错误、自报释放量、内部 VRAM 账本
                                        'VRAM grow', 'qf_patch', 'VAE load device',
                                        'pinned', 'VRAM ledger', 'memory_required',
                                        'engine hold', 'qf_unload', 'retire',
                                        'qf_latent'))]
        return '\n'.join(keep[-n:])
    except Exception:
        return ''


def diag_text():
    return ('[diag] DIT=%s TE=%s twoStage=%s patch=%s'
            % (H3_DIT, H3_TE_MODE, H3_TWO_STAGE, 'yes'))


def free_comfy(why=''):
    """把已加载模型（含 QuantFunc 引擎会话）全部卸掉，给下一单干净起点。

    2026-12-04 实测：上一单在采样末尾报错后，引擎那 11.88GB 还挂在卡上，
    下一单提交 4 秒就 `VRAM grow failed: 778520576 bytes`——778MB 都分不出来。
    所以每单开头和失败后都主动 /free 一次，别让坏状态串到下一单。
    """
    try:
        r = comfy('POST', '/free',
                  json={'unload_models': True, 'free_memory': True}, timeout=120)
        mark('  /free(%s) -> HTTP %s' % (why or '-', r.status_code))
        return r.ok
    except Exception as e:
        mark('  /free(%s) 异常：%s' % (why or '-', e))
        return False


def engine_unload_comfy(tag, jid):
    """提交一张极小的图，在 ComfyUI 进程内直接调 QuantFunc 引擎 unload_vram。"""
    graph = {'qf1': {'class_type': 'QFEngineUnload',
                     'inputs': {'tag': 'stage-%s' % tag}}}
    try:
        rr = comfy('POST', '/prompt', json={'prompt': graph, 'client_id': 'kaggle-b'}, timeout=60)
        if not rr.ok:
            mark('  QFEngineUnload 提交被拒 %s: %s' % (rr.status_code, rr.text[:300]))
            return False
        pid = rr.json()['prompt_id']
        wait_history(pid, jid)
        # 立刻把节点写进 comfy.log 的 resident/freed/retire 行转到主日志，
        # 不等 60 秒的巡检线程——这是判断引擎到底有没有松手的唯一硬证据。
        dump_comfy_health(getattr(_TLS, 'base', COMFY))
        mark('  QFEngineUnload 已执行')
        return True
    except Exception as e:
        mark('  QFEngineUnload 异常：%s' % e)
        return False
    finally:
        # 节点失败也要把已写出的 [qf_unload] 行转出来，否则又是盲测
        try:
            dump_comfy_health(getattr(_TLS, 'base', COMFY))
        except Exception:
            pass


def split_vae_stages(api, tag):
    """把完整图拆成「只采样」和「只解码」两份——原始方案，v129 正在验证。

    采样段已能跑通（QFSaveLatent 绕过上游 NestedTensor 的 contiguous 问题）。
    2026-12-04 只证伪了阶段边界的 ComfyUI /free：14241 -> 14241，释放 0MB。
    原因是执行期 clone 的卸载走 detach(unpatch_all=False)，而 QFModelPatcher
    只有 unpatch_all=True 才调引擎 unload_vram。v129 在阶段边界加了一张
    QFEngineUnload 小图，直接从插件 _PIPELINE_CACHE 取 handle 卸载。
    """
    a1 = json.loads(json.dumps(api))          # deep copy
    samples_src = ((a1.get('122') or {}).get('inputs') or {}).get('samples')
    if not samples_src:
        return api, None                       # 结构不符就不拆，走原子流程

    lat_name = 'h3lat_%s.latent' % tag
    # 用自带的 QFSaveLatent / QFLoadLatent，不走上游 SaveLatent：
    # 上游那行 .contiguous() 打补丁都压不住（2026-12-04 实测），而自带节点
    # 直接把 sampler 吐出的原始对象 torch.save 下来，音视频两条流都不丢。
    a1['200'] = {'class_type': 'QFSaveLatent',
                 'inputs': {'samples': samples_src, 'filename_prefix': lat_name}}
    # 阶段1 必须留 119：136（Ref2VA）要用 video VAE 编码参考图。
    # fp16 video VAE 实际 5.21GB，11.88 + 5.21 = 17.1 > 14.56，ComfyUI 会在
    # DiT 上卡时把 VAE 挤掉（实测 full load: False），够跑，只是别指望同驻。
    # 只摘掉音频 VAE 和整条解码链，那才是压垮显存的 120+121+122。
    for k in ('120', '121', '122', '130', '92'):
        a1.pop(k, None)

    a2 = {'201': {'class_type': 'QFLoadLatent', 'inputs': {'latent': lat_name}}}
    for k in ('119', '120', '121', '122', '130', '92'):
        if k in api:
            a2[k] = json.loads(json.dumps(api[k]))
    a2['122']['inputs']['samples'] = ['201', 0]
    if '121' in a2:
        a2['121']['inputs']['samples'] = ['201', 0]
    return a1, a2


def process_video(work, tpl, jid):
    job = work.get('job') or {}
    pid = job.get('presetId')
    # 只渲染自己发布过的视频预设。原来用 `pid not in CAPS_IDS` 判定，而 CAPS_IDS
    # 在 v136 里是站点全部 cloud 预设 —— 任何第三方 cloud 预设都会被套上 H3
    # ref2va 模板出片，用错模型还静默成功。
    if work.get('action') != 'render' or is_image_pid(pid) or pid not in OWN_PRESET_IDS:
        release_to_local(jid, work.get('action'), pid)
        return
    raw = (job.get('text') or '').strip()
    # 一句话都没有也给个起点：下面的兜底会把短提示词再过一遍 OpenRouter，
    # 总比直接判失败强（这条路径以前是死胡同）。
    prompt = (job.get('prompt') or raw).strip() or DEFAULT_TEXT
    if not prompt:
        state(jid, {'status': 'failed', 'error': '没收到提示词'})
        return

    # 视频档同样的兜底：任何路径直接排到 render，也不让原话进 ComfyUI
    if prompt == raw or len(prompt) < 40:
        try:
            mark('任务 %s 兜底优化提示词（原样 %d 字）' % (jid, len(prompt)))
            state(jid, {'stage': 'chat', 'pct': 8, 'msg': '云端正在优化提示词…'})
            t_llm = time.time()
            prompt = llm_rewrite(system_for(job.get('presetId')), prompt)
            mark('  已优化为 %d 字 / %.1fs' % (len(prompt), time.time() - t_llm))
        except Exception as e:
            state(jid, {'status': 'failed',
                        'error': '提示词优化失败（云端 OpenRouter）：%s' % str(e)[:300]})
            return
    media = job.get('media') or []
    IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp')
    VID_EXT = ('.mp4', '.webm', '.mov', '.mkv', '.avi', '.m4v')
    img = next((m for m in media if m.get('slot') == 'image'
                or str(m.get('name', '')).lower().endswith(IMG_EXT)), None)
    vid = next((m for m in media if m.get('slot') == 'video'
                or str(m.get('name', '')).lower().endswith(VID_EXT)), None)
    if not img and not vid:
        state(jid, {'status': 'failed', 'error': '这个预设需要首帧图或参考视频'})
        return

    mp = float(os.environ.get('VIDEO_MP', '0')) or float(job.get('megapixels') or 0.4)
    sec = float(os.environ.get('VIDEO_SECONDS', '0')) or float(job.get('seconds') or 5)
    frames = snap_frames(sec)
    inp = Path(COMFY_DIR, 'input')
    inp.mkdir(parents=True, exist_ok=True)
    src_bytes = 0
    # 双实例 video/video 模式下两个线程共用同一个 COMFY_DIR/input，
    # 固定文件名 first_frame.png 会被并发的第二单直接覆盖——而且不报错，
    # 只会静默出错图。改成按 jid 带 tag 的文件名，每单各写各的。
    tag = re.sub(r'[^\w-]', '', str(jid))[:24] or 'vid'
    frame_name = 'first_frame_%s.png' % tag
    if img:
        r = requests.get(IB_BASE + img['url'], timeout=180)
        r.raise_for_status()
        src_bytes = len(r.content)
        (inp / frame_name).write_bytes(r.content)
    else:
        # needs=video 的预设（曲艺等）云端没有视频参考支路，抽首帧当 FL2VA 输入
        ext = Path(str(vid.get('name') or 'ref.mp4')).suffix.lower() or '.mp4'
        vp = Path(WORK_DIR, 'ref_video_%s%s' % (tag, ext))
        r = requests.get(IB_BASE + vid['url'], timeout=600)
        r.raise_for_status()
        src_bytes = len(r.content)
        vp.write_bytes(r.content)
        out = inp / frame_name
        try:
            cp = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(vp),
                                 '-frames:v', '1', str(out)],
                                capture_output=True, timeout=180)
            if cp.returncode != 0 or not out.exists():
                raise RuntimeError((cp.stderr or b'').decode('utf-8', 'replace')[:200])
        except FileNotFoundError:
            raise RuntimeError('云端没有 ffmpeg，参考视频素材暂不可用')
        mark('  参考视频已抽首帧（%.1f MB）' % (vp.stat().st_size / 1048576))

    # 出片尺寸：只喂一张图（或视频抽出来的首帧）时，比例必须跟素材一致。
    # 站点给的 aspect 只有 8 档固定值，窄一点/宽一点的素材会被掰成 1:1 或 3:4。
    src_w, src_h = probe_pixels(inp / frame_name)
    exact = size_from_pixels(src_w, src_h, mp)
    aspect = job.get('aspect')
    if exact and (img or not aspect):
        w, h = exact
        size_note = '跟素材 %d×%d 同比例' % (src_w, src_h)
    else:
        w, h = image_size(aspect, mp)
        # H3 的 VAE 按 2x2 patch 解码，latent 必须是偶数 → 像素尺寸要对齐到 32
        w = max(256, int(round(w / 32.0)) * 32)
        h = max(256, int(round(h / 32.0)) * 32)
        size_note = '按档位 %s' % (str(aspect or '1:1').split(' ')[0])

    api = json.loads(json.dumps(tpl))
    api['136']['inputs'].update({'prompt': prompt, 'width': w, 'height': h, 'length': frames})
    if '150' in api:
        api['150']['inputs']['image'] = frame_name
    fixed_seed = os.environ.get('VIDEO_SEED', '').strip()
    api['129']['inputs']['noise_seed'] = int(fixed_seed) if fixed_seed else random.randint(1, 10 ** 15)
    api['92']['inputs']['filename_prefix'] = 'h3-cloud/' + tag

    mark('任务 %s  %dx%d（%s）  %d 帧(%.1fs)  素材 %.2fMB'
         % (jid, w, h, size_note, frames, frames / 24.0, src_bytes / 1048576))
    state(jid, {'status': 'rendering', 'stage': 'submit', 'pct': 10,
                'msg': '云端出片 %dx%d（%s）/ %d 帧 / %s 步'
                       % (w, h, size_note, frames,
                          (api.get('124') or {}).get('inputs', {}).get('steps', '?'))})
    try:
        t = time.time()
        # 每单先清一次：上一单失败后引擎可能还占着 11.88GB，
        # 不清的话这一单提交几秒就会 VRAM grow failed。
        free_comfy('pre')
        # QuantFunc 必须两阶段（见 split_vae_stages 里的说明）；其他 DiT 走原子流程
        stage1, stage2 = (split_vae_stages(api, tag)
                          if (H3_DIT == 'qf' and H3_TWO_STAGE) else (api, None))
        rr = comfy('POST', '/prompt', json={'prompt': stage1, 'client_id': 'kaggle-b'}, timeout=60)
        if not rr.ok:
            raise RuntimeError('提交被拒 %s: %s' % (rr.status_code, rr.text[:600]))
        pid = rr.json()['prompt_id']
        mark('  已入队(采样) prompt_id=%s' % pid)

        if stage2 is None:
            hist = wait_history(pid, jid)
        else:
            wait_history(pid, jid)
            # ── 阶段边界：引擎级卸载 + nvidia-smi 硬验收 ────────────
            # /free 实测释放 0MB：ComfyUI 执行期 clone 用 detach(unpatch_all=False)，
            # 那条路径不会碰 QuantFunc 引擎显存。所以先走 QFEngineUnload 直接调
            # 引擎 unload_vram，/free 只负责清 ComfyUI 自己那部分。
            # 没降够就直接失败，不进 VAE 干等 OOM。
            used_before = gpu_used_mb()
            # 关键：不能只靠 /free（实测释放 0MB）。先在 ComfyUI 进程内
            # 直接调 QuantFunc 引擎的 unload_vram，这是原方案之前缺的一环。
            ok_engine = engine_unload_comfy(tag, jid)
            free_comfy('stage')
            time.sleep(5)
            used_after = gpu_used_mb()
            freed = (used_before - used_after) if (used_before > 0 and used_after > 0) else -1
            mark('  显存占用 %s MB -> %s MB（释放 %s MB，引擎卸载提交=%s）'
                 % (used_before, used_after, freed if freed >= 0 else '?', ok_engine))
            if used_before > 0 and used_after > 0 and freed < 8000:
                raise RuntimeError(
                    '引擎级卸载后 DiT 仍未让位：采样后 %d MB，卸载后 %d MB，只降 %d MB。'
                    '详见 comfy.log 的 [qf_unload] 行（resident/freed 实测值）'
                    % (used_before, used_after, freed))
            lat = 'h3lat_%s.latent' % tag
            # src 必须跟这个线程实际在用的 ComfyUI 实例的 --output-directory
            # 对齐（_TLS.outdir，由 worker_loop/consumer_loop 设置），不是固定
            # 的 ComfyUI/output——单实例是 WORK_DIR/output，双实例是
            # output-video / output-image，三者都不是这里原来写死的路径。
            src = Path(getattr(_TLS, 'outdir', WORK_DIR + '/output'), lat)
            dst = Path(COMFY_DIR, 'input', lat)
            if not src.exists():
                # v132：把目录里真实文件名列出来，一眼看出是双后缀还是路径错
                listing = (', '.join(sorted(p.name for p in src.parent.glob('h3lat*')))
                           if src.parent.exists() else '(目录不存在)')
                raise RuntimeError('采样跑完但没找到 latent：%s（实际 h3lat*: %s）'
                                   % (src, listing or '(空)'))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            mark('  latent %.1fMB 已转到 input，提交解码'
                 % (src.stat().st_size / 1048576))
            rr = comfy('POST', '/prompt', json={'prompt': stage2, 'client_id': 'kaggle-b'},
                       timeout=60)
            if not rr.ok:
                raise RuntimeError('解码提交被拒 %s: %s' % (rr.status_code, rr.text[:600]))
            pid = rr.json()['prompt_id']
            mark('  已入队(解码) prompt_id=%s' % pid)
            hist = wait_history(pid, jid)

        saved = pick_saved(hist)
        if not saved:
            raise RuntimeError('任务结束但没找到产出文件')
        # 同出图：采样期间没探到取消的话，出片前再确认一次，别白传几百 MB
        if state(jid, {}):
            raise Cancelled('任务已被网页取消')
        f = comfy('GET', '/view', params={
            'filename': saved['filename'],
            'subfolder': saved.get('subfolder', ''),
            'type': saved.get('type', 'output'),
        }, timeout=1800)
        if not f.ok:
            raise RuntimeError('取回成品失败 HTTP %s' % f.status_code)
        up = ib('POST', '/agent/job/%s/result?ext=mp4' % jid,
                data=f.content, headers={'Content-Type': 'video/mp4'}, timeout=1800)
        if not up.ok:
            raise RuntimeError('回传成品失败 HTTP %s %s' % (up.status_code, up.text[:200]))
        mark('  完成 %.2f MB / %.1fs' % (len(f.content) / 1048576, time.time() - t))
    except Cancelled as e:
        mark('  已取消：%s' % e)
        try:
            free_comfy('cancel')
        except Exception:
            pass
    except Exception as e:
        # process_* 自己吞了异常，handle_one 收不到，_FAILED 也就永远不置位，
        # 会话会空转到 MAX_RUNTIME_S。这里显式标记一下，让看门狗提前收工。
        _FAILED[0] = True
        mark('  失败：%s' % e)
        # 失败后立刻把已加载模型清掉，否则下一单会在几秒内 VRAM grow failed。
        try:
            free_comfy('fail')
        except Exception:
            pass
        detail = (str(e)[:300] + chr(10) + diag_text()
                  + chr(10) + '--- comfy.log ---' + chr(10) + comfy_tail())
        state(jid, {'status': 'failed', 'error': detail[:1800]})


def pending_plan():
    """问站点：队列里现在待办的是图档还是视频档。

    冷启动时模型还没下，但队列已经在那儿了（用户点「立即生成」时就会先入队），
    所以可以按这个只下需要的那一套：视频 39.14 GB / 图 17.33 GB，而不是 56.7 GB。
    """
    try:
        r = ib('GET', '/agent/plan', timeout=25)
        if r.ok:
            d = r.json() or {}
            return {'image': int(d.get('image') or 0),
                    'video': int(d.get('video') or 0),
                    'total': int(d.get('total') or 0)}
    except Exception as e:
        mark('问队列档位失败：%s' % str(e)[:160])
    return None


# ComfyUI 的精度决策和 offload 情况只写在 comfy.log 里，本地看不到。T4 上这些行
# 决定 3 倍速度，所以跑单期间每 60 秒把新增的关键行转出来（只转增量，不重复）。
_LOG_POS = {}
_LOG_KEYS = ('manual cast', 'model weight dtype', 'loaded partially', 'lowvram',
             'Total VRAM', 'out of memory', 'OOM', 'using pytorch attention',
             'using split attention',
             # QuantFunc 引擎是按 SM 架构现下的，装没装上看这几行
             'qf_native', 'QuantFunc', 'still downloading',
             # 卸载/加载轨迹：判断解码前 DiT 有没有让位
             'Unloading', 'loaded completely', 'loaded partially',
             'Requested to load', 'model_management',
             # v130：引擎卸载的 resident/freed 实测值必须实时转到主日志，
             # 不然失败时只看得到「释放 0 MB」，不知道引擎到底报了什么。
             'qf_unload', 'retire', 'qf_latent')


def dump_comfy_health(base):
    port = base.rsplit(':', 1)[-1]
    name = 'comfy.log' if port == str(PORT) else 'comfy-%s.log' % port
    path = Path(WORK_DIR, name)
    try:
        pos = _LOG_POS.get(port, 0)
        size = path.stat().st_size
        if size <= pos:
            return
        with open(path, 'rb') as f:
            f.seek(pos)
            chunk = f.read().decode('utf-8', 'replace')
            _LOG_POS[port] = f.tell()
    except Exception:
        return
    for line in chunk.splitlines():
        if any(k in line for k in _LOG_KEYS):
            mark('  [comfy/%s] %s' % (port, line.strip()[:150]))


def log_comfy_precision(base):
    dump_comfy_health(base)


# 有单跑失败就把空闲阈值提前，5 轮内没新单就收工。
# 否则一次失败后会话还要空转 80 轮（20 分钟）才退，改完配置想重推只能去网页手动停。
_FAILED = [False]


def handle_one(work, tpls, base, tag):
    """跑一个单子。异常就地兜住——双线程时一个挂掉不能带崩另一个。

    另起一个 daemon 线程每 60 秒把 comfy.log 的增量关键行转出来，
    否则跑 20 分钟也不知道它是在 fp32 慢跑还是在 offload 抖动。
    """
    job = work.get('job') or {}
    stop = threading.Event()

    def _watch():
        while not stop.wait(60):
            try:
                dump_comfy_health(base)
            except Exception:
                pass

    threading.Thread(target=_watch, daemon=True).start()
    ok = True
    try:
        process(work, tpls)
    except Exception as e:
        mark('[%s] 处理异常：%s' % (tag, e))
        state(job.get('id'), {'status': 'failed', 'error': str(e)[:600]})
        ok = False
        _FAILED[0] = True
    finally:
        stop.set()
    try:
        dump_comfy_health(base)
    except Exception:
        pass
    return ok


def worker_loop(tpls, base, caps, tag='main', outdir=None, gpu_index='0'):
    """单实例模式：自己领单自己跑。"""
    _TLS.base = base
    # latent 查找、显存验收都要按这个线程实际跑在哪个实例/卡上来定，
    # 不能硬编码或瞎猜——阶段 0 默认单实例，outdir/gpu_index 都是 GPU0。
    _TLS.outdir = outdir or (WORK_DIR + '/output')
    _TLS.gpu_index = gpu_index
    idle = 0
    done = 0
    last_active = time.time()
    while time.time() - T0 < MAX_RUNTIME_S:
        if time.time() - last_active > IDLE_TIMEOUT_S:
            mark('[%s] 已 %d 秒没有活干，收工' % (tag, IDLE_TIMEOUT_S))
            break
            break
        try:
            r = ib('GET', '/agent/jobs?wait=15&caps=' + caps_query(caps), timeout=40)
        except Exception as e:
            mark('[%s] 轮询异常：%s' % (tag, e))
            time.sleep(3)
            continue
        if r.status_code == 401:
            raise RuntimeError('PC_TOKEN 被拒，检查 Kaggle Secrets')
        # 204 = 服务端长轮询超时、没活。也算一轮空闲，否则会空转到 MAX_RUNTIME_S。
        if r.status_code == 204:
            idle += 1
            mark('[%s] 空闲 %d/%d 轮（HTTP 204）' % (tag, idle, IDLE_ROUNDS))
            if idle >= (5 if _FAILED[0] else IDLE_ROUNDS):
                mark('[%s] 队列连续空 %d 轮，收工' % (tag, idle))
                break
            continue
        if r.status_code != 200:
            mark('[%s] 轮询 HTTP %s' % (tag, r.status_code))
            time.sleep(3)
            continue

        data = {}
        try:
            data = r.json() or {}
        except ValueError:
            pass
        if data.get('needPresets'):
            publish_presets()
        work = data.get('work')
        if not work:
            idle += 1
            if idle >= (5 if _FAILED[0] else IDLE_ROUNDS):
                mark('[%s] 队列连续空 %d 轮，收工' % (tag, idle))
                break
            continue
        idle = 0
        last_active = time.time()
        handle_one(work, tpls, base, tag)
        last_active = time.time()
        done += 1
    return done


def consumer_loop(q, tpls, base, tag, sem=None, outdir=None, gpu_index='0',
                  switch_cb=None):
    """槽位消费者：从自己的队列取单；预设不匹配时先换模型再跑。

    v136 起队列按槽位分，不再按图像/视频分。producer 只挑空闲槽位，
    这样「两个槽位一开始都在生视频，后面来了生图单」也能接：consumer 会把
    其中一个槽位重新准备成图像模型并重启该端口的 ComfyUI。
    """
    _TLS.base = base
    _TLS.outdir = outdir or (WORK_DIR + '/output')
    _TLS.gpu_index = gpu_index
    done = 0
    last_active = time.time()

    def _drain(why):
        """退出前把队列里已经交到手上的单回 failed，别让它挂到 producer 收工。"""
        while True:
            try:
                leftover = q.get_nowait()
            except queue.Empty:
                return
            if leftover is None:
                q.task_done()
                continue
            jb = leftover.get('job') or {}
            mark('[%s] %s，未执行的单 %s 回 failed' % (tag, why, jid_short(jb.get('id'))))
            state(jb.get('id'), {'status': 'failed',
                                 'error': 'worker 收工（%s），该单未执行' % why})
            q.task_done()

    while True:
        # consumer 也要看门狗：producer 收工时往 maxsize=1 的队列里放哨兵，
        # 队列满会超时丢掉，consumer 就永远等不到 None，一直空转到 MAX_RUNTIME_S。
        # 用 CONSUMER_IDLE_S（比 producer 长 3 倍）：正常流程里 producer 一定先收工，
        # 这里只是丢哨兵的保险；设得跟 producer 一样长会让没接到活的槽位自己退出。
        if time.time() - last_active > CONSUMER_IDLE_S:
            mark('[%s] 已 %d 秒没有活干，收工' % (tag, CONSUMER_IDLE_S))
            _drain('空闲超时')
            break
        try:
            work = q.get(timeout=25)
        except queue.Empty:
            if time.time() - T0 >= MAX_RUNTIME_S:
                _drain('运行超时')
                break
            continue
        if work is None:          # 哨兵：producer 收工了
            q.task_done()
            break
        try:
            pid = (work.get('job') or {}).get('presetId')
            if switch_cb is not None:
                tpls = switch_cb(pid, tpls, work.get('action'))
            handle_one(work, tpls, base, tag)
        except Exception as e:
            mark('[%s] 消费异常：%s' % (tag, e))
            jb = work.get('job') or {}
            state(jb.get('id'), {'status': 'failed', 'error': str(e)[:600]})
            _FAILED[0] = True
        last_active = time.time()
        q.task_done()
        done += 1
        if sem is not None:
            sem.release()
    mark('[%s] 退出，处理 %d 单' % (tag, done))
    return done


def any_slot_busy(sems):
    """有没有槽位正在干活。

    sem 的 _value 是剩余许可数，0 表示被 consumer 占着在渲染。读不到就保守当「忙」，
    宁可多等一会儿也绝不把正在跑的单判成空闲。渲染一条 8 秒片要 20 分钟，
    空闲计时器要是把它算进去，会在片子跑一半时收工。
    """
    for sem in (sems or {}).values():
        if sem is None:
            continue
        try:
            if sem._value == 0:
                return True
        except Exception:
            return True
    return False


def acquire_idle_slot(pid, sems, slot_state, boot_done=None, wait_s=600, on_wait=None):
    """挑一个空槽；优先当前模型已经匹配的槽，避免无谓换模型。

    顺序：活着的匹配槽 → 活着的其它槽 → 死掉的槽。死槽放最后是因为 switch_for()
    见到 dead 会重新 prepare + 重启 ComfyUI，等于给一次自愈机会；但不能让它优先，
    否则一次 HF 下载抖动就会把单子全塞给一个起不来的槽位。
    启动失败的槽位（sems 永远不 release）自然拿不到。
    等待上限覆盖冷启动：两个槽位都在跑 8 秒片时，第三单本来就该等，
    等不到不该判失败 —— 由调用方退回队列。

    on_wait：第一次发现「一个空槽都没有」时调一次。领单是原子的，单子已经被标成
    rendering，但此刻并没有任何显卡在跑它 —— 不说一声的话，页面上这一单会一直
    显示「生成中」，用户以为在出片，其实是在排队等槽位。
    """
    want = kind_for_pid(pid)
    alive = [sid for sid, st in slot_state.items() if not st.get('dead')]
    dead = [sid for sid, st in slot_state.items() if st.get('dead')]
    order = ([s for s in alive if slot_state[s].get('kind') == want]
             + [s for s in alive if slot_state[s].get('kind') != want]
             + [s for s in dead if slot_state[s].get('kind') == want]
             + [s for s in dead if slot_state[s].get('kind') != want])
    if not order:
        return None, None          # 一个槽位都没有，别干等 10 分钟
    deadline = time.time() + wait_s
    told = False
    while True:
        for sid in order:
            sem = (sems or {}).get(sid)
            if sem is not None and sem.acquire(blocking=False):
                return sid, sem
        if not told:
            told = True
            if on_wait is not None:
                try:
                    on_wait()
                except Exception:
                    pass
        # 还在冷启动（下载权重 / 起 ComfyUI）就别急着判超时
        if time.time() >= deadline and (boot_done is None or boot_done.is_set()):
            return None, None
        time.sleep(1)


def producer_loop(slot_queues, caps, sems=None, slot_state=None,
                  boot_done=None, all_done=None):
    """唯一领单者；v136 改为按槽位派活。

    抢单仍是单线程，结构上不可能重复。区别是单不再绑定 kind：任何一个空槽
    都能接，接完由 consumer 决定要不要换权重。这样两个槽位都在跑视频时，
    后面的图像单不会被卡死。
    """
    idle = 0
    last_active = time.time()
    slot_state = slot_state or {}
    slot_wait_fails = {}
    while time.time() - T0 < MAX_RUNTIME_S:
        if all_done is not None and all_done.is_set():
            mark('[producer] 所有实例已退出，收工')
            break
        if not caps:
            time.sleep(5)
            continue
        booting = boot_done is not None and not boot_done.is_set()
        # 「空闲」的定义是：既没领到单，也没有槽位在渲染。只看 last_active 的话，
        # 一条 20 分钟的 8 秒片会让 producer 在第 5 分钟就判「没活干」收工 —— 片子
        # 不会死（哨兵等 consumer 跑完），但这个会话就白瞎了，后面排着的单得重付
        # 6.5 分钟冷启动。所以有槽位在忙就把计时器按住。
        busy = any_slot_busy(sems)
        if busy:
            last_active = time.time()
            idle = 0
        elif not booting and time.time() - last_active > IDLE_TIMEOUT_S:
            mark('[producer] 已 %d 秒没有活干，收工' % IDLE_TIMEOUT_S)
            break
        held = False
        sem = None
        try:
            try:
                r = ib('GET', '/agent/jobs?wait=15&caps=' + caps_query(caps),
                       timeout=40)
            except Exception as e:
                mark('[producer] 轮询异常：%s' % e)
                time.sleep(3)
                continue
            if r.status_code == 401:
                raise RuntimeError('PC_TOKEN 被拒，检查 Kaggle Secrets')
            if r.status_code == 204:
                if not booting and not busy:
                    idle += 1
                if idle >= (5 if _FAILED[0] else IDLE_ROUNDS):
                    mark('[producer] 队列连续空 %d 轮，收工' % idle)
                    break
                continue
            if r.status_code != 200:
                mark('[producer] 轮询 HTTP %s' % r.status_code)
                time.sleep(3)
                continue

            data = {}
            try:
                data = r.json() or {}
            except ValueError:
                pass
            if data.get('needPresets'):
                publish_presets()
            work = data.get('work')
            if not work:
                if not booting and not busy:
                    idle += 1
                if idle >= (5 if _FAILED[0] else IDLE_ROUNDS):
                    mark('[producer] 队列连续空 %d 轮，收工' % idle)
                    break
                continue

            job = work.get('job') or {}
            pid = job.get('presetId')
            sid, sem = acquire_idle_slot(
                pid, sems, slot_state, boot_done,
                on_wait=lambda: state(job.get('id'), {
                    'stage': 'queued', 'pct': 5,
                    'msg': '已接单，等空槽（两个实例都在忙）'}))

            if sid is None:
                # 两个槽位都在忙（8 秒片一条就要 20 分钟）时，第三单本来就该排队，
                # 不该判失败 —— 退回队列让下一轮再领。同一单最多退 3 次，
                # 免得槽位永远起不来时无限领-退。
                n = slot_wait_fails.get(job.get('id'), 0) + 1
                slot_wait_fails[job.get('id')] = n
                if n >= 3:
                    mark('[producer] 连续 %d 次等不到空槽，%s 回失败'
                         % (n, jid_short(job.get('id'))))
                    state(job.get('id'), {'status': 'failed',
                                          'error': '云端两个实例持续忙碌，等了 3 轮仍没有空槽'})
                else:
                    mark('[producer] 暂时没有空槽，%s 退回队列（第 %d 次）'
                         % (jid_short(job.get('id')), n))
                    state(job.get('id'), {
                        'status': 'queued' if work.get('action') == 'prepare' else 'render_queued',
                        'stage': 'queued', 'pct': 50,
                        'msg': '云端两个实例都在忙，这一单继续排队（第 %d 次）' % n,
                    })
                continue
            held = True
            idle = 0
            mark('[producer] 领到 %s（%s）→ %s'
                 % (jid_short(job.get('id')), pid, sid))
            slot_queues[sid].put(work)   # maxsize=1，槽位已锁定，不会堵
            held = False                 # 槽位责任交给 consumer，跑完 release
            last_active = time.time()
        finally:
            if held and sem is not None:
                sem.release()

    # 收工：先把队列里没来得及跑的单回 failed，再放哨兵。
    for q in slot_queues.values():
        while True:
            try:
                leftover = q.get_nowait()
            except queue.Empty:
                break
            if leftover is not None:
                jb = leftover.get('job') or {}
                mark('[producer] 收工，未执行的单 %s 回 failed' % jid_short(jb.get('id')))
                state(jb.get('id'), {'status': 'failed',
                                     'error': 'worker 收工，该单未执行'})
        try:
            q.put(None, timeout=5)
        except Exception:
            pass


def jid_short(jid):
    return (jid or '?')[-6:]


# ── 自检模式 ──────────────────────────────────────────────────────
# SELFTEST=1 时不连中转站，直接提交一个内置工作流，用来单独验证
# 「QuantFunc 加载 → 8 步采样 → 卸载 DiT → 整段 VAE 解码」这条链路。
# 中转站冷却（409 machine_cooldown）时也能跑，验证完把它改回 '0'。
SELFTEST = os.environ.get('SELFTEST', '0') == '1'


def selftest(proc, tpl):
    """不依赖中转站的技术验证：提交一次内置工作流，报总耗时和产出。"""
    mark('=== 自检模式：不连中转站，只验证渲染链路 ===')
    api = json.loads(json.dumps(tpl))
    # 150 原本是 LoadImage（参考图），自检用纯色图代替，只为跑通链路
    api['150'] = {'class_type': 'EmptyImage',
                  'inputs': {'width': 768, 'height': 1024,
                             'batch_size': 1, 'color': 0}}
    api['136']['inputs'].update({
        'prompt': 'a calm lake at dawn, gentle ripples, soft morning light',
        'width': 544, 'height': 736, 'length': 73,
    })
    api['129']['inputs']['noise_seed'] = 42
    api['92']['inputs']['filename_prefix'] = 'selftest/h3'

    t0 = time.time()
    rr = comfy('POST', '/prompt', json={'prompt': api, 'client_id': 'selftest'},
               timeout=60)
    if not rr.ok:
        mark('!! 提交被拒 %s: %s' % (rr.status_code, rr.text[:400]))
        return
    pid = rr.json()['prompt_id']
    mark('已提交 prompt_id=%s，开始计时' % pid)

    last_dump = 0.0
    while time.time() - t0 < RENDER_TIMEOUT_S:
        try:
            h = comfy('GET', '/history/%s' % pid, timeout=30)
            if h.ok and pid in (h.json() or {}):
                hist = h.json()[pid]
                mark('=== 自检完成，总耗时 %.1fs ===' % (time.time() - t0))
                saved = pick_saved(hist)
                if saved:
                    mark('产出文件: %s' % saved.get('filename'))
                st = (hist.get('status') or {})
                if st.get('status_str') == 'error':
                    mark('!! ComfyUI 报错：%s' % json.dumps(st.get('messages'))[:500])
                return
        except Exception:
            pass
        # 每 60 秒把 ComfyUI 的关键行转出来，看它卡在哪一步
        if time.time() - last_dump > 60:
            last_dump = time.time()
            try:
                dump_comfy_health(COMFY)
            except Exception:
                pass
        time.sleep(5)
    mark('!! 自检超时 %.0f 秒' % (time.time() - t0))


def main():
    global IMAGE_READY, VIDEO_READY
    mark('=== 代码版本 %s ===' % CODE_VERSION)
    check_env()
    install_comfy()

    # 该装哪一套：MODE 写死就照写死的，auto 就按队列里的单子决定。
    # 两套都不装等于白开机，所以队列空/问不到时退回「都装」。
    want_image, want_video = ENABLE_IMAGE, ENABLE_VIDEO
    if SELFTEST:
        # 自检只验证视频链路，别去问中转站（冷却中会失败）也别多下图像模型
        want_image, want_video = False, True
        mark('[selftest] 只装视频档')
    elif MODE == 'auto':
        plan = pending_plan()
        if plan and plan['total']:
            want_image, want_video = plan['image'] > 0, plan['video'] > 0
            mark('[plan] 队列 %d 图 / %d 视频 → 只装 %s'
                 % (plan['image'], plan['video'],
                    ' + '.join([n for n, f in (('图', want_image), ('视频', want_video)) if f])))
        else:
            # 队列空/问不到 → 只装视频。图像档的 krea2_t2i.api.json 是本机文件，
            # push 不上传，装了也只多下 17GB 再走内嵌兜底。
            want_image, want_video = False, True
            mark('[plan] 队列空/问不到 → 只装视频')

    # v136：分工只是「初始装什么」，不再是永久身份。任何槽位空下来都能按下一单
    # 预设换模型；这样 auto 模式误判成双视频时，后续图像单也能自救。
    if want_image and want_video:
        mode = DUAL_MODE if DUAL_MODE != 'auto' else 'split'
    elif want_video:
        mode = 'video'
    else:
        mode = 'image'

    if mode == 'split' and DUAL_GPU:
        slot_defs = [
            {'id': 'slot0', 'kind': 'video', 'gpu': '0', 'port': PORT,
             'outdir': WORK_DIR + '/output-video', 'preset': VIDEO_PRESET},
            {'id': 'slot1', 'kind': 'image', 'gpu': '1', 'port': PORT_B,
             'outdir': WORK_DIR + '/output-image', 'preset': IMAGE_PRESET},
        ]
    elif mode == 'video':
        slot_defs = [
            {'id': 'slot0', 'kind': 'video', 'gpu': '0', 'port': PORT,
             'outdir': WORK_DIR + '/output-video', 'preset': VIDEO_PRESET},
            {'id': 'slot1', 'kind': 'video', 'gpu': '1', 'port': PORT_B,
             'outdir': WORK_DIR + '/output-image', 'preset': VIDEO_PRESET},
        ]
    else:
        slot_defs = [
            {'id': 'slot0', 'kind': 'image', 'gpu': '0', 'port': PORT,
             'outdir': WORK_DIR + '/output-video', 'preset': IMAGE_PRESET},
            {'id': 'slot1', 'kind': 'image', 'gpu': '1', 'port': PORT_B,
             'outdir': WORK_DIR + '/output-image', 'preset': IMAGE_PRESET},
        ]
    if not DUAL_GPU:
        for s in slot_defs:
            s['gpu'] = '0'
    mark('实例分工（初始）：%s → %s'
         % (mode, ' + '.join('%s:%s/GPU%s@%d' % (s['id'], s['kind'], s['gpu'], s['port'])
                            for s in slot_defs)))

    if SELFTEST:
        tpl = load_video_template()
        link_models_video(tpl)
        proc = start_comfy()
        try:
            selftest(proc, tpl)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                pass
        return

    publish_presets()
    refresh_caps()
    mark('能力集已发布，槽位就绪后可以换模型接任意预设')

    slot_queues = {s['id']: queue.Queue(maxsize=1) for s in slot_defs}
    sems = {s['id']: threading.Semaphore(0) for s in slot_defs}
    SLOT_STATE.clear()
    for s in slot_defs:
        SLOT_STATE[s['id']] = {
            'kind': s['kind'], 'preset': s['preset'], 'proc': None,
            'gpu': s['gpu'], 'port': s['port'], 'outdir': s['outdir'],
        }
    lk = threading.Lock()
    tpl_locks_lock = threading.Lock()
    total = [0]
    ready = [0]
    exited = [0]
    boot_done = threading.Event()
    all_done = threading.Event()
    procs = []
    tpl_cache = {}
    tpl_locks = {}

    def lock_for(target):
        # 原来 `if key not in tpl_locks: tpl_locks[key] = Lock()` 是非原子的：
        # 两个槽位同时开机且型号相同时各建一把锁，双双下载并并发 _link。
        key = canon_image_pid(target) if is_image_pid(target) else 'video'
        with tpl_locks_lock:
            return key, tpl_locks.setdefault(key, threading.Lock())

    def prepare(target):
        """target 可以是生图预设 id，也可以是 video。权重按型号缓存。"""
        key, lock = lock_for(target)
        with lock:
            if key not in tpl_cache:
                mark('[%s] 开始下载/链接模型' % key)
                if key in IMAGE_MODEL_SPECS:
                    tpl = load_image_template(key)
                    _, p = link_models(tpl, key)
                else:
                    tpl = load_video_template()
                    _, p = link_models_video(tpl)
                mark('[%s] 模型就绪（%s）' % (key, p))
                tpl_cache[key] = tpl
            return tpl_cache[key]

    def stop_proc(proc):
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            # kill 之后也必须等：不等的话立刻 start_comfy 同端口同卡，
            # 旧进程还没退干净 -> 端口被占 / 显存没还回去 -> 新实例启动失败或 OOM。
            try:
                proc.wait(timeout=30)
            except Exception:
                pass
        # 再给 CUDA 一点时间把显存还给驱动
        time.sleep(2)

    def mark_boot():
        with lk:
            ready[0] += 1
            mark('已就绪实例 %d/%d' % (ready[0], len(slot_defs)))
            if ready[0] >= len(slot_defs):
                boot_done.set()

    def slot_worker(slot):
        global IMAGE_READY, VIDEO_READY
        sid, kind = slot['id'], slot['kind']
        gpu_index, port, outdir = slot['gpu'], slot['port'], slot['outdir']
        tag = '%s:%s/GPU%s' % (sid, kind, gpu_index)

        def switch_for(pid, old_tpls, action=None):
            # prepare 单（只让 LLM 写提示词）和本机专属预设根本不需要模型，
            # 别为它白切一次：停 ComfyUI + 下 17~39GB 权重 + 重启，然后才发现不跑。
            if action == 'prepare' or pid not in OWN_PRESET_IDS:
                return old_tpls
            target_kind = kind_for_pid(pid)
            target = canon_image_pid(pid) if target_kind == 'image' else VIDEO_PRESET
            st = SLOT_STATE[sid]
            # dead / proc=None 的槽位不能 early-return：上一次换模型失败时旧 ComfyUI
            # 已经停了，状态却还写着旧型号。不重试的话这个槽位会一直拿同 kind 的单、
            # 一直往死端口提交，直到来了别的型号才自愈。
            if (st.get('kind') == target_kind and st.get('preset') == target
                    and not st.get('dead') and st.get('proc') is not None):
                return old_tpls
            if not MODEL_SWITCH_ON_DEMAND:
                raise RuntimeError('当前槽位是 %s，未开启按需换模型' % st.get('kind'))
            mark('[%s] 换模型：%s(%s) → %s(%s)'
                 % (sid, st.get('kind'), st.get('preset'), target_kind, target))
            old_proc = st.get('proc')
            stop_proc(old_proc)
            try:
                new_tpl = prepare(target)
                new_proc = start_comfy(port, gpu_index, outdir)
            except Exception as e:
                # 换模型失败必须把槽位标死：旧进程已经没了，状态却还是旧型号。
                # 不标的话 acquire_idle_slot 会继续把同 kind 的单优先派给它。
                with lk:
                    procs[:] = [p for p in procs if p is not old_proc]
                    st.update({'proc': None, 'dead': True})
                    refresh_caps()
                mark('[%s] 换模型失败，槽位停用（下一单会重试）：%s' % (sid, e))
                raise
            with lk:
                procs[:] = [p for p in procs if p is not old_proc]
                procs.append(new_proc)
                st.update({'kind': target_kind, 'preset': target,
                           'proc': new_proc, 'dead': False})
                if target_kind == 'image':
                    IMAGE_READY = True
                else:
                    VIDEO_READY = True
                refresh_caps()
            mark('[%s] 新模型已上岗（%s）' % (sid, target))
            return {'video': new_tpl} if target_kind == 'video' else {target: new_tpl}

        try:
            tpl = prepare(slot['preset'])
            mark('[%s] 模型好了，启动 ComfyUI（不等另一张卡）' % tag)
            proc = start_comfy(port, gpu_index, outdir)
            with lk:
                procs.append(proc)
                SLOT_STATE[sid].update({'proc': proc})
                if kind == 'image':
                    IMAGE_READY = True
                else:
                    VIDEO_READY = True
                refresh_caps()
            mark_boot()
            sems[sid].release()
            mark('[%s] 已上岗，可接 %s 单' % (tag, kind))
            # outdir / gpu_index 必须跟 start_comfy 的实例严格对齐，否则两阶段
            # latent 查找和显存验收都会读错地方。
            initial_key = 'video' if kind == 'video' else slot['preset']
            n = consumer_loop(slot_queues[sid], {initial_key: tpl},
                              'http://127.0.0.1:%d' % port, tag, sems[sid],
                              outdir=outdir, gpu_index=gpu_index,
                              switch_cb=switch_for)
            with lk:
                total[0] += n
        except Exception as e:
            mark('[%s] 启动失败：%s' % (tag, e))
            import traceback
            traceback.print_exc()
            _FAILED[0] = True
            # 标死：这个槽位的信号量永远不会 release，acquire_idle_slot 自然拿不到它；
            # 打上标记只是让日志和换模型路径能认出它已经废了。
            with lk:
                SLOT_STATE[sid]['dead'] = True
            mark_boot()
        finally:
            with lk:
                exited[0] += 1
                if exited[0] >= len(slot_defs):
                    all_done.set()

    prod = threading.Thread(target=producer_loop,
                            args=(slot_queues, CAPS_IDS, sems, SLOT_STATE,
                                  boot_done, all_done),
                            daemon=True)
    threads = [threading.Thread(target=slot_worker, daemon=True, args=(s,))
               for s in slot_defs]
    try:
        prod.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        all_done.set()
        prod.join(timeout=30)
    finally:
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=15)
            except Exception:
                pass
    done = total[0]
    mark('=== 结束：处理 %d 单，总耗时 %.1fs ===' % (done, time.time() - T0))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        mark('!!! 致命错误：%s' % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
