"""
H3 NestedTensor latent 存取节点（ComfyUI custom_node）

背景
----
MiniMax-H3 的 sampler 输出是 NestedTensor。上游 SaveLatent 会调 .contiguous()，
NestedTensor 没有这个方法，直接炸：

    'NestedTensor' object has no attribute 'contiguous'

试过给 SaveLatent 打补丁（精确字符串替换 output["latent_tensor"]），打印"已加转换"
但运行时照样炸——源码锚点会随 ComfyUI 版本漂移，别信那条路。

解法：这两个节点直接 torch.save sampler 输出的原始对象，不做任何转换。
加载时 weights_only=False 才能还原 NestedTensor。

另一个坑：文件名后缀别拼两次。传进来的 filename_prefix 若已带 .latent，
再拼一次会写成 xxx.latent.latent，阶段边界拿 xxx.latent 去找就找不到。

用法
----
放到 ComfyUI/custom_nodes/ 下，重启。
采样图里 SaveLatent 换成 QFSaveLatent，解码图里 LoadLatent 换成 QFLoadLatent。
"""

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
        # 传进来的前缀可能已带 .latent，判重再拼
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
