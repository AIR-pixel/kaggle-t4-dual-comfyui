"""
QuantFunc 引擎级显存卸载节点（ComfyUI custom_node）

背景
----
QuantFunc 是独立 C++/CUDA 引擎，自己管显存，不走 PyTorch 的 allocated/loaded
账面。ComfyUI 日志显示 "0.00 MB loaded" 时，物理显存其实被引擎吃了 12GB+。
结果：ComfyUI 以为显存全空，VAE 解码申请 168MB 直接 OOM。

ComfyUI 自带的 /free 和 model.detach(unpatch_all=False) 都摸不到真正持有显存的
handle——QFModelPatcher 只在 unpatch_all=True 时才调引擎卸载。

这个节点在 ComfyUI 进程内直接操作插件的 _PIPELINE_CACHE，做两件事：
  1. 温和卸载：end_session + unload_vram(UINT64_MAX)，还 workspace
  2. 彻底销毁：插件授权的 _retire_handle(force_shutdown=True)，连 handle 一起干掉

用法
----
放到 ComfyUI/custom_nodes/ 下，重启。提交一个只含这个节点的极小图：

    {"1": {"class_type": "QFEngineUnload", "inputs": {"tag": "stage-boundary"}}}

实测（2×T4，MiniMax-H3）：
    resident 11145 MB -> 141 MB, freed 14857 MB
    cuda free 670 MB -> 14710 MB
    nvidia-smi 14241 MB -> 201 MB（释放 14040 MB）

注意：这依赖 ComfyUI-QuantFunc 插件内部 API（_PIPELINE_CACHE / _retire_handle），
插件升级后可能变。节点里所有访问都做了类型校验，避免匹配到错误的模块。
"""

import sys


def _plugin():
    """找到真正持有 QuantFunc 引擎的插件模块。

    不能用 hasattr 找：有模块实现了 __getattr__ 会动态返回 torch 的
    _OpNamespace，拿到的假 _PIPELINE_CACHE 没有 .items()，节点直接抛异常。
    必须同时校验「缓存是真 dict」且「qfmp 真有 QFModelPatcher」。
    """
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
        # 兜底：已加载模型里可能挂着不在缓存里的 QFLazyEngine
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
        # unload_vram 只还「可卸载」部分；实测 0MB 说明权重被绑住。
        # _retire_handle(force_shutdown=True) 会 pop 缓存并调 _destroy_for_shutdown()
        # （没有则 destroy()），这是插件退出时用的同一条链路。
        if plug is not None:
            retire = getattr(plug, "_retire_handle", None)
            c2 = getattr(plug, "_PIPELINE_CACHE", None)
            live = list(c2.items()) if isinstance(c2, dict) else []
            if callable(retire):
                for key, eng in live:
                    try:
                        ok = retire(key, eng, None, reason="stage boundary",
                                    force_shutdown=True)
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
