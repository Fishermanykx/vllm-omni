import contextlib
import functools
import json
import os
from pathlib import Path
import time


control = Path(os.environ["HY3_BENCH_DIR"]) / "control.json"
state = None
fixed = None


def register(module):
    rope_cls = module.RotaryEmbedding
    rms_cls = module.RMSNorm

    def wrap_operation(cls, kind):
        original = cls.forward_npu

        @functools.wraps(original)
        def dispatch(self, *args, **kwargs):
            sample = state
            if sample is not None and getattr(self, "_hy3_bench_kind", None) == kind:
                sample[kind + "_calls"] += 1
                if not sample[kind]:
                    return self.forward_native(*args, **kwargs)
            return original(self, *args, **kwargs)

        cls.forward_npu = dispatch

    def mark_modules(cls, names, kind):
        original = cls.__init__

        @functools.wraps(original)
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            for name in names:
                operator = getattr(self, name, None)
                if isinstance(operator, (rope_cls, rms_cls)):
                    operator._hy3_bench_kind = kind

        cls.__init__ = init

    wrap_operation(rope_cls, "rope")
    wrap_operation(rms_cls, "rms")
    mark_modules(module.HunYuanRotary2DEmbedder, ("rope",), "rope")
    mark_modules(module.HunYuanAttention, ("query_layernorm", "key_layernorm"), "rms")
    mark_modules(module.HunyuanImage3DecoderLayer, ("input_layernorm", "post_attention_layernorm"), "rms")

    import torch

    pipeline = module.HunyuanImage3Text2ImagePipeline
    original_call = pipeline.__call__
    original_progress = pipeline.progress_bar

    @contextlib.contextmanager
    def progress(self, *args, **kwargs):
        sample = state
        with original_progress(self, *args, **kwargs) as bar:
            if sample is None:
                yield bar
                return
            torch.npu.synchronize()
            begin = time.perf_counter_ns()
            yield bar
            torch.npu.synchronize()
            sample["dit_ms"] = (time.perf_counter_ns() - begin) / 1e6

    pipeline.progress_bar = progress

    @functools.wraps(original_call)
    def request(self, *args, **kwargs):
        global state
        if not control.is_file():
            return original_call(self, *args, **kwargs)
        sample = json.loads(control.read_text())
        sample.update(rope_calls=0, rms_calls=0)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        sample["rank"] = rank
        if not getattr(self, "_bench_offline_verified", False):
            experts = [m for m in self.model.modules() if type(m).__name__ == "MindIESDRoutedExperts"]
            routers = [m for name, m in self.model.named_modules() if name.endswith(".mlp.gate")]
            assert len(experts) == len(routers) == 32, (len(experts), len(routers))
            assert all(m.quant_method.offline and m.quant_method.mode == "mxfp8"
                       and m.w13_weight.dtype == m.w2_weight.dtype == torch.float8_e4m3fn
                       and len(m.loaded_offline_shards) == 6 * m.local_experts for m in experts)
            assert all(type(m.quant_method).__name__ == "AscendLinearMethod" and
                       "MXFP8" in type(m.quant_method.quant_method).__name__.upper() for m in routers)
            (control.parent / f"offline-proof-rank{rank}.json").write_text(json.dumps({
                "offline_expert_layers": len(experts), "modelslim_mxfp8_routers": len(routers),
                "router_scheme": type(routers[0].quant_method.quant_method).__name__}))
            self._bench_offline_verified = True

        torch.npu.reset_peak_memory_stats()
        original_decode = self.vae.decode
        original_vae_settings = None
        if "vae_settings" in sample:
            executor = self.vae.distributed_executor
            original_vae_settings = (self.vae.use_tiling, executor.parallel_size, executor.parallel_mode)
            use_tiling, size = sample["vae_settings"]
            self.vae.use_tiling = use_tiling
            self.vae.set_parallel_size(size, mode="tile")

        @functools.wraps(original_decode)
        def decode(latents, *dargs, **dkwargs):
            global fixed
            latent_file = os.environ.get("HY3_BENCH_LATENT")
            action = os.environ.get("HY3_BENCH_LATENT_ACTION")
            if latent_file and action == "capture" and rank == 0 and not Path(latent_file).exists():
                torch.save(latents.detach().cpu(), latent_file)
            if latent_file and action == "replay":
                if fixed is None:
                    fixed = torch.load(latent_file, map_location="cpu", weights_only=True).to(latents)
                    if fixed.shape != latents.shape:
                        raise ValueError(f"Fixed VAE input shape {fixed.shape} disagrees with {latents.shape}")
                latents = fixed
            torch.npu.synchronize()
            begin = time.perf_counter_ns()
            result = original_decode(latents, *dargs, **dkwargs)
            torch.npu.synchronize()
            sample["vae_ms"] = (time.perf_counter_ns() - begin) / 1e6
            return result

        self.vae.decode = decode
        state = sample
        try:
            result = original_call(self, *args, **kwargs)
            sample["peak_alloc_bytes"] = torch.npu.max_memory_allocated()
            sample["peak_reserved_bytes"] = torch.npu.max_memory_reserved()
            with (control.parent / f"rank{rank}.jsonl").open("a") as out:
                out.write(json.dumps(sample) + "\n")
            return result
        finally:
            state = None
            self.vae.decode = original_decode
            if original_vae_settings is not None:
                use_tiling, size, mode = original_vae_settings
                self.vae.use_tiling = use_tiling
                self.vae.set_parallel_size(size, mode=mode)

    pipeline.__call__ = request
