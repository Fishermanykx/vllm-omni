import importlib.abc
import importlib.machinery
import os
import sys


target = "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer"


class BenchLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        from bench_instrument import register

        register(module)


class BenchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != globals()["target"]:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = BenchLoader(fullname, spec.origin)
        return spec


if os.environ.get("HY3_BENCH_DIR"):
    sys.meta_path.insert(0, BenchFinder())
