import copy
import json
import statistics
import time
from pathlib import Path

import torch
import yaml
from PIL import Image
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

ROOT = Path(__file__).resolve().parent
REPO = Path("/tmp/omni-int8-9011fbe1a/repo")
MODEL = ROOT / "HunyuanImage-3.0-Instruct-Distil"
PROMPT = "基于图一的logo，参考图二中冰箱贴的材质，制作一个新的冰箱贴"


def main():
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    model_config = json.loads((MODEL / "config.json").read_text())
    num_layers = model_config["num_hidden_layers"]
    deploy = yaml.safe_load((REPO / "vllm_omni/deploy/hunyuan_image3_dit.yaml").read_text())
    for stage in (deploy["stages"][0], deploy["platforms"]["npu"]["stages"][0]):
        stage["devices"] = "0,1"
        stage["parallel_config"]["tensor_parallel_size"] = 2
    dense_names = (".gate_up_proj", ".down_proj")
    stage = deploy["platforms"]["npu"]["stages"][0]
    stage["quantization_config"] = {
        "method": "int8",
        "quantize_experts": True,
        "ignored_layers": [
            *dense_names,
            *(f"layers.{i}.{name}" for i in range(num_layers)
              for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_mlp.gate_up_proj",
                           "mlp.shared_mlp.down_proj", "mlp.gate_up_proj", "mlp.down_proj")),
        ],
    }
    path = output_dir / "dit-int8-tp2-ep2.yaml"
    path.write_text(yaml.safe_dump(deploy), encoding="utf-8")
    engine = Omni(
        model=str(MODEL), deploy_config=str(path), tensor_parallel_size=2,
        enable_expert_parallel=True, trust_remote_code=True, enforce_eager=True,
        log_stats=True, stage_init_timeout=1500, init_timeout=1600,
        worker_extension_cls="int8_bench_probe.Int8BenchProbe",
    )
    images = [Image.open(ROOT / f"input_1_{i}.png").convert("RGB") for i in range(2)]
    request = {"prompt": PROMPT, "multi_modal_data": {"image": images},
               "modalities": ["image"], "use_system_prompt": "en_unified"}
    times = []
    try:
        engine.engine.collective_rpc("int8_verify_experts", args=(str(output_dir),), timeout=60)
        assert len(list(output_dir.glob("weights-rank*.json"))) == 2
        for index in range(10):
            params = OmniDiffusionSamplingParams(
                height=1024, width=1024, seed=42, guidance_scale=1.0,
                generator=torch.Generator(device="npu").manual_seed(42),
                num_inference_steps=8, num_outputs_per_prompt=1,
            )
            params.extra_args = {"use_system_prompt": "en_unified"}
            engine.engine.collective_rpc("int8_reset_peak", timeout=60)
            start = time.perf_counter()
            result = engine.generate(
                copy.deepcopy(request),
                sampling_params_list=[params], use_tqdm=False,
            )
            elapsed = time.perf_counter() - start
            engine.engine.collective_rpc("int8_record_peak", args=(str(output_dir), index), timeout=60)
            images = extract_images_from_outputs(result)
            assert len(images) == 1 and images[0].size == (1024, 1024)
            images[0].save(output_dir / f"dit-int8-{index}.png")
            times.append(elapsed)
            print(f"DIT INT8 request={index} elapsed={elapsed:.3f}s", flush=True)
            (output_dir / "times.json").write_text(json.dumps(times))
        peaks = [json.loads(p.read_text()) for p in output_dir.glob("peak-*-rank*.json")]
        measured = [p for p in peaks if p["request"] >= 3]
        assert len(measured) == 14
        summary = {
            "timed_seconds": times[3:],
            "median_seconds": statistics.median(times[3:]),
            "peak_allocated_gib": max(p["allocated_bytes"] for p in measured) / 2**30,
            "peak_reserved_gib": max(p["reserved_bytes"] for p in measured) / 2**30,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary))
        print(summary, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
