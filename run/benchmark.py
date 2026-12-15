import copy
import os
from pathlib import Path
import sys


EXAMPLE = Path(__file__).resolve().parents[1] / "source/examples/offline_inference/text_to_image/text_to_image.py"


def generate_trials(omni, prompt, params):
    import hashlib
    import json
    import random
    import time

    directory = Path(os.environ["HY3_BENCH_DIR"])
    from PIL import Image

    case = json.loads((directory.parent / "case.json").read_text())
    images = [Image.open(directory.parent / f"input_1_{i}.png").convert("RGB") for i in range(2)]
    prompt = {"prompt": case["PROMPT"], "multi_modal_data": {"image": images},
              "modalities": ["image"], "use_system_prompt": "en_unified"}
    for sample in params:
        sample.extra_args = dict(sample.extra_args or {}, use_system_prompt="en_unified")

    modes = os.environ.get("HY3_BENCH_MODES", "fallback,rope,fused").split(",")
    flags = {"fallback": (False, False), "rope": (True, False),
             "rms": (False, True), "fused": (True, True)}
    vae_settings = {"vae-whole": (False, 1), "vae-tile1": (True, 1),
                    "vae-tile2": (True, 2), "vae-tile4": (True, 4)}
    control = directory / "control.json"
    warmups = int(os.environ.get("HY3_BENCH_WARMUPS", "2"))
    repeats = int(os.environ.get("HY3_BENCH_REPEATS", "10"))
    order = random.Random(9421)
    saved = set()
    print(f"HY3_BENCH_BEGIN {modes=} {warmups=} {repeats=}", flush=True)
    for block in range(warmups + repeats):
        schedule = modes.copy()
        order.shuffle(schedule)
        for mode in schedule:
            rope, rms = flags["fused"] if mode in vae_settings else flags[mode]
            record = {"id": f"{block}-{mode}", "block": block - warmups, "mode": mode,
                      "warmup": block < warmups, "rope": rope, "rms": rms}
            if mode in vae_settings:
                record["vae_settings"] = vae_settings[mode]
            temp = control.with_suffix(".tmp")
            temp.write_text(json.dumps(record))
            temp.replace(control)
            sample_prompt, sample_params = copy.deepcopy(prompt), copy.deepcopy(params)
            start = time.perf_counter_ns()
            outputs = omni.generate(sample_prompt, sampling_params_list=sample_params)
            record["e2e_ms"] = (time.perf_counter_ns() - start) / 1e6
            if mode not in saved and not record["warmup"]:
                image = next(image for response in outputs for image in response.images)
                file = directory / f"{mode}.png"
                image.save(file)
                record["image_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
                saved.add(mode)
            with (directory / "requests.jsonl").open("a") as out:
                out.write(json.dumps(record) + "\n")
            print("HY3_BENCH_SAMPLE", json.dumps(record), flush=True)
    control.unlink()
    return outputs


if __name__ == "__main__":
    sys.path.insert(0, str(EXAMPLE.parent))
    source = EXAMPLE.read_text()
    call = "outputs = omni.generate(prompt_dict, sampling_params_list=sampling_params_list)"
    if source.count(call) != 1:
        raise RuntimeError("Benchmark wrapper expects one synchronous generation entry point")
    source = source.replace(call, "outputs = generate_trials(omni, prompt_dict, sampling_params_list)")
    exec(compile(source, str(EXAMPLE), "exec"))
