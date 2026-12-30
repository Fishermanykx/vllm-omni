# SPDX-License-Identifier: Apache-2.0
"""Run the single-request Case 8 replay benchmark against a private SP8/EP8 server."""

import csv
import hashlib
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import requests

BS = 12
SLA = 10.0
# Atlas 350 Case 8 BS4, two TP4 instances, mean ViT + DiT seconds per batch.
DUAL_TP4 = 2 * 4 / 8.357302618026733
ORIGINAL = "a83303f5f5620887a27a8ab44e7a0427b1204c08dd05acfbbc4926d0ebd7f5c3"


def load_case(path):
    cases = json.loads(path.read_text())["cases"]
    case = cases[7] if len(cases) >= 8 else cases[0] if len(cases) == 1 else None
    if not case:
        raise ValueError("Supply the original prepared_cases.json or a Case 8-only export")
    body = dict(case["request"], model="hyimage3", stream=False)
    extra = body["extra_body"]
    extra["return_stage_metrics"] = True
    images = sum(
        part.get("type") == "image_url"
        for message in body["messages"]
        if isinstance(message["content"], list)
        for part in message["content"]
    )
    expected = {"size": "768x1024", "seed": 402751, "num_inference_steps": 8, "guidance_scale": 2.5}
    if images != 3 or not extra.get("cond_vae_images") or any(extra.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Case 8 requires three reference images, prepared conditioning and {expected}")
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if digest != ORIGINAL:
        print("WARNING: request differs from the historical Case 8. Results are not directly comparable.")
    return body, digest


def summarize(stages, http):
    median = statistics.median(stages)
    mean = statistics.mean(stages)
    return {
        "case": 8,
        "bs": BS,
        "samples": len(stages),
        "stage_median_s": median,
        "stage_mean_s": mean,
        "stage_max_s": max(stages),
        "stage_within_10s": sum(t <= SLA for t in stages),
        "http_mean_s": statistics.mean(http),
        "http_within_10s": sum(t <= SLA for t in http),
        "median_images_s": BS / median,
        "aggregate_images_s": BS / mean,
        "atlas350_dual_tp4_stage_images_s": DUAL_TP4,
        "median_vs_dual_tp4": BS / median / DUAL_TP4,
        "aggregate_vs_dual_tp4": BS / mean / DUAL_TP4,
    }


def run(session, url, out, body, warmup, repeat):
    stages, http = [], []
    with (out / "samples.csv").open("w", newline="", buffering=1) as stream, (out / "server.log").open("rb") as log:
        writer = csv.writer(stream)
        writer.writerow(["phase", "case", "bs", "stage_s", "http_s", "rate"])
        for i in range(-1, warmup + repeat):
            bs = 1 if i < 0 else BS
            if i == 0:
                (out / "replay-ready").touch()
            phase = "warmup" if i < warmup else "check"
            log.seek(0, os.SEEK_END)
            start = time.perf_counter()
            response = session.post(url + "/v1/chat/completions", json=body, timeout=(5, 400))
            elapsed = time.perf_counter() - start
            response.raise_for_status()
            result = response.json()
            if not result.get("image", "").startswith("data:application/x-torch-tensor;base64,"):
                raise RuntimeError("Expected a serialized DiT latent")
            stage = float(result["metrics"]["stage_durations"]["stage_0_gen_ms"]) / 1000
            if not math.isfinite(stage) or stage <= 0:
                raise RuntimeError("Invalid stage_0_gen_ms")
            replay = any(b"SP8EP8 replay latent_shape=(12," in line and b"dynamic_eplb=True" in line for line in log)
            if replay != (bs == BS):
                raise RuntimeError(f"Expected BS{bs}, check dynamic EPLB and latent shape in server.log")
            writer.writerow([phase, 8, bs, stage, elapsed, bs / stage])
            print(
                f"{phase} BS{bs} {i + 2 if i < warmup else i + 1 - warmup}: ViT+DiT={stage:.4f}s "
                f"HTTP={elapsed:.4f}s simulated={bs / stage:.4f} img/s"
            )
            if phase == "check":
                stages.append(stage)
                http.append(elapsed)
    return summarize(stages, http)


def stop(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
        for _ in range(30):
            server.poll()
            os.killpg(server.pid, 0)
            time.sleep(1)
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait()


def main(out):
    body, digest = load_case(Path(os.environ["CASES_FILE"]))
    warmup, repeat = int(os.getenv("WARMUP", "1")), int(os.getenv("REPEAT", "10"))
    if warmup < 1 or repeat < 1:
        raise ValueError("WARMUP and REPEAT must be positive")
    if not (Path(os.environ["MODEL_PATH"]) / "config.json").is_file():
        raise FileNotFoundError("Check MODEL_PATH for the Distil checkpoint")
    port = int(os.environ["PORT"])
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    launcher = Path(__file__).resolve().with_name("run_hunyuan_image3_sp8ep8.sh")
    print(f"Case 8 dynamic EPLB, 1 BS1 + {warmup} BS12 warmups, {repeat} BS12 measurements, request={digest}")
    print(f"Starting {url}, see {out / 'server.log'}")
    with requests.Session() as session, (out / "server.log").open("wb") as log:
        session.trust_env = False
        server = subprocess.Popen(["bash", str(launcher)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            (out / "server.pid").write_text(str(server.pid))
            deadline = time.monotonic() + int(os.getenv("INIT_TIMEOUT", "1800"))
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with code {server.returncode}, see server.log")
                try:
                    if session.get(url + "/health", timeout=3).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Server readiness timed out")
            summary = run(session, url, out, body, warmup, repeat)
            summary.update(warmup=warmup, request_sha256=digest, original_request=digest == ORIGINAL)
            report = json.dumps(summary, indent=2)
            (out / "summary.json").write_text(report + "\n")
            print(report)
            print(
                f"ViT+DiT median {summary['stage_median_s']:.3f}s, {summary['median_images_s']:.3f} img/s, "
                f"{summary['median_vs_dual_tp4']:.2f}x dual TP4, <=10s {summary['stage_within_10s']}/{repeat}"
            )
        finally:
            stop(server)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main(Path(sys.argv[1]))
