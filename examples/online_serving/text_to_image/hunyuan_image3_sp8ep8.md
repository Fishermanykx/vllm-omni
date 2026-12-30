# HunyuanImage 3 Distil on eight Ascend NPUs

## One-command Case 8 benchmark

In the Ascend vLLM 0.26 container, place the original prepared_cases.json in
the current directory or set CASES_FILE to its absolute path. The benchmark
requires the Distil checkpoint at /mnt/weight/HunyuanImage-3.0-Instruct-Distil
or MODEL_PATH. Run from the repository root.

```bash
bash examples/online_serving/text_to_image/run_sp8ep8_same_case.sh
```

The script sources ATB and CANN, checks devices 0–7, starts a local server
on port 18299 and stops its process group on exit. Override ATB_ENV, CANN_ENV,
ENV_BIN, PORT or OUT_ROOT for a different container layout. It uses the
original Case 8 request (three images, 768×1024, seed 402751, guidance 2.5,
eight steps, prepared VAE inputs). Compare the request hash in summary.json
before comparing runs.

One BS1 warmup and one BS12 warmup precede ten measured BS12 requests.
WARMUP controls BS12 warmups and REPEAT controls measurements. Each BS12
request must log a 12-row latent with dynamic EPLB enabled. Only the first
latent is returned. The printed directory contains server.log, run.log,
samples.csv and summary.json.

The historical comparison divides 12 by the median stage time and compares
this rate to two Atlas 350 TP4 instances (2 × 4 / 8.357302618 s, mean stage
time at BS4). Aggregate throughput instead divides 12 by the mean stage time.
Both are simulated batch rates. Check the separate stage and HTTP counts
within 10 seconds before claiming SLA compliance.

## Server only

The SP8/EP8 launcher enables the device-side dynamic EPLB policy from
`v1_8_dyn_live_long`. Use BF16, eight denoising steps, one eight-rank group
and the eager latent-only DiT stage. Activate CANN and ATB first.

```bash
HY3_REPLAY_BS=12 bash examples/online_serving/text_to_image/run_hunyuan_image3_sp8ep8.sh
```

Send one seeded Case 8 request with three reference images, 768 × 1024 output
and eight steps. Replay copies its inputs and RNG state into 12 rows of one
forward pass. Only the first latent is returned. Without the replay flag,
requests retain their original batch semantics. For the original static
layout and attention path, restart with `HY3_DYNAMIC_EPLB=0`.

The calibrated primary and replica placements use Cases 1–6. Each rank
installs one additional BF16 expert per layer during initialization
(about 2.25 GiB per rank). Steps 3–7 use the previous step's real token
counts to select between identical expert copies. Other steps use the primary
slots. For BS12 with a uniform prefix, the V1 attention path pipelines two
batch chunks over eight-way Ulysses using FlashAttentionScore.

Exclude warmup and profiling requests. Measure the ViT + DiT stage using
`metrics.stage_durations.stage_0_gen_ms`. The historical ten-request run
had a median of 9.082 s, a mean of 9.853 s and 7/10 samples within 10 s.
These figures describe the original experiment. This integration needs an
eight-NPU rerun before performance or image quality can be certified.
