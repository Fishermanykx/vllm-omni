# HunyuanImage 3 Distil on eight Ascend NPUs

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
