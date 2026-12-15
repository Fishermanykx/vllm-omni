# HunyuanImage-3.0 on A5 with SP2 + CFG2 + EP4

Evidence for [vllm-omni #11867](https://github.com/vllm-project/vllm-omni/pull/11867) at `99bbb851147b64a8d316cd91227b9b5cd1a236bb`. This branch contains benchmark files only.

## Check the recorded results without NPUs

From this directory, run `python verify.py` with Python 3. The script reads the original four-rank records, checks CFG, layout and expert weights, and prints the three measured requests and medians. [First measured output](dit-combined-1.png).

## Repeat on four Ascend A5 NPUs

Use a Linux environment with CANN 9.3.0.P253 initialized, vLLM 0.35.0 (`4cc0dd4cb`), vLLM-Ascend (`e1ee54b6c`), MindIE-SD 3.3.4 and the Omni dependencies installed. Obtain the non-distilled [base checkpoint](https://huggingface.co/tencent/HunyuanImage-3.0/tree/36f21fe74b65614451cc50ffd8a35a5f662dac70) locally. The driver uses offline loading with trusted model code.

From the evidence directory, set `OMNI_REPO` to a local Omni Git repository containing the PR revision and `MODEL_DIR` to the checkpoint directory. Select four available devices and unused HCCL ports.

```bash
git -C "$OMNI_REPO" fetch https://github.com/vllm-project/vllm-omni.git refs/pull/11867/head
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 bash run.sh "$OMNI_REPO" "$MODEL_DIR"
```

The portable launcher exports the pinned Git revision into a fresh directory, applies [the measurement patch](probe.patch) there and launches [the original driver](dit_measure.py). It leaves the checkout and existing records untouched. Each run writes its own log, four PNGs and rank files. The launcher and verifier were packaged after measurement. The driver and the two patched source files match the measured run byte for byte.

## Measurement and scope

- DiT only, [official prompt](case.json), seed 42, guidance 5.0, 1024 x 1024, eight steps, batch size one, eager execution and VAE tiling. [Deployment configuration](dit-combined.yaml).
- Entry zero is warm-up. End-to-end latency covers the blocking generation call and excludes PNG encoding. Denoising time and peak allocated memory take the maximum over ranks per request. The probe synchronizes before and after denoising. Reported timings include instrumentation overhead.
- The layout probe logs the first eight calls per MoE layer, covering warm-up. It samples the prefix sum on the first call. Ranks 0/1 and 2/3 form the two SP pairs. Later calls on ranks 1 and 3 have one padded image row. These records establish layout coverage. The separate BF16 layer test in the PR checks padded output values.
- This run exercises independent CFG inputs with DP1. It does not exercise AR KV reuse. The sample is qualitative because GMMFR can be nondeterministic.
