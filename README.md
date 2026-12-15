# HunyuanImage 3.0 A5 validation

Omni candidate `99bbb851147b64a8d316cd91227b9b5cd1a236bb` is based on PR #11867 at `03c2c2604`. The candidate removes nine comment lines. The imported Omni modules came from the candidate archive. The online benchmark applied only the included timing and verification probe in a separate source copy. vLLM 0.35.0+empty at `4cc0dd4cb`, vLLM-Ascend at `e1ee54b6c`, MindIE-SD 3.3.4, CANN 9.3.0.P253, torch 2.13.0 and torch_npu 2.13.0.post1.

## Reproduction

Use four A5 devices. Create a fresh working directory with the candidate checkout at `source`. Copy case.json, both input PNGs, both YAML files, the Python scripts, offline.sh, run/ and timing-probe.patch into it. Set ASCEND_RT_VISIBLE_DEVICES to four free devices and run the commands there. Set HY4145_MODEL to the BF16 HunyuanImage-3.0-Instruct-Distil checkpoint and OFFLINE_MODEL to its ModelSlim MXFP8 counterpart. The BF16 config SHA256 is `c139c68b443c92d005fb776aaf347b16a4aebb4ec7ffd39596e8c8d1c70911e3`. The offline quant_model_description.json SHA256 is `e989be2142ce9678e2e58610152893ae870984401d56008b397e891865fcdf03`.

```bash
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/source:${PYTHONPATH:-}"
torchrun --standalone --nproc-per-node=4 smoke.py
cp -a source online-source
patch online-source/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py timing-probe.patch
for mode in sd-tp4ep4 ascend-tp4ep4; do
  PYTHONPATH="$PWD/online-source:$PYTHONPATH" DIT_BENCH_TAG="$mode" python dit_measure.py "$mode"
done
echo "$ASCEND_RT_VISIBLE_DEVICES" > assigned
bash offline.sh
python summarize.py
```

The BF16 parity test uses two distinct CFG inputs, two SP ranks per group, EP4, three replicated prompt rows and five image rows per sample. It compares every valid token with a dense reference and requires cosine similarity above 0.999 and exact zeros for padded rows. The four rank JSON files record the result. The parity test used a separate four-card group on the same host during parts of online model initialization.

Each editing run uses case.json, both included images, en_unified, seed 42, 1024×1024, guidance 1.0, batch 1, eight steps and eager execution. Exclude the first warm-up. Online requests.json records seconds and allocated bytes. Each rank records denoising and peak allocation. Take the maximum rank time for each request before the median. Offline records use milliseconds and cover peak allocation across the pipeline. PNG encoding is outside the latency measurements. The first measured sample is index 1 online and fused.png offline. GMMFR is nondeterministic. The images support visual inspection only.
