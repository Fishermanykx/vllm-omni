import os,sys,copy,time,json
from pathlib import Path
import torch
from PIL import Image
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
def main(mode):
    case=json.loads(Path("case.json").read_text())
    imgs=[Image.open(f"input_1_{i}.png").convert("RGB") for i in range(2)]
    req={"prompt":case["PROMPT"],"multi_modal_data":{"image":imgs},"modalities":["image"],"use_system_prompt":"en_unified"}
    from vllm_omni.platforms.npu.layers.moe import mindiesd_moe as mindiesd
    import mindiesd as sd
    print("validation imports", mindiesd.__file__, sd.__file__, flush=True)
    engine=Omni(model=os.environ["HY4145_MODEL"],deploy_config="dit-"+mode+".yaml",trust_remote_code=True,enforce_eager=True,log_stats=True)
    times=[]
    try:
        for i in range(4):
            sp=OmniDiffusionSamplingParams(height=1024,width=1024,seed=42,generator=torch.Generator(device="npu").manual_seed(42),guidance_scale=1.,num_inference_steps=8,num_outputs_per_prompt=1)
            sp.extra_args={"use_system_prompt":"en_unified"}

            start=time.perf_counter();outputs=list(engine.generate(copy.deepcopy(req),sampling_params_list=[sp]));elapsed=time.perf_counter()-start
            images=extract_images_from_outputs(outputs)
            assert len(images)==1 and images[0].size==(1024,1024)
            images[0].save(f"dit-{mode}-{i}.png")
            times.append(elapsed);Path("dit-"+mode+"-times.json").write_text(json.dumps(times))
            print("DIT",mode,i,elapsed,flush=True)
    finally:engine.close()
if __name__=="__main__":main(sys.argv[1])
