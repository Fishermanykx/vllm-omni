from pathlib import Path
import os
from time import perf_counter
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
def main():
    task = os.environ.get("VIDU_TASK", "editing")
    sp_degree = int(os.environ.get("VIDU_SP", "1"))
    start=perf_counter()
    engine=Omni(model="/home/weights/Vidu-S3-11808",model_config={"model_variant":f"{task}-mini","text_encoder_device":"cpu"},task_type=task,ulysses_degree=sp_degree,enforce_eager=True,stage_init_timeout=900)
    print("initialization_s",perf_counter()-start,flush=True)
    try:
        sp=OmniDiffusionSamplingParams()
        sp.seed=42
        sp.num_frames=24
        sp.extra_args={"video_path":"/verify/source.mp4","reference_image_paths":["/verify/reference.png"],"backbone_resolution":"384"}
        if task == "avatar":
            sp.num_frames = 25
            sp.extra_args = {"image_path":"/verify/reference.png","audio_path":"/verify/drive.wav","backbone_resolution":"384"}
        else:
            sp.extra_args["reference_image_paths"].append("/verify/reference2.png")
        start=perf_counter()
        out=engine.generate("The presenter speaks." if task == "avatar" else "Keep the scene and motion, change the colored subject to green.",sp,use_tqdm=False)
        print("generate_s",perf_counter()-start,flush=True)
        Path(f"/verify/{task}-sp{sp_degree}-suite.mp4").write_bytes(out[0].images[0])
    finally:
        engine.close()
if __name__=="__main__":
    main()
