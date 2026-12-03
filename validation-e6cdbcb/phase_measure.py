import copy, json, os, sys, time
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer
from vllm_omni import Omni
from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens

mode=sys.argv[1]
def main():
    case=json.loads(Path("case.json").read_text())
    tok=AutoTokenizer.from_pretrained(os.environ["HY4145_MODEL"],trust_remote_code=True)
    src=build_prompt_tokens(case["PROMPT"],tok,task="it2i",bot_task="think_recaption",sys_type="en_unified",num_images=2)
    images=[Image.open(f"input_1_{i}.png").convert("RGB") for i in range(2)]
    engine=Omni(model=os.environ["HY4145_MODEL"],deploy_config=mode+".yaml",trust_remote_code=True,log_stats=True,enforce_eager=True)
    rows=[]
    def run(length,group):
        p=copy.deepcopy(engine.default_sampling_params_list[0])
        p.seed=42;p.temperature=0.;p.top_p=1.;p.top_k=-1;p.stop_token_ids=[];p.ignore_eos=True;p.max_tokens=length;p.min_tokens=length
        req={"prompt":case["PROMPT"],"prompt_token_ids":list(src.token_ids),"use_system_prompt":src.system_prompt_type,"modalities":["text"],"multi_modal_data":{"image":images}}
        t=time.perf_counter();out=list(engine.generate(prompts=[req],sampling_params_list=[p]))[-1];elapsed=time.perf_counter()-t
        assert len(out.prompt_token_ids)==11006 and len(out.outputs[0].token_ids)==length
        row={"group":group,"tokens":length,"seconds":elapsed}
        if group==0 and length==129:Path(mode+"-ar-ids.json").write_text(json.dumps(list(out.outputs[0].token_ids)))
        metrics=getattr(out,"metrics",None)
        if metrics:
            row["metrics"]={k:v for k,v in (metrics if isinstance(metrics,dict) else vars(metrics)).items() if isinstance(v,(float,int))}
        rows.append(row);Path(mode+"-phases.json").write_text(json.dumps(rows,indent=2));print("PHASE",row,flush=True)
    try:
        run(129,-1);run(1,-1)
        for i in range(7):
            for n in ((1,129) if i%2==0 else (129,1)):run(n,i)
        Path(os.environ["PHASE_MARKER"]).touch();run(129,7)
    finally:engine.close()
if __name__=="__main__":main()
