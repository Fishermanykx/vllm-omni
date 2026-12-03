import copy, json, os, statistics, sys, time
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer
from vllm_omni import Omni
from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens, resolve_stop_token_ids

def main(mode):
    path=Path(f"{mode}.json")
    case=json.loads(Path("case.json").read_text())
    model=os.environ["HY4145_MODEL"]
    tok=AutoTokenizer.from_pretrained(model,trust_remote_code=True)
    src=build_prompt_tokens(case["PROMPT"],tok,task="it2i",bot_task="think_recaption",sys_type="en_unified",num_images=2)
    stops=resolve_stop_token_ids(task="it2i",bot_task="think_recaption",tokenizer=tok)
    images=[Image.open(f"input_1_{i}.png").convert("RGB") for i in range(2)]
    engine=Omni(model=model,deploy_config=mode+".yaml",trust_remote_code=True,log_stats=True,enforce_eager=True)
    result={"revision":"3bc533e127452bb697d7672e408e73d947b5c335","case_revision":"b16ac49b1f6d6b5bbf8f8156879622d07d14be3e","mode":mode,"times":[],"aligned":[],"texts":[],"token_ids":[]}
    def save():path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    def generate(extra=(),probe=False):
        params=copy.deepcopy(engine.default_sampling_params_list)
        p=params[0];p.seed=case["SEED"];p.stop_token_ids=stops
        p.temperature=0.;p.top_p=1.;p.top_k=-1;p.max_tokens=8192;p.detokenize=True;p.skip_special_tokens=False
        if probe:p.max_tokens=1;p.logprobs=10
        req={"prompt":case["PROMPT"],"prompt_token_ids":list(src.token_ids)+list(extra),"use_system_prompt":src.system_prompt_type,"modalities":["image"],"multi_modal_data":{"image":images}}
        start=time.perf_counter(); out=list(engine.generate(prompts=[req], sampling_params_list=params))[-1]
        elapsed=time.perf_counter()-start
        return elapsed,out.outputs[0],list(out.prompt_token_ids)
    try:
        for i in range(4):
            elapsed,o,context=generate()
            ids=list(o.token_ids)
            assert ids and o.finish_reason=="stop", (len(ids),o.finish_reason)
            result["times"].append(elapsed);result["texts"].append(o.text.lstrip("\n"));result["token_ids"].append(ids)
            result["input_tokens"]=len(context);result["stop_reason"]=str(o.stop_reason);save()
            print("FULL",i,len(context),len(ids),elapsed,flush=True)
        bf=result if mode=="bf16" else json.loads(Path("bf16.json").read_text())
        ids=bf["token_ids"][1]
        end=next((i for i,t in enumerate(ids) if t==tok.convert_tokens_to_ids("</recaption>")),len(ids)-1)
        positions=sorted(set(range(min(12,end+1)))|{round(j*end/31) for j in range(32)})
        for i in positions:
            _,o,ctx=generate(ids[:i],True)
            assert ctx==context+ids[:i],(i,len(context),len(ctx))
            probs={str(k):float(v.logprob) for k,v in o.logprobs[0].items()}
            result["aligned"].append(dict(position=i,ref=ids[i],top1=o.token_ids[0],logprobs=probs))
            save()
    finally:engine.close()
if __name__=="__main__":main(sys.argv[1])
