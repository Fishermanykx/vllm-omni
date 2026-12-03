import json, os, time
from pathlib import Path
from collections import Counter
from functools import wraps
def observe(cls):
    orig=cls.execute_model
    @wraps(orig)
    def execute(self,*a,**kw):
        flag=Path(os.environ["PHASE_MARKER"])
        if not flag.exists():
            return orig(self,*a,**kw)
        import torch
        n=torch.npu
        rank=torch.distributed.get_rank()
        if not hasattr(self,"_phase_weights"):
            layers=Counter()
            sizes=0
            for m in self.model_runner.model.modules():
                x=getattr(m,"w13_weight",None); y=getattr(m,"w2_weight",None)
                if x is None or y is None:continue
                layers[(str(x.dtype),str(y.dtype),type(getattr(m,"quant_method",None)).__name__)]+=1
                sizes+=sum(w.numel()*w.element_size() for w in (x,y))
            assert layers
            self._phase_weights={"expert_layers":[[list(k),v] for k,v in layers.items()],"expert_weight_bytes":sizes}
            n.synchronize();self._phase_pre=n.memory_allocated();n.reset_peak_memory_stats()
        sched=a[0] if a else kw.get("scheduler_output")
        count=getattr(sched,"total_num_scheduled_tokens",None)
        n.synchronize()
        start=time.perf_counter()
        out=orig(self,*a,**kw)
        n.synchronize()
        duration=time.perf_counter()-start
        with flag.with_suffix("."+str(rank)+".jsonl").open("a") as log:
            print(json.dumps([count,duration]),file=log)
        data={**self._phase_weights,"rank":rank,"initial":self._phase_pre,"peak":n.max_memory_allocated(),"reserved_peak":n.max_memory_reserved()}
        flag.with_suffix("."+str(rank)+".json").write_text(json.dumps(data))
        return out
    cls.execute_model=execute
