import functools,os,json
from pathlib import Path
from collections import Counter
def install(cls,name):
    original=getattr(cls,name,None)
    if original is None:return
    @functools.wraps(original)
    def measured(self,*args,**kwargs):
        marker=os.environ.get("DIT_MEMORY_MARKER")
        if not marker or not Path(marker).is_file():return original(self,*args,**kwargs)
        import torch
        layers=Counter()
        for m in self.model_runner.pipeline.modules():
            x=getattr(m,'w13_weight',None);y=getattr(m,'w2_weight',None)
            if x is not None and y is not None:
                layers[(str(x.dtype),str(y.dtype),m.moe_config.ep_size)]+=1
        assert layers
        n=torch.npu;n.synchronize();n.reset_peak_memory_stats()
        result=original(self,*args,**kwargs)
        n.synchronize();rank=torch.distributed.get_rank()
        data={"layers":[[list(k),v] for k,v in layers.items()],"rank":rank,"peak_bytes":n.max_memory_allocated(),"reserved_bytes":n.max_memory_reserved()}
        Path(marker+"."+str(rank)+".json").write_text(json.dumps(data))
        return result
    setattr(cls,name,measured)
