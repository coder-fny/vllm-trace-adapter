"""Process-local entry hook. Importing this module does not initialize PyTorch."""
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

TARGET = "torch.nn.modules.module"
local = threading.local()


def install():
    if TARGET in sys.modules:
        instrument(sys.modules[TARGET])
        return

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(fullname,path)
            if spec and spec.loader:
                execute = spec.loader.exec_module
                def load(module):
                    execute(module)
                    instrument(module)
                spec.loader.exec_module = load
            return spec
    sys.meta_path.insert(0,Finder())


def instrument(namespace):
    options=json.loads(os.environ["FORWARD_TRACE_CONFIG"])
    out=Path(options["output"])
    original=namespace.Module._call_impl
    def wrapped(model,*args,**kwargs):
        cls=type(model)
        fullname=cls.__module__+"."+cls.__qualname__
        requested=options["module"]
        match=(requested in (cls.__name__,fullname) if requested else
               cls.__name__.endswith(("ForCausalLM","ForConditionalGeneration","ForMaskedLM")))
        if not match or getattr(local,"capturing",False):
            return original(model,*args,**kwargs)
        import torch
        dist=torch.distributed
        rank=dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK","0"))
        if rank!=options["rank"]:
            return original(model,*args,**kwargs)
        # Only one thread/process writes this run. A launcher owns the process group.
        try:
            fd=os.open(out/".claim",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        except FileExistsError:
            while True: time.sleep(1)
        os.close(fd)
        local.capturing=True
        try:
            from .core import capture
            result=capture(model,args,kwargs)
            result.update(model=fullname,rank=rank,torch=torch.__version__)
            name="trace.json"
        except Exception:
            result={"model":fullname,"rank":rank,"traceback":traceback.format_exc()}
            name="error.json"
        tmp=out/(name+".tmp")
        tmp.write_text(json.dumps(result,ensure_ascii=False))
        tmp.replace(out/name)
        while True: time.sleep(1)
    namespace.Module._call_impl=wrapped
