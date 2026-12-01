"""Record dispatcher-visible operations and conservative fake-storage dependencies."""
from collections import defaultdict
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten_with_path, tree_map, keystr


def spec(t):
    return {"shape":list(t.shape),"dtype":str(t.dtype).removeprefix("torch."),
            "device":str(t.device),"stride":list(t.stride()),"offset":t.storage_offset()}


def tensors(obj):
    return [(keystr(k),v) for k,v in tree_flatten_with_path(obj)[0] if isinstance(v,torch.Tensor)]


class Recorder(TorchDispatchMode):
    def __init__(self,names,stack):
        self.names=names
        self.stack=stack
        self.rows=[]
        self.writer={}
        self.readers=defaultdict(set)
        self.source={}
        self.storage_ids={}
        self.keep=[]
        self.last_collective=None

    def storage(self,t):
        handle=t.untyped_storage()
        # Keep the storage alive so allocator reuse cannot merge unrelated objects.
        return self.storage_ids.setdefault(handle,len(self.storage_ids))

    def describe(self,t):
        return {**spec(t),"storage":self.storage(t)}

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        uid="op"+str(len(self.rows))
        inputs=[];weights=[];deps=set();read=set();writes=set();written=[]
        for pos,arg in enumerate(op._schema.arguments):
            val=args[pos] if pos<len(args) else kwargs.get(arg.name)
            for path,t in tensors(val):
                label=arg.name+path
                storage=self.storage(t)
                read.add(storage)
                if id(t) in self.source:
                    deps.add(self.source[id(t)])
                inputs.append({"id":label,"tensor":self.describe(t)})
                for param,stored in self.names.get(storage,[]):
                    weights.append({"operand":label,"name":param,"storage":stored})
                if arg.alias_info and arg.alias_info.is_write:
                    writes.add(storage);written.append(label)
        deps.update(self.writer[s] for s in read if s in self.writer)
        for s in writes:
            deps.update(self.readers.pop(s,set()))
            self.writer[s]=uid
        for s in read-writes:
            self.readers[s].add(uid)
        result=op(*args,**kwargs)
        for _,t in tensors(result):
            self.source[id(t)]=uid
            self.keep.append(t)
        target=str(op)
        if target.startswith(("c10d.","_c10d_functional.")):
            if self.last_collective: deps.add(self.last_collective)
            self.last_collective=uid
        metadata=tree_map(lambda v:self.describe(v) if isinstance(v,torch.Tensor) else None,result)
        self.rows.append({"id":uid,"kind":"call_function","op":target,"module":self.stack[-1] if self.stack else "",
                          "inputs":inputs,"weights":weights,"output":metadata,"writes":written,
                          "deps":sorted(deps,key=lambda n:int(n[2:])),"source":""})
        return result


def capture(model,args,kwargs):
    stack=[];hooks=[]
    with torch.no_grad(),FakeTensorMode(allow_fallback_kernels=False, allow_non_fake_inputs=True) as mode:
        fake=lambda t: mode.from_tensor(t) if isinstance(t,torch.Tensor) else t
        args,kwargs=tree_map(fake,(args,kwargs))
        state={k:fake(v) for k,v in [*model.named_parameters(remove_duplicate=False),
                                     *model.named_buffers(remove_duplicate=False)]}
        names=defaultdict(list)
        rec=Recorder(names,stack)
        for k,_ in model.named_parameters(remove_duplicate=False):
            t=state[k];names[rec.storage(t)].append((k,spec(t)))
        # A shared module can run under several parents (e.g. vLLM's cached RoPE).
        # Resolve its registered path relative to the active caller on each call.
        paths = defaultdict(dict)
        for path, module in model.named_modules(remove_duplicate=False):
            parent, _, _child = path.rpartition(".")
            paths[module].setdefault(parent, path)
        for module, by_parent in paths.items():
            default_path = next(iter(by_parent.values()))
            def enter(m, a, aliases=by_parent, default=default_path):
                stack.append(aliases.get(stack[-1] if stack else "", default))
            def leave(m,a,result): stack.pop()
            hooks.append(module.register_forward_pre_hook(enter))
            hooks.append(module.register_forward_hook(leave,always_call=True))
        try:
            with rec:
                result=torch.func.functional_call(model,state,args,kwargs,tie_weights=False)
        finally:
            for h in hooks:h.remove()
        return {"schema":1,"mode":"fake-forward","nodes":rec.rows,
                "inputs":{k:rec.describe(t) for k,t in tensors((args,kwargs))},
                "outputs":{k:rec.describe(t) for k,t in tensors(result)}}
