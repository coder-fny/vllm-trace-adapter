"""Capture boundary for callers with an initialized model and forward context."""
import torch
import operator
from torch.fx.experimental.proxy_tensor import make_fx
from torch._subclasses.fake_tensor import FakeTensor


def describe(value):
    if isinstance(value, torch.Tensor):
        return {"shape":list(value.shape), "dtype":str(value.dtype).removeprefix("torch.")}
    if isinstance(value,(tuple,list)):
        return [describe(v) for v in value]
    return None


def capture_forward(model, ids, positions):
    """Call inside FakeTensorMode and the caller's vLLM forward context."""
    if not all(isinstance(t, FakeTensor) for t in (ids, positions, *model.parameters())):
        raise ValueError("capture_forward expects fake inputs and fake model parameters")
    def forward(token_ids, token_positions):
        return model(token_ids, token_positions)
    forward._orig_mod = model  # Root used by make_fx's module-stack tracer.
    graph = make_fx(forward, tracing_mode="fake", record_stack_traces=True,
                    record_module_stack=True)(ids, positions)
    parameters = {id(v):k for k,v in model.named_parameters()}
    origins, last_writer, rows = {}, {}, []
    last_collective = None
    readers = {}
    writers = {}
    def storages(value):
        if isinstance(value, torch.Tensor):
            yield value.untyped_storage()._cdata
        elif isinstance(value,(tuple,list)):
            for item in value:
                yield from storages(item)
    def arguments(value,path):
        if isinstance(value,torch.fx.Node):
            yield {"producer":value.name,"argument":path}
        elif isinstance(value,(tuple,list,dict)):
            for key,item in (value.items() if isinstance(value,dict) else enumerate(value)):
                yield from arguments(item,f"{path}[{key}]")
    for node in graph.graph.nodes:
        parents = list(node.all_input_nodes)
        if node.op == "get_attr":
            value = getattr(graph, node.target)
            parameter = parameters.get(id(value))
            if parameter:
                origins[node] = parameter
        schema = getattr(node.target, "_schema", None)
        weights = []
        for p in parents:
            if p in origins:
                weights.append({"name":origins[p],"operand":p.name,
                                "storage":describe(model.get_parameter(origins[p]))})
        deps = list(dict.fromkeys(last_writer.get(p,p).name for p in parents))
        rows.append({"id":node.name,"kind":node.op,"op":str(node.target),
                     "inputs":[{"id":p.name,"tensor":describe(p.meta.get("val"))} for p in parents],
                     "weights":weights,"deps":deps,"output":describe(node.meta.get("val")),
                     "source":node.meta.get("stack_trace","")})
        row = rows[-1]
        stack = node.meta.get("nn_module_stack", {})
        row["module"] = list(stack.values())[-1][0] if stack else ""
        row["arguments"] = [*arguments(node.args,"args"),*arguments(node.kwargs,"kwargs")]
        if node.target is operator.getitem and isinstance(node.args[1],int):
            row["selected_index"] = node.args[1]
        if str(node.target) in ("aten.t.default","aten.alias.default","aten.view.default","aten.detach.default") and parents and parents[0] in origins:
            origins[node] = origins[parents[0]]
        if schema:
            if str(node.target) == "vllm_trace.collective.default":
                rows[-1]["collective"] = dict(zip(("kind","dim","size","rank"),node.args[1:]))
                rows[-1]["op"] = f"vllm_trace.{node.args[1]}.placeholder"
            for index,arg in enumerate(schema.arguments):
                if arg.alias_info and arg.alias_info.is_write:
                    value = node.args[index] if index < len(node.args) else node.kwargs.get(arg.name)
                    for operand in (value if isinstance(value,(list,tuple)) else [value]):
                        if isinstance(operand,torch.fx.Node):
                            last_writer[operand] = node
                            rows[-1].setdefault("writes",[]).append(operand.name)
        # RAW, WAR and WAW constraints across tensor views sharing fake storage.
        used = {s for p in parents for s in storages(p.meta.get("val"))}
        changed = {s for p in parents if p.name in row.get("writes",())
                   for s in storages(p.meta.get("val"))}
        extra = [writers[s] for s in used if s in writers]
        for s in changed:
            extra.extend(readers.pop(s, ()))
            writers[s] = node.name
        for s in used - changed:
            readers.setdefault(s,[]).append(node.name)
        if row.get("collective") or str(node.target).startswith("c10d."):
            if last_collective:
                extra.append(last_collective)
            last_collective = node.name
        row["deps"] = list(dict.fromkeys(deps + extra))
    return rows

