"""Capture boundary for callers with an initialized model and forward context."""
import torch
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
    graph = make_fx(model, tracing_mode="fake", record_stack_traces=True)(ids, positions)
    parameters = {id(v):k for k,v in model.named_parameters()}
    origins, last_writer, rows = {}, {}, []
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
    return rows

