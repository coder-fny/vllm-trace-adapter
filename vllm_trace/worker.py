"""One isolated capture process per TP rank."""
import json
import os
import sys
import traceback
from contextlib import ExitStack
from importlib.metadata import version
from importlib import import_module
from pathlib import Path
from unittest.mock import patch


def run(request, rank, state, *, config=None, local_rank=None):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from .adapter import capture_forward

    device = current_platform.device_type
    if device not in ("cpu","cuda","npu") or request["device"] not in ("auto",device):
        raise ValueError(f"requested {request['device']}, installed vLLM selected {device}")
    initialized = config is not None
    if device == "npu" and not initialized:
        raise ValueError("use wrap -- vllm serve ... for the native Ascend worker")
    backend = current_platform.dist_backend
    if local_rank is None:
        local_rank = int(os.environ["LOCAL_RANK"])
    if device == "cuda":
        torch.cuda.set_device(local_rank)
    if device == "npu":
        device_name = torch.npu.get_device_name(torch.npu.current_device())
    else:
        device_name = torch.cuda.get_device_name(local_rank) if device == "cuda" else "CPU"
    state["stage"] = "engine configuration"
    if not initialized:
        config = EngineArgs(model=request["model"],revision=request["revision"],dtype=request["dtype"],
            max_model_len=request["prompt_tokens"]+request["decode_steps"],
            tensor_parallel_size=request["tp"],skip_tokenizer_init=True,
            enforce_eager=True,enable_prefix_caching=False).create_engine_config()
    architectures = config.model_config.hf_config.architectures
    if device == "npu":
        if not request.get("all_ranks", False):
            # Logical mode skips NPUWorker.__init__, which normally installs
            # worker-side patches separately from the global platform patches.
            from vllm_ascend.utils import adapt_patch
            adapt_patch()
        from vllm.model_executor.model_loader.utils import get_model_architecture
        Model, _ = get_model_architecture(config.model_config)
    elif "Glm5NextForConditionalGeneration" in architectures or "Glm5NextForCausalLM" in architectures:
        from vllm.models.glm5next import Glm5NextForCausalLM as Model
    elif "LlamaForCausalLM" in architectures:
        from vllm.model_executor.models.llama import LlamaForCausalLM as Model
    else:
        raise ValueError(f"no model adapter for {architectures}")
    state["stage"] = "parallel groups"
    result = {"rank":rank,"platform":device,"hardware":device_name,"model_class":Model.__name__,
              "torch":torch.__version__,"vllm":version("vllm"),"backend":backend,
              "metadata":"shape scenarios only; no scheduler block tables or attention metadata",
              "adaptations":[],"phases":{}}
    provider = None
    if device == "npu":
        result["plugin_versions"] = {p: version(p) for p in ("vllm-ascend", "torch-npu")}
        result["resolved_model"] = f"{Model.__module__}.{Model.__qualname__}"
        if request["shape_fp8_linear"]:
            raise ValueError("the generic FP8 shape rule is not an Ascend quantization rule")
    if request["context_provider"]:
        module, function = request["context_provider"].split(":", 1)
        provider = getattr(import_module(module), function)
        result["metadata"] = request["context_provider"]
    with ExitStack() as stack:
        stack.enter_context(set_current_vllm_config(config))
        if not initialized:
            init_distributed_environment(world_size=request["tp"],rank=rank,local_rank=local_rank,
                                         distributed_init_method="env://",backend=backend)
            initialize_model_parallel(request["tp"],1,backend=backend)
        if request["tp"]>1:
            import vllm.model_executor.layers.vocab_parallel_embedding as vocab
            wrapped = vocab.get_masked_input_and_mask
            if hasattr(wrapped,"__wrapped__"):
                stack.enter_context(patch.object(vocab,"get_masked_input_and_mask",wrapped.__wrapped__))
                result["adaptations"].append("FX traces eager vocab mask helper")
        if request["shape_fp8_linear"]:
            import vllm.model_executor.layers.quantization.fp8 as fp8
            from .fp8 import ShapeKernel
            stack.enter_context(patch.object(fp8,"init_fp8_linear_kernel",lambda **kw:ShapeKernel()))
            result["adaptations"].append("vllm_trace.fp8_linear: shape-only checkpoint weight and scale")
        if device != "npu" and Model.__name__ == "Glm5NextForCausalLM":
            # The KDA conv replaces its weight loader after reshaping its parameter.
            # FakeTensor can discard that Python attribute. No weights are loaded.
            from vllm.models.glm5next.common import kda
            original_linear = kda.ColumnParallelLinear
            def kda_linear(*args, **kwargs):
                layer = original_linear(*args, **kwargs)
                if not hasattr(layer.weight, "weight_loader"):
                    layer.weight.weight_loader = layer.weight_loader
                return layer
            stack.enter_context(patch.object(kda, "ColumnParallelLinear", kda_linear))
            result["adaptations"].append("preserve loader attribute on fake KDA projection weights")
            from vllm.models.glm5next.common import attention
            stack.enter_context(patch.object(attention, "bf16_linear",
                                             lambda build, quant_config: build(quant_config=None)))
            result["adaptations"].append("construct runtime BF16 MLA projections directly; omit checkpoint repacking")
        state["stage"]="fake model construction"
        stack.enter_context(torch.no_grad())
        stack.enter_context(set_default_torch_dtype(config.model_config.dtype))
        stack.enter_context(FakeTensorMode(allow_fallback_kernels=False))
        stack.enter_context(torch.device(device))
        model=Model(vllm_config=config).eval()
        if device=="cpu":
            from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
            for layer in model.modules():
                if isinstance(layer,LinearBase) and isinstance(layer.quant_method,UnquantizedLinearMethod):
                    layer.cpu_linear=torch.nn.functional.linear
            result["adaptations"].append("CPU unquantized linear uses torch linear without weight packing")
        length=request["prompt_tokens"]
        for step in range(request["decode_steps"]+1):
            name="prefill" if step==0 else f"decode-{step}"
            n=length if step==0 else 1
            start=0 if step==0 else length+step-1
            state["stage"]=name
            ids=torch.empty(n,dtype=torch.long)
            positions=torch.arange(start,start+n)
            context = {"attn_metadata": None}
            if provider:
                context = provider(config=config, model=model, rank=rank, phase=name,
                                   query_tokens=n, past_tokens=start, device=device)
                if not isinstance(context, dict) or context.get("attn_metadata") is None:
                    raise ValueError("context provider must supply attn_metadata")
            context["skip_compiled"] = True
            with set_forward_context(vllm_config=config,num_tokens=n,**context):
                nodes=capture_forward(model,ids,positions)
            result["phases"][name]={"query_tokens":n,"position_start":start,"nodes":nodes}
    return result


def main():
    request=json.loads(Path(sys.argv[1]).read_text())
    output=Path(request["output"])
    rank=int(os.environ["RANK"])
    state={"rank":rank,"stage":"imports"}
    try:
        result=run(request,rank,state)
        (output/f"rank-{rank}.json").write_text(json.dumps(result))
    except Exception as exc:
        state.update(error=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        (output/f"error-rank{rank}.json").write_text(json.dumps(state,indent=2))
        raise


if __name__=="__main__":
    main()

