"""Optional shape rule for vLLM's checkpoint-layout FP8 linear method."""
import torch


@torch.library.custom_op("vllm_trace::fp8_linear", mutates_args=())
def fp8_linear(x:torch.Tensor, weight:torch.Tensor, scale:torch.Tensor,
               bias:torch.Tensor | None) -> torch.Tensor:
    raise RuntimeError("vllm_trace::fp8_linear is shape-only")


@fp8_linear.register_fake
def fake_linear(x,weight,scale,bias):
    torch._check(x.shape[-1] == weight.shape[1])
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


class ShapeKernel:
    def input_quant_key(self):
        return None

    def apply_weights(self,layer,x,bias):
        scale = getattr(layer,"weight_scale_inv",None)
        if scale is None:
            scale = layer.weight_scale
        return fp8_linear(x,layer.weight,scale,bias)

