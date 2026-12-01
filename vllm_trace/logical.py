"""Model-parallel group metadata for one process; no process group is created."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from vllm.distributed import parallel_state


@torch.library.custom_op("vllm_trace::collective", mutates_args=())
def collective(x: torch.Tensor, kind: str, dim: int, size: int, rank: int) -> torch.Tensor:
    raise RuntimeError("Logical collective requires FakeTensorMode")


@collective.register_fake
def collective_shape(x, kind, dim, size, rank):
    shape = list(x.shape)
    if kind in ("all_gather", "gather"):
        shape[dim] *= size
    elif kind == "reduce_scatter":
        torch._check(shape[dim] % size == 0)
        shape[dim] //= size
    elif kind != "all_reduce":
        raise ValueError(f"Unknown logical collective {kind}")
    return x.new_empty(shape)


class LogicalGroup:
    def __init__(self, ranks, rank):
        self.ranks = ranks
        self.rank = rank
        self.local_rank = 0
        self.rank_in_group = ranks.index(rank)
        self.world_size = len(ranks)
        self.is_first_rank = self.rank_in_group == 0
        self.is_last_rank = self.rank_in_group == self.world_size-1

    def _op(self,x,kind,dim):
        if self.world_size == 1:
            return x
        return collective(x,kind,dim,self.world_size,self.rank_in_group)

    def all_reduce(self,x):
        return self._op(x,"all_reduce",0)

    def all_gather(self,x,dim=-1):
        return self._op(x,"all_gather",dim)

    def reduce_scatter(self,x,dim=-1):
        return self._op(x,"reduce_scatter",dim)

    def gather(self,x,dst=0,dim=-1):
        result=self._op(x,"gather",dim)
        return result if self.rank_in_group==dst else None


@contextmanager
def topology(tp, rank):
    if torch.distributed.is_initialized():
        raise RuntimeError("logical capture expects a process without initialized distributed groups")
    group=LogicalGroup(list(range(tp)),rank)
    singleton=LogicalGroup([rank],rank)
    with ExitStack() as stack:
        for name in ("_WORLD","_INNER_DP_WORLD","_TP","_ETP"):
            stack.enter_context(patch.object(parallel_state,name,group))
        for name in ("_PP","_DP","_DCP","_PCP"):
            stack.enter_context(patch.object(parallel_state,name,singleton))
        if hasattr(parallel_state, "_PP_SINGLE_STAGE"):
            stack.enter_context(patch.object(parallel_state,"_PP_SINGLE_STAGE",singleton))
        stack.enter_context(patch.object(parallel_state,"_NODE_COUNT",1))
        yield
