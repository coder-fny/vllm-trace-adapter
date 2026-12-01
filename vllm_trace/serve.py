"""Parse the original serve command; dispatch capture to its native local executor."""
import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

from .cli import positive, publish


def wrap(argv):
    parser = argparse.ArgumentParser(prog="vllm-trace wrap", usage='%(prog)s [options] "vllm serve MODEL [serve options]"')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=positive, default=128)
    parser.add_argument("--decode-steps", type=positive, default=1)
    parser.add_argument("--shape-fp8-linear", action="store_true")
    parser.add_argument("--context-provider")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank", type=int, default=0, help="Logical TP rank to simulate (default 0)")
    mode.add_argument("--all-ranks", action="store_true", help="Use native workers and real process groups")
    env = {}
    if "--" in argv:
        split = argv.index("--")
        opts = parser.parse_args(argv[:split])
        command = argv[split+1:]
    else:
        parser.add_argument("launch", metavar="COMMAND", help="One quoted vllm serve invocation; optional leading NAME=value assignments")
        opts = parser.parse_args(argv)
        try:
            command = shlex.split(opts.launch, posix=True)
        except ValueError as exc:
            parser.error(f"invalid quoting in launch command: {exc}")
        del opts.launch  # Never serialize raw argv or inline environment values.
        while command and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", command[0]):
            key, value = command.pop(0).split("=", 1)
            env[key] = value
    if command[:2] != ["vllm", "serve"]:
        parser.error("expected one vllm serve command in the adapter's Python environment")
    with patch.dict(os.environ, env):
        return run_serve(opts, command)


def run_serve(opts, command):
    from vllm.entrypoints.cli.main import main
    from vllm.entrypoints.cli.serve import ServeSubcommand

    def capture(args):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.executor.abstract import Executor

        if getattr(args,"model_tag",None):
            args.model = args.model_tag
        engine_args = AsyncEngineArgs.from_cli_args(args)
        if not opts.all_ranks:
            # Avoid automatic Ray/external-launcher selection based on logical TP size.
            engine_args.distributed_executor_backend = "mp"
        config = engine_args.create_engine_config(
            usage_context=UsageContext.OPENAI_API_SERVER)
        pc = config.parallel_config
        if not 0 <= opts.rank < pc.tensor_parallel_size:
            raise ValueError(f"--rank must be in [0, {pc.tensor_parallel_size})")
        if (pc.data_parallel_size, pc.pipeline_parallel_size) != (1,1) or pc.enable_expert_parallel or pc.world_size != pc.tensor_parallel_size:
            raise ValueError("wrap currently supports single-host TP; DP/PP/EP require additional rank orchestration")
        if pc.distributed_executor_backend not in ("mp","uni"):
            raise ValueError(f"unsupported executor: {pc.distributed_executor_backend}")
        workers = {"vllm.v1.worker.cpu_worker.CPUWorker":"CaptureCPU",
                   "vllm.v1.worker.gpu_worker.Worker":"CaptureGPU",
                   "vllm_ascend.worker.worker.NPUWorker":"CaptureNPU"}
        native_worker = pc.worker_cls
        if native_worker not in workers:
            raise ValueError(f"unadapted worker: {native_worker}")
        if opts.prompt_tokens+opts.decode_steps > config.model_config.max_model_len:
            raise ValueError("capture scenario exceeds the serve model length")
        output = opts.output.resolve()
        output.mkdir(parents=True,exist_ok=False)
        request = {**vars(opts),"output":str(output),"device":"auto","tp":pc.tensor_parallel_size,
                   "model":str(config.model_config.model),"original_worker":native_worker,
                   "executor":pc.distributed_executor_backend,"dtype":str(config.model_config.dtype),
                   "max_model_len":config.model_config.max_model_len,"quantization":config.model_config.quantization,
                   "compile_mode":str(config.compilation_config.mode),"kv_cache_dtype":config.cache_config.cache_dtype,
                   "max_num_seqs":config.scheduler_config.max_num_seqs,
                   "capture_scope":"pre-compile model forward; HTTP frontend not started"}
        request_path = output/"request.json"
        request_path.write_text(json.dumps(request,indent=2))
        if not opts.all_ranks:
            from .logical import topology
            from .worker import run
            import traceback
            state = {"rank":opts.rank,"stage":"logical topology"}
            try:
                with topology(pc.tensor_parallel_size,opts.rank):
                    result = run(request,opts.rank,state,config=config,local_rank=0)
            except Exception as exc:
                state.update(message=str(exc),traceback=traceback.format_exc())
                (output/f"error-rank{opts.rank}.json").write_text(json.dumps(state,indent=2))
                raise
            result["backend"] = "logical collective placeholders"
            (output/f"rank-{opts.rank}.json").write_text(json.dumps(result))
            return publish(output,request,pc.tensor_parallel_size,rank_ids=[opts.rank])
        pc.worker_cls = "vllm_trace.serve_workers."+workers[native_worker]
        with patch.dict(os.environ,{"VLLM_TRACE_REQUEST_PATH":str(request_path)}):
            executor = Executor.get_class(config)(config)
            try:
                publish(output,request,pc.tensor_parallel_size)
            finally:
                executor.shutdown()

    with patch.object(ServeSubcommand,"cmd",staticmethod(capture)), patch.object(sys,"argv",command):
        main()
    return 0
