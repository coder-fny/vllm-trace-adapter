import argparse
import json
import subprocess
import sys
from pathlib import Path
from importlib.resources import files


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["wrap"]:
        from .serve import wrap
        return wrap(argv[1:])
    parser = argparse.ArgumentParser(prog="vllm-trace")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("wrap", help="Capture a vllm serve command (use this entry point on Ascend)")
    capture = sub.add_parser("capture")
    capture.add_argument("--model", required=True)
    capture.add_argument("--revision")
    capture.add_argument("--tp", type=positive, default=1)
    capture.add_argument("--prompt-tokens", type=positive, default=128)
    capture.add_argument("--decode-steps", type=positive, default=1)
    capture.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    capture.add_argument("--context-provider", metavar="MODULE:FUNCTION",
                         help="Importable trusted local factory returning set_forward_context keyword arguments")
    capture.add_argument("--dtype", default="auto", choices=("auto","float32","float16","bfloat16"))
    capture.add_argument("--shape-fp8-linear", action="store_true",
                         help="Trace an explicit shape-only FP8 linear op with weight and scale operands")
    capture.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError:
        parser.error(f"output directory already exists: {output}; choose a new run directory")
    request = {**vars(args), "output": str(output)}
    if Path(args.model).exists():
        request["model"] = str(Path(args.model).resolve())
    request_path = output / "request.json"
    request_path.write_text(json.dumps(request, indent=2))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={args.tp}", "--module", "vllm_trace.worker", str(request_path)]
    with (output / "worker.log").open("w") as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        print(f"Capture failed. See {output}/error-rank*.json and worker.log", file=sys.stderr)
        return run.returncode
    return publish(output,request,args.tp)


def publish(output,request,tp,rank_ids=None):
    ranks = [json.loads((output / f"rank-{i}.json").read_text()) for i in (range(tp) if rank_ids is None else rank_ids)]
    bundle = json.dumps({"schema":1, "request":request, "ranks":ranks}, ensure_ascii=False)
    (output / "trace.json").write_text(bundle, encoding="utf-8")
    template = files("vllm_trace").joinpath("viewer.html").read_text(encoding="utf-8")
    (output / "forward.html").write_text(template.replace("/*DATA*/",bundle.replace("<","\\u003c")),encoding="utf-8")
    print(output / "forward.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())

