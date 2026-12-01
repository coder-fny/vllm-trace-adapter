"""Launch the customer's command unchanged and observe the first matching forward."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time


def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(20):
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.1)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vllm-trace wrap")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["wrap"]:
        argv.pop(0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--module", help="Target class name or module.QualifiedName; default: Transformer model entry points")
    parser.add_argument("--rank", type=int, default=0, help="Rank in the original deployment")
    if "--" in argv:
        sep = argv.index("--")
        args = parser.parse_args(argv[:sep])
        command = argv[sep+1:]
    else:
        parser.add_argument("command", help="A quoted startup command")
        args = parser.parse_args(argv)
        try:
            command = shlex.split(args.command)
        except ValueError as exc:
            parser.error(str(exc))
    env = os.environ.copy()
    while command and "=" in command[0]:
        key, value = command[0].split("=",1)
        if not key.isidentifier():
            break
        env[key] = value
        command.pop(0)
    if not command or args.rank < 0 or os.name != "posix":
        parser.error("a POSIX startup command and a non-negative rank are required")
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        # Chain any existing sitecustomize before installing our lazy torch hook.
        Path(tmp,"sitecustomize.py").write_text(
            "import sys, os, importlib.machinery\n"
            "paths=[p for p in sys.path if os.path.realpath(p)!=os.path.dirname(__file__)]\n"
            "spec=importlib.machinery.PathFinder.find_spec('sitecustomize', paths)\n"
            "if spec and spec.loader: spec.loader.exec_module(sys.modules[__name__])\n"
            "from vllm_trace.inject import install\ninstall()\n")
        env["PYTHONPATH"] = os.pathsep.join([tmp,*([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
        env["FORWARD_TRACE_CONFIG"] = json.dumps(dict(output=str(out),module=args.module,rank=args.rank))
        def terminate(signum, frame):
            raise SystemExit(128+signum)
        old_term=signal.signal(signal.SIGTERM,terminate)
        proc = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            while proc.poll() is None and not any((out/f).exists() for f in ("trace.json","error.json")):
                time.sleep(.1)
        finally:
            try:
                stop_group(proc)
            finally:
                signal.signal(signal.SIGTERM,old_term)
    if (out/"error.json").exists():
        print(f"Capture failed: {out/'error.json'}",file=sys.stderr)
        return 1
    if not (out/"trace.json").exists():
        print("Command ended before a matching Module call; check --module and --rank.",file=sys.stderr)
        return proc.returncode or 1
    from .report import render
    render(out)
    print(out/"forward.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
