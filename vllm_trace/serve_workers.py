import json
import os
import traceback
from pathlib import Path

from .worker import run


class CaptureBeforeWeights:
    def load_model(self, **kwargs):
        request=json.loads(Path(os.environ["VLLM_TRACE_REQUEST_PATH"]).read_text())
        output=Path(request["output"])
        state={"rank":self.rank,"stage":"native worker before load_model"}
        try:
            result=run(request,self.rank,state,config=self.vllm_config,local_rank=self.local_rank)
            (output/f"rank-{self.rank}.json").write_text(json.dumps(result))
        except Exception as exc:
            state.update(message=str(exc),traceback=traceback.format_exc())
            (output/f"error-rank{self.rank}.json").write_text(json.dumps(state,indent=2))
            raise


def __getattr__(name):
    if name=="CaptureNPU":
        from vllm_ascend.worker.worker import NPUWorker
        return type(name,(CaptureBeforeWeights,NPUWorker),{"__module__":__name__})
    if name=="CaptureCPU":
        from vllm.v1.worker.cpu_worker import CPUWorker
        return type(name,(CaptureBeforeWeights,CPUWorker),{"__module__":__name__})
    if name=="CaptureGPU":
        from vllm.v1.worker.gpu_worker import Worker
        return type(name,(CaptureBeforeWeights,Worker),{"__module__":__name__})
    raise AttributeError(name)
