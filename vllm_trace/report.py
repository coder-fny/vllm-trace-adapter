import json
from pathlib import Path


def render(out):
    trace=json.loads((out/"trace.json").read_text())
    template=Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    data=json.dumps(trace,ensure_ascii=False).replace("<","\\u003c")
    (out/"forward.html").write_text(template.replace("/*TRACE*/",data),encoding="utf-8")
