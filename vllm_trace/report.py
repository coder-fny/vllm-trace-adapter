import json
from html import escape
from pathlib import Path


def tensor(value):
    if isinstance(value, list):
        return " / ".join(map(tensor, value))
    if isinstance(value, dict):
        if "shape" in value:
            return f"[{' × '.join(map(str, value['shape']))}] {value['dtype']}"
        return " / ".join(map(tensor, value.values()))
    return "—"


def static_report(trace):
    """A readable offline document even in previews that suppress JavaScript."""
    rows = trace["nodes"]
    if not rows:
        return "<section>该次 forward 没有记录到张量算子。</section>"
    parts = ['<section><h2>算子执行顺序</h2>']
    for i, row in enumerate(rows):
        parts.append(f'<a class="chip" href="#s{i}">{i+1} · {escape(row["op"])}</a> ')
        if i < len(rows)-1:
            parts.append('<span aria-hidden="true">→ </span>')
    parts.append('</section><section><h2>张量详情</h2>')
    for i, row in enumerate(rows):
        parts.append(f'<div id="s{i}"><h3>{i+1} · {escape(row["op"])}</h3>')
        for arg in row["inputs"]:
            names = [w["name"]+" "+tensor(w["storage"]) for w in row["weights"] if w["operand"]==arg["id"]]
            text = f'{arg["id"]}　{tensor(arg["tensor"])}'
            if names:
                text += "　权重 " + ", ".join(names)
            parts.append(f'<div>{escape(text)}</div>')
        parts.append(f'<div>输出　{escape(tensor(row["output"]))}</div></div>')
    parts.append("</section>")
    return "".join(parts)


def timeline(trace):
    """Chrome trace events on a synthetic axis, one equal-width slice per call."""
    pid = trace["rank"] + 1
    label = f'{trace["model"]} · rank {trace["rank"]} · logical execution order'
    events = [{"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
               "args": {"name": label}}]
    tracks = {}
    locations = {}
    flow_id = 0
    for index, node in enumerate(trace["nodes"]):
        module = node["module"] or "forward"
        if module not in tracks:
            tracks[module] = len(tracks) + 1
            events.append({"ph": "M", "name": "thread_name", "pid": pid,
                           "tid": tracks[module], "args": {"name": module}})
        track = tracks[module]
        start = index * 10
        events.append({"ph": "X", "cat": "logical_forward", "pid": pid, "tid": track,
                       "name": node["op"], "ts": start, "dur": 8,
                       "args": {"ordinal": index + 1, "axis": "synthetic, not elapsed time",
                                **{key: node[key] for key in
                                   ("id", "inputs", "weights", "output", "writes")}}})
        for parent in node["deps"]:
            parent_track, parent_start = locations[parent]
            flow = {"cat": "forward_dependency", "name": "dependency", "id": flow_id, "pid": pid}
            events.append({**flow, "ph": "s", "tid": parent_track, "ts": parent_start + 6})
            events.append({**flow, "ph": "f", "bp": "e", "tid": track, "ts": start + 2})
            flow_id += 1
        locations[node["id"]] = (track, start)
    return {"traceEvents": events}


def render(out):
    trace=json.loads((out/"trace.json").read_text())
    (out/"trace_view.json").write_text(json.dumps(timeline(trace)), encoding="utf-8")
    template=Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    data=json.dumps(trace,ensure_ascii=False).replace("<","\\u003c")
    title = f'{trace["model"]} · rank {trace["rank"]} · {len(trace["nodes"])} 个算子'
    html = template.replace("<!--TITLE-->",escape(title)).replace("<!--FALLBACK-->",static_report(trace))
    (out/"forward.html").write_text(html.replace("/*TRACE*/",data),encoding="utf-8")
