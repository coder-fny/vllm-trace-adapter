# 从已有命令抓取一次 forward
在运行原命令的 Linux Python / PyTorch 环境安装本工具。客户无需修改入口代码或传模型对象。

```bash
python -m pip install --no-deps .
vllm-trace wrap --output ./trace-01 "vllm serve /models/GLM-5.3-Flash --config serve.yaml"
vllm-trace wrap --output ./trace-02 --module MyNetwork -- python infer.py --config job.yaml
```

继承环境变量与工作目录。命令字符串支持 POSIX 引号和前置环境变量赋值；shell 数组等请使用分隔符形式，现有启动脚本也可以用 `-- bash launch.sh`。输出目录须是新路径。

工具通过临时 PYTHONPATH 在客户的 Python 进程内安装 PyTorch 调用钩子。默认匹配类名以 ForCausalLM、ForConditionalGeneration 或 ForMaskedLM 结尾的模型。自定义模型和编译包装器可用 --module 指定实际发生 Module 调用的类名或完整类路径。选定 rank（默认 0）第一次命中时，捕获当次参数和当前 Python 上下文，在 FakeTensor 模式中以假参数执行一次 forward，成功写出文件后结束本次启动的进程组。服务若在预热中调用模型，抓到的是预热；服务仍在等待请求则需要正常请求来触发。工具不会伪造请求或自动探测所有可能的入口。

## 输出

- trace.json 记录 dispatcher 算子、模块、张量输入与输出、权重名称及存储形状、dtype、stride、storage ID、offset、按 schema 声明的写入以及依赖。共享 storage 的读写按保守顺序建边。自定义算子内部未声明的读写不可见。
- forward.html 是由本次 trace 生成的离线泳道图。选择算子可查看输入（含权重）、输出和依赖箭头。
- trace_view.json 使用 Chrome Trace Event 格式，可在 Perfetto 中打开。模块映射为轨道，算子按调用序号等宽排列，flow 表示采集器记录的依赖。横轴是逻辑顺序，不能用于计算耗时、等待或设备利用率。后端将权重预打包为不透明句柄时，图中只能显示 dispatcher 可见的参数。
- error.json 保存目标调用抓取失败时的类型与堆栈。文件不会记录输入张量的数值。

## 执行边界

客户命令按原方式初始化：模型权重可能实际加载，设备和通信组可能实际创建，早于目标调用的代码按原样执行。工具不负责逻辑 rank 模拟、框架启动、设备初始化或 attention metadata 构造；--rank 只筛选原命令中的 rank。FakeTensor 只覆盖被截获的 forward，不保证其他 rank 或初始化不执行计算。模型如何对外部全局状态做 Python 侧读写取决于客户实现。

需要 Python 启动时启用 site 并保留 PYTHONPATH。远端节点、已启动的服务、显式绕过 Module 调用的 .forward(...)、编译引擎完全接管的路径需要额外的接入验证。缺失 fake/meta 实现、依赖 tensor 数值的 Python 分支、上下文中保存的未转换真实缓存或不支持 storage 的特殊张量可能导致失败。该实现不读取 vLLM 或 vllm-ascend 私有 API。当前已验证 CPU PyTorch 示例，未验证目标 NPU 环境。
