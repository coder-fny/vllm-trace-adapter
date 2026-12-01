# vLLM 外置 forward 抓图适配器

Ascend 用户使用 `vllm-trace wrap`。沿用能正常运行原生 `vllm serve` 的环境；issue #2 所用的 0.32.0 插件镜像需要显式设置 `VLLM_VERSION=0.32.0`。不同镜像应使用各自匹配的值。W8A8 模型沿用插件注册的量化方法，通用 `--shape-fp8-linear` 仅用于 FP8。逻辑模式在解析模型类之前调用插件的 worker 补丁入口。GLM5Next SFA 完整链路仍需 NPU 实机复测。

## 单 rank 抓图（0.3.0）

```bash
vllm-trace wrap --rank 1 --output ./trace-r1 "vllm serve /models/MyModel --tensor-parallel-size 2"
```

wrap 默认用一个进程抓逻辑 TP rank 0；用 --rank 指定其他分片。模型 ID、dtype、量化、TP 大小及模型相关参数沿用 serve 配置。HTTP 监听、服务预热、NUMA 绑核和真实多进程启动均跳过；不需要为被观测的逻辑 rank 分配同编号的物理设备。逻辑模式在构建配置时固定 executor 字段为 mp，但不创建 executor 或 distributed process group。all-reduce、all-gather、reduce-scatter 和 gather 由无数值实现的 shape 节点表示。已用 Llama 对照验证 all-reduce；不支持的通信不会自动替换为恒等映射。当前范围是单机逻辑 TP，不覆盖 DP/PP/EP。GPU 和 NPU 插件在构造配置或模型时仍可能检查硬件。单 rank 抓图没有原生 worker 初始化和调度器上下文。

需要原生 worker 初始化及原有多进程模式时使用 --all-ranks。

## 包装现有 vllm serve 命令

可以直接传一整条命令，支持前置环境变量和引号内的空格：

```bash
vllm-trace wrap --output ./trace-ascend-01 "ASCEND_RT_VISIBLE_DEVICES=0,1 vllm serve '/models/GLM Flash' --tensor-parallel-size 2"
```

命令字符串按 POSIX 引号拆分，不启动第二个 shell；变量展开由外层 shell 处理。已有 Bash 参数数组时，下面的分隔符写法能逐项保留数组参数。

在原有 Python 环境和 shell 里保留全部 export，把原命令接在分隔符后：

```bash
vllm-trace wrap --output runs/serve-01 --prompt-tokens 128 -- \
  vllm serve "$MODEL" "${SERVE_ARGS[@]}"
```

两种模式都使用当前 Python 环境的 vLLM CLI 解析和校验 serve 参数（包括配置文件），不监听 HTTP。--all-ranks 会从解析结果创建原生单机 executor，在 worker.load_model 边界改为假模型抓图。权重加载后处理、服务预热、编译优化和设备图均不在捕获范围内。可见设备、插件和原生库按原环境设置，不导出环境变量全集或原始命令行；vLLM 自身仍可能输出日志。request.json 记录生效配置的部分字段。

Ascend 路径仅接入标准 vllm_ascend.worker.worker.NPUWorker，使用插件注册的模型类与原生通信组，不提供通用 FP8 替代给 NPU。保留原来激活 CANN、torch_npu、vllm-ascend 的环境，以及原命令的量化和可见设备设置。当前实现使用与测试构建相同的 vLLM V1 Python 接口；其他版本、xlite/专用 worker、多节点、DP/PP/EP 或插件算子缺少 FakeTensor 实现时可能被拒绝或产生抓图错误。Ascend 尚未经过硬件验证。缺省场景没有后端 attention metadata；可用 --context-provider 传入对应插件版本的实现。报告中的图是预编译模型调用，不描述 ACL Graph 内部执行或实测 HCCL 流量。

本包在独立的 torchrun 子进程里构造假参数并抓取模型类的 eager forward。它使用已安装的 PyTorch 和 vLLM，不启动服务、不读取 checkpoint 权重。支持 Llama 和 GLM5Next 文本主干入口。已验证的组合为 Linux/WSL、Python 3.12、PyTorch 2.14.0+cpu 和 vLLM 0.34.1rc1.dev353+g94e09ea83.cpu。适配器使用 vLLM 私有接口，换构建后要重新验证。CUDA 路径尚未经 GPU 实机验证。

## 安装和运行

在已有相应硬件版 vLLM 的 Python 环境中执行：

```bash
python -m pip install --no-deps .
vllm-trace capture --model /path/to/llama-config --device cpu --tp 2 --output runs/llama-tp2
vllm-trace capture --model zai-org/GLM-5.3-Flash --device cuda --tp 1 \
  --prompt-tokens 128 --decode-steps 1 --output runs/glm-gpu-01
```

GPU 命令是待目标机器验证的抓图入口。单机 TP 由工具启动子进程，TP 数须与可见设备数及模型结构兼容。输出目录每次新建。模型参数可以是本地模型配置目录或 Hugging Face ID，可用 `--revision` 固定远端版本。第一版范围是 TP；DP、EP 调度不在此 CLI 的支持范围内。

## 抓图语义

- 模型在 FakeTensorMode 内构造。权重、输入是无实际数据的张量；分布式组和设备探测可以初始化真实资源。工具用 eager 配置，跳过权重加载和内核预热。图描述模型 forward 边界的操作。它不包含编译融合后的 kernel 时间线或实测显存。
- 默认的 prefill 和 decode 是独立的形状场景。decode 设置递增的 position；默认没有 scheduler block table、缓存数据或真实 attention metadata。不能凭此判断特化 decode 后端或缓存写入的数据内容。
- 在使用相同 vLLM 版本的项目内，可以提供 `--context-provider my_project.trace:build_context`。函数接收关键字参数 `config, model, rank, phase, query_tokens, past_tokens, device`，返回 `set_forward_context` 的关键字字典，须包含 `attn_metadata`，可包含 `slot_mapping`。它运行在每个 worker 的 fake 环境内，模块须能从该环境导入。该接口只负责传递元数据；不同模型的缓存布局和 attention metadata builder 由调用方提供。
- 如果你已构造了假模型和正确的上下文，也可以在已有 FakeTensorMode 和 vLLM forward context 中调用 `from vllm_trace.adapter import capture_forward`，然后传入模型、假 token ID 和位置。该函数不会把真实模型权重自动转换为假张量。
- `--shape-fp8-linear` 为显式可选的 FP8 线性层 shape 替代；保留 checkpoint 权重和 scale 操作数，导出节点名为 `vllm_trace.fp8_linear`。它只覆盖线性层，不覆盖 MoE 或稀疏索引器。GLM 的 MLA BF16 投影在假模型构造时直接采用运行时 BF16 布局。适配仅作用于该 worker 进程。
- 本机 GLM + FP8 shape 规则已通过早期 CPU FP8 内核选择，仍在构造 DSA 索引器时因 FakeTensor 无法执行 checkpoint 存储重绑定而失败。当前没有原生 GLM 完整 trace。

## 输出

成功时打开 `forward.html` 切换 rank 和阶段，选择节点查看输入（含可追溯的权重存储尺寸、操作数尺寸和 dtype）、输出、直接写入以及栈。等宽节点按 FX 图序排列。形状变换可在 `trace.json` 查看。写入关系来自运算 schema 声明和直接张量引用，尚未覆盖任意 storage alias。仅在追溯成功时标注权重名。

`request.json` 保存请求参数，`rank-N.json` 保存逐 rank 原始结果，`trace.json` 汇总所有 rank，`worker.log` 保存启动日志。失败返回非零状态，worker 异常包含阶段和堆栈，写入 `error-rankN.json`。启动器或系统提前终止的错误见 worker.log。

