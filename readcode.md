# vLLM 源码阅读地图

以在线文本生成为主线。先追踪启动时各组件如何创建，再跟随一条请求，看它如何被调度、执行并返回结果。优先级按学习推理引擎原理的目标划分。

**当前进度**　已读完 [API Server 启动流程](vllm/entrypoints/launchers/api_server/entry.py)。下一步从 [AsyncLLM.from_vllm_config()](vllm/v1/engine/async_llm.py#L275) 开始。

## 八条源码主线

| 主线 | 源码入口 | 阅读时重点回答的问题 |
|---|---|---|
| 1. API Server 启动 | [entry.py](vllm/entrypoints/launchers/api_server/entry.py) → [launcher.py](vllm/entrypoints/launchers/launcher.py) | 谁创建引擎客户端？HTTP 服务何时开始接收请求？ |
| 2. 引擎初始化 | [async_llm.py](vllm/v1/engine/async_llm.py) → [core_client.py](vllm/v1/engine/core_client.py) → [core.py](vllm/v1/engine/core.py) | EngineCore 如何启动？模型权重、KV Cache 和调度器何时就绪？ |
| 3. 请求处理 | [聊天接口](vllm/entrypoints/openai/chat_completion/serving.py) → [AsyncLLM.generate()](vllm/v1/engine/async_llm.py#L776) → [输入处理](vllm/v1/engine/input_processor.py) | 聊天消息如何套用模板、分词并提交给引擎？ |
| 4. 引擎主循环 | [run_busy_loop()](vllm/v1/engine/core.py#L1883) → [step()](vllm/v1/engine/core.py#L695) | 每轮如何调度、执行模型、更新请求？再对照 step_with_batch_queue()。 |
| 5. 请求调度 | [Scheduler.schedule()](vllm/v1/core/sched/scheduler.py#L809) | 哪些请求能进入这一轮？每个请求分到多少 Token？ |
| 6. KV Cache 管理 | [allocate_slots()](vllm/v1/core/kv_cache_manager.py#L519) → [block_pool.py](vllm/v1/core/block_pool.py) | 缓存块如何分配、复用和释放？ |
| 7. GPU 模型执行 | [gpu_worker.py](vllm/v1/worker/gpu_worker.py) → [execute_model()](vllm/v1/worker/gpu/model_runner.py#L1962) → [sample_tokens()](vllm/v1/worker/gpu/model_runner.py#L2407) | 如何组织批次、运行模型并采样下一个 Token？ |
| 8. 输出返回 | [输出接收任务](vllm/v1/engine/async_llm.py#L906) → [process_outputs()](vllm/v1/engine/output_processor.py#L766) | 如何把 Token ID 转回文本，并送到对应请求的输出流？ |

## 目录速查

路径相对于仓库中的 [vllm/](vllm/) 包。

| 目录 | 功能 | 优先级 |
|---|---|---|
| [entrypoints/](vllm/entrypoints/) | API、命令行和离线推理入口 | 高 |
| [v1/](vllm/v1/) | 推理引擎、调度、执行和缓存管理 | 最高 |
| [engine/](vllm/engine/) | 引擎参数和接口定义 | 高 |
| [config/](vllm/config/) | 模型、并行、缓存和调度等配置 | 高 |
| [model_executor/](vllm/model_executor/) | 模型定义、权重加载、神经网络层和算子实现 | 最高 |
| [distributed/](vllm/distributed/) | 张量并行、流水线并行、专家并行和通信 | 高 |
| [compilation/](vllm/compilation/) | 模型编译、计算图优化和 CUDA Graph | 高 |
| [kernels/](vllm/kernels/) | 底层计算内核 | 高 |
| [vllm_flash_attn/](vllm/vllm_flash_attn/) | FlashAttention 相关实现 | 高 |
| [tokenizers/](vllm/tokenizers/) | 分词器 | 中 |
| [renderers/](vllm/renderers/) | 提示词与模型输入构造 | 中 |
| [multimodal/](vllm/multimodal/) | 图片、视频、音频等多模态输入处理 | 中 |
| [lora/](vllm/lora/) | LoRA 推理支持 | 中 |
| [platforms/](vllm/platforms/) | CUDA、ROCm、CPU 等硬件平台适配 | 中 |
| [transformers_utils/](vllm/transformers_utils/) | Hugging Face Transformers 适配 | 中 |
| [device_allocator/](vllm/device_allocator/) | 设备内存分配 | 中 |
| [reasoning/](vllm/reasoning/) | 推理模型输出解析 | 低 |
| [tool_parsers/](vllm/tool_parsers/) | 工具调用解析 | 低 |
| [benchmarks/](vllm/benchmarks/) | 性能测试 | 中 |
| [profiler/](vllm/profiler/) | 性能分析 | 中 |
| [plugins/](vllm/plugins/) | 插件扩展机制 | 低 |
| [tracing/](vllm/tracing/) | 链路追踪 | 低 |
| [utils/](vllm/utils/) | 通用工具函数 | 按需 |
| [logging_utils/](vllm/logging_utils/) | 日志工具 | 按需 |

## 深入 v1/

| 路径 | 重点 |
|---|---|
| [engine/](vllm/v1/engine/) | 引擎主循环、进程通信、输入与输出处理 |
| [core/](vllm/v1/core/) | 调度策略、KV Cache 管理 |
| [executor/](vllm/v1/executor/) | 将执行任务派发给 Worker |
| [worker/](vllm/v1/worker/) | 设备初始化、模型加载和执行 |
| [attention/](vllm/v1/attention/) | 注意力后端 |
| [sample/](vllm/v1/sample/) | Token 采样 |
| [spec_decode/](vllm/v1/spec_decode/) | 推测解码 |
| [structured_output/](vllm/v1/structured_output/) | 结构化输出 |
| [kv_offload/](vllm/v1/kv_offload/) | KV Cache 卸载 |
| [metrics/](vllm/v1/metrics/) | 性能指标 |
| [request.py](vllm/v1/request.py) | 请求数据结构 |
| [outputs.py](vllm/v1/outputs.py) | 输出数据结构 |

## 建议阅读顺序

1. **系统初始化**　从 entry.py 进入 async_llm.py、core_client.py，追到 EngineCore 初始化和 GPUWorker 加载模型。
2. **一次完整推理**　从聊天接口跟踪一条请求，经过输入处理、引擎主循环和调度器，最后看结果如何返回。
3. **核心性能机制**　结合多个并发请求理解连续批处理、分块预填充、KV Cache 与前缀复用，再读 GPU Model Runner 和注意力后端。
4. **高级优化**　按兴趣深入 CUDA Graph、Torch 编译、推测解码、张量并行、专家并行和 CUDA/Triton 内核。
