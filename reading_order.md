# vLLM 阅读路线

## 1. 引擎主线

1. [架构总览](docs/design/arch_overview.md)
2. [前缀缓存](docs/design/prefix_caching.md)
3. [Model Runner V2](docs/design/model_runner_v2.md)
4. [多进程](docs/design/multiprocessing.md)

## 2. Attention 和 KV 缓存

1. [Attention 后端](docs/design/attention_backends.md)
2. [混合 KV 管理](docs/design/hybrid_kv_cache_manager.md)
3. [KV 卸载的分层结构](docs/features/kv_offloading_usage.md#overview)
4. [HiSparse](docs/design/hisparse.md)
5. [ROCm Octave KV](docs/design/rocm_octave.md)

## 3. 编译与加速

1. [抢占与分块预填充](docs/configuration/optimization.md#preemption)
2. [优化等级](docs/design/optimization_levels.md)
3. [torch.compile](docs/design/torch_compile.md)
4. [CUDA Graphs](docs/design/cuda_graphs.md)
5. [算子融合](docs/design/fusions.md)
6. [vLLM 编译流程概览](docs/design/debug_vllm_compile.md#vllm-torchcompile-overview)

## 4. 投机解码

1. [投机解码的无损保证](docs/features/speculative_decoding/README.md#lossless-guarantees-of-speculative-decoding)

## 5. 算子与 MoE

1. [CustomOp](docs/design/custom_op.md)
2. [Fused MoE 模块](docs/design/fused_moe_modular_kernel.md)
3. [MoE 内核与后端](docs/design/moe_kernel_features.md)
4. [双批次重叠](docs/design/dbo.md)
5. [专家替换](docs/design/expert_substitution.md)

## 6. 分布式推理与负载均衡

1. [数据并行的内部负载均衡](docs/serving/data_parallel_deployment.md#internal-load-balancing)
2. [专家并行的负载均衡](docs/serving/expert_parallel_deployment.md#expert-parallel-load-balancer-eplb)
3. [Decode 上下文并行](docs/serving/context_parallel_deployment.md#decode-context-parallelism-dcp)

## 7. 多模态

1. [多模态输入处理](docs/design/mm_processing.md)
2. [编码器编译](docs/design/torch_compile_multimodal.md)
3. [视觉编码器 CUDA Graphs](docs/design/cuda_graphs_multimodal.md)
4. [共享内存传张量](docs/design/shm_tensor_arena.md)

## 8. 分离部署与监控

1. [Prefill 与 Decode 分离的工作流程](docs/features/disagg_prefill.md#development)
2. [NIXL 推送](docs/design/nixl_kv_push_connector.md)
3. [KV 租约续期](docs/design/nixl_kv_cache_lease.md)
4. [运行指标](docs/design/metrics.md)

## 9. 模型接入与插件

1. [Hugging Face 集成](docs/design/huggingface_integration.md)
2. [插件系统](docs/design/plugin_system.md)
3. [API 端点插件](docs/design/endpoint_plugins.md)
4. [输入输出插件](docs/design/io_processor_plugins.md)
5. [LoRA 加载插件](docs/design/lora_resolver_plugins.md)

## 10. 历史与弃用

1. [早期 Paged Attention](docs/design/paged_attention.md)
2. [vLLM IR](docs/design/vllm_ir.md)

## 附录 A　Qwen3-VL 流式视频问答项目阅读路线

按 [项目的五个阶段](PROGRESS.md#阶段目标)选读。第一遍只跟踪同一请求中的两段视频和一次提问。
重点观察第二段到来时，哪些 Token 已有 KV，哪些视觉特征需要重新计算，调度器如何确定追加位置。

### A.1　第一阶段先读的文档

| 顺序 | 推荐章节 | 带着什么问题读 |
| --- | --- | --- |
| 1 | [V1 进程架构](docs/design/arch_overview.md#v1-process-architecture)和[调度器](docs/design/arch_overview.md#scheduler) | 从 AsyncLLM 到 EngineCore，再到 GPU Worker，各自保留哪些请求状态？ |
| 2 | [多模态输入处理](docs/design/mm_processing.md#prompt-update-detection) | 一个视频占位符如何展开为与视觉特征对应的 Token 序列？ |
| 3 | [KV Block 数据结构](docs/design/prefix_caching.md#data-structure)、[分配](docs/design/prefix_caching.md#block-allocation)和[释放](docs/design/prefix_caching.md#free) | 请求怎样持有、追加和释放 KV 块？哪些块可以被淘汰？ |
| 4 | [抢占](docs/configuration/optimization.md#preemption)和[分块预填充](docs/configuration/optimization.md#chunked-prefill) | 显存或单步 Token 预算不足时，一段视频的预填充如何调度？ |
| 5 | [Model Runner V2](docs/design/model_runner_v2.md) | GPU Worker 怎样更新已有请求的状态和块表？先看 Persistent Batch 和 Async-First。 |
| 6 | [运行指标](docs/design/metrics.md#interval-calculations) | 如何区分排队、预填充和解码耗时？整条请求与单个问题的首 Token 延迟从何时起算？ |
| 7 | [多进程](docs/design/multiprocessing.md) | 断点没有命中时，如何判断代码在哪个进程执行？ |

服务端默认把客户端发来的每 2 帧组成一个视频 Chunk。引擎的 Chunked Prefill
按每步可用的 Token 预算拆分预填充任务，一个视频 Chunk 可以跨多个调度步。

### A.2　跟踪两段视频和一次提问

先看[间隔追加输入](tests/v1/e2e/general/test_streaming_input.py#L125)和
[逐段指定采样参数](tests/v1/e2e/general/test_streaming_input.py#L495)两个测试。
再对照[项目实测结果](PROGRESS.md#已验证的结果)，沿以下路径设置断点。

1. **生成输入**　从 [Session.run](streaming_video_server.py#L335) 进入
   [chunks](streaming_video_server.py#L195) 和 [process](streaming_video_server.py#L234)。
   看问题如何触发零散帧提交，以及视频和问题如何分别设置 `max_tokens`。
2. **展开视频**　从 [Session.render](streaming_video_server.py#L214) 跟到 Qwen3-VL 的
   [时间戳计算](vllm/model_executor/models/qwen3_vl.py#L949)和
   [视频占位符展开](vllm/model_executor/models/qwen3_vl.py#L1556)，比较渲染前后的 Token 数。
3. **进入引擎**　对照 [StreamingInput](vllm/engine/protocol.py#L36) 和
   [AsyncLLM._add_streaming_input_request](vllm/v1/engine/async_llm.py#L638)，
   看一次 `generate()` 如何接收同一请求的多段输入。
4. **调度第一段**　从 [Scheduler.schedule 的前缀缓存查询](vllm/v1/core/sched/scheduler.py#L1275)
   继续看[视觉编码预算](vllm/v1/core/sched/scheduler.py#L2388)和
   [KVCacheManager.allocate_slots](vllm/v1/core/kv_cache_manager.py#L519)。
   记录 `num_computed_tokens` 和本步分配的 KV 块。
5. **执行模型**　看 [Model Runner 添加请求](vllm/v1/worker/gpu/model_runner.py#L1399)、
   [M-RoPE 位置计算](vllm/model_executor/models/qwen3_vl.py#L2513)和
   [视觉编码](vllm/v1/worker/gpu/mm/encoder_runner.py#L185)。
6. **等待下一段**　看 [Scheduler._handle_stopped_request](vllm/v1/core/sched/scheduler.py#L3299)
   何时进入 `WAITING_FOR_STREAMING_REQ`。对照 [OutputProcessor](vllm/v1/engine/output_processor.py#L882)，
   理解本段已有 `finish_reason` 时，整个请求为何仍是 `finished=False`。
7. **追加第二段**　重点读 [Scheduler._update_request_as_session](vllm/v1/core/sched/scheduler.py#L2161)。
   比较追加前后的 `prompt_token_ids`、`num_computed_tokens`、`mm_position.offset`
   和 `sampling_params`。再跟一次调度，检查本步实际需要计算多少新 Token。
8. **提交问题**　回到 [Session.process](streaming_video_server.py#L246)，观察生成上限从
   1 切换到最多 256 个 Token（默认配置）。回答期间再发送两帧，检查它们何时收到
   `frame_ack`，何时进入推理，以及 `chunk_processed` 和 `answer_end` 的先后顺序。

最值得单独跑一遍的是[保留已计算输出的单元测试](tests/v1/streaming_input/test_scheduler_streaming.py#L385)。
用测试里的 Token ID 可以手算一次追加过程。

```text
第一段输入            [1, 2, 3]
模型采样              [10, 11]
已有 KV               [1, 2, 3, 10]
第二段输入            [4, 5]
追加后的上下文        [1, 2, 3, 10, 4, 5]
本次需要计算          [4, 5]
```

末尾的 `11` 刚被采样，还没有对应的 KV，追加时会被删除。静默视频段只采样一个 Token，
下一段到来时恰好删除它。回答因长度截断时，末尾可能是正文，需看[服务端如何补回](streaming_video_server.py#L286)。
再看[多模态追加测试](tests/v1/streaming_input/test_scheduler_streaming.py#L253)，手算新特征的偏移量。

### A.3　第二、三阶段的长会话与历史回看

#### 方案一 固定滑动窗口

目标是在同一请求中保留系统提示词、最近的视频和必要的问答，让旧视频逐段退出。
当前 [StreamingInput](vllm/engine/protocol.py#L36) 只能提交新输入和采样参数，
没有指定删除哪段历史的接口。即使服务端从队列里删掉旧帧，引擎仍会保留这些帧对应的 KV。
以下源码位置对应 `main` 提交 `db6f004d7f6b`。

| 顺序 | 源码入口 | 重点看什么 |
| --- | --- | --- |
| 1 | [Scheduler._update_request_as_session](vllm/v1/core/sched/scheduler.py#L2161) | 追加前如何检查总长度？删除上一段末尾的采样 Token 后，还保留哪些历史？ |
| 2 | [KVCacheManager.allocate_slots](vllm/v1/core/kv_cache_manager.py#L519) | 为什么在[分配新块前](vllm/v1/core/kv_cache_manager.py#L718)先尝试回收旧块？ |
| 3 | [SingleTypeKVCacheManager.remove_skipped_blocks](vllm/v1/core/single_type_kv_cache_manager.py#L820) | 哪些完整块能释放？为什么块表中原来的位置仍有 `null_block`？ |
| 4 | [FullAttentionManager](vllm/v1/core/single_type_kv_cache_manager.py#L882) | 为什么它继承的 [get_num_skipped_tokens](vllm/v1/core/single_type_kv_cache_manager.py#L860) 返回 0？ |
| 5 | [SlidingWindowManager](vllm/v1/core/single_type_kv_cache_manager.py#L1075) | [窗口边界计算](vllm/v1/core/single_type_kv_cache_manager.py#L1393)如何确定下一步可以跳过多少历史 Token？ |
| 6 | [test_sliding_window_remove_skipped_blocks](tests/v1/core/test_single_type_kv_cache_manager.py#L1080) | 窗口为 4、每块 2 个 Token 时，为什么算完第 5 个 Token 才能回收第一块？ |
| 7 | [Qwen3-VL 的 _get_mrope_input_positions](vllm/model_executor/models/qwen3_vl.py#L2513) | 视频特征的偏移量、网格尺寸和后续文本位置有什么关系？ |

**为什么当前服务不能直接滚动**

1. **模型还会读取旧 KV。** 本地 Qwen3-VL-2B-Instruct 的文本配置没有设置滑动窗口。
   [读取窗口大小](vllm/config/model.py#L1923)时得到 `None`，注意力层使用
   [FullAttentionManager](vllm/model_executor/layers/attention/attention.py#L797)。
   直接释放旧块会移除下一步仍需读取的数据。强制缩小可见范围会改变注意力计算，需另测回答质量。
2. **回收块后，累计长度仍在增长。** 滑动窗口可以将旧块归还给 vLLM 的块池，
   但 [Request.num_tokens](vllm/v1/request.py#L341) 仍按完整 Token 序列计数。
   [调度器检查累计长度](vllm/v1/core/sched/scheduler.py#L2169)时若超过 `max_model_len`，
   会[跳过新段并返回空的 `length` 结果](vllm/v1/core/sched/scheduler.py#L2221)。
   当前服务端还会[提前检查剩余空间](streaming_video_server.py#L243)，不足时要求 `reset`。
3. **视频和对话共用一条序列。** 普通窗口只按 Token 距离保留末尾内容，系统提示词也可能滑出。
   若按整段移除旧视频，还要同步[多模态特征偏移](vllm/v1/core/sched/scheduler.py#L2195)，
   确保后续 M-RoPE 位置与保留的 KV 一致。

**CPU 调度器对照实验**　使用真实调度器和模拟采样结果，每段输入 2 个 Token、采样 1 个，
每块容纳 2 个 Token，`max_model_len=16`。以下记录每段结束时请求占用的 KV 块数。

| 注意力配置 | 第 1 段 | 第 2 段 | 第 3 段 | 第 4 段 | 第 5 段 | 第 6 段 | 第 7 段 | 第 8 段 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 全注意力 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 拒绝追加 |
| 滑动窗口（4 个 Token） | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 拒绝追加 |

第 8 段到达时，去掉上一段的采样 Token 后仍有 14 个历史 Token。
加上新输入和预留的采样位置，两组都得到 `14 + 2 + 1 = 17 > 16`。
可对照仓库的[超长追加测试](tests/v1/streaming_input/test_scheduler_streaming.py#L812)。
本实验只验证调度和块回收，未运行 Qwen3-VL 视频推理。

#### 三种缓存与历史回看

| 缓存 | 保存的内容 | 命中后可省去的计算 |
| --- | --- | --- |
| [MM Processor Cache](docs/configuration/optimization.md#multi-modal-caching) | 多模态处理器输出 | 对相同输入重复做预处理 |
| [Encoder Cache](vllm/v1/core/encoder_cache_manager.py#L26) | 视觉编码器生成的特征 | 对相同画面重复运行 ViT |
| [KV Cache](vllm/v1/core/kv_cache_manager.py#L519) | Transformer 各层已计算的 Key 和 Value | 对已有上下文重复做预填充 |

当前服务端关闭了自动前缀缓存（APC），同一请求仍可继续使用已计算的 KV。
研究长会话时，先对照 [KV 块释放](vllm/v1/core/kv_cache_manager.py#L814)、
[混合 KV 管理](docs/design/hybrid_kv_cache_manager.md)和 [KV 卸载](docs/features/kv_offloading_usage.md#overview)。
特别关注淘汰活跃请求的历史 KV 后，模型还能访问哪些内容，后续位置编码是否仍然正确。

研究回看时，先跟踪 [EncoderCacheManager 的命中判断](vllm/v1/core/encoder_cache_manager.py#L204)
和 [GPU 上的 EncoderCache](vllm/v1/worker/gpu/mm/encoder_cache.py#L10)，检查命中后是否跳过 ViT。
涉及注意力计算或跨进程传输时，再查 [Attention 后端](docs/design/attention_backends.md)
和[共享内存传张量](docs/design/shm_tensor_arena.md)。

### A.4　第四、五阶段的并发与加速

- **视觉编码耗时高**　先读[编码器编译](docs/design/torch_compile_multimodal.md)和
  [视觉编码器 CUDA Graphs 的视频支持](docs/design/cuda_graphs_multimodal.md#video-inference-support)。
- **模型执行开销高**　结合 [torch.compile](docs/design/torch_compile.md) 和
  [CUDA Graphs](docs/design/cuda_graphs.md) 分析单路与多路的差异。
- **回答解码耗时高**　读[投机解码的无损保证](docs/features/speculative_decoding/README.md#lossless-guarantees-of-speculative-decoding)，
  再按[第五阶段实验清单](PROGRESS.md#第-5-阶段实验清单)对照普通解码。

单张 RTX 4090 跑 Qwen3-VL-2B 时，可暂缓第 5、6、9、10 章，以及第 8 章的分离部署和 NIXL。
HiSparse、ROCm 等特定模型或硬件相关内容也可留到需要时再读。
