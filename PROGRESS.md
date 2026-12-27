# Qwen3-VL 流式视频问答进度

**当前进度**　已在 RTX 4090 上跑通[流式视频服务端](streaming_video_server.py)。
同一请求可以持续接收视频、静默观察、多轮问答，并能回忆只在早期画面出现的数字。
未修改 vLLM 内部源码。下一步先读 [Session.run()](streaming_video_server.py#L335)
和 [Session.process()](streaming_video_server.py#L234)，再决定如何调整实现。

## 阶段目标

| 阶段 | 验证目标 | 状态 |
| --- | --- | --- |
| 1. 流式问答 | 用 StreamingInput 分段输入视频，验证跨片段问答 | 单路已跑通，待补真实视频事件追问 |
| 2. 长会话显存 | 先研究[方案一的固定滑动窗口](reading_order.md#方案一-固定滑动窗口)，记录显存变化，检查淘汰旧 KV 后的位置编码和回答是否正确 | 已验证 CPU 调度行为，视频窗口尚未实现 |
| 3. 历史回看 | 从 GPU 或 CPU 缓存取回视觉特征，确认命中时跳过 ViT | 待记录 |
| 4. 多路并发 | 测量不同路数下的延迟和吞吐，定位调度、编码或生成瓶颈 | 待记录 |
| 5. 投机解码 | 在单路和多路视频问答中，验证投机解码能否缩短回答生成时间 | 待验证 |

## 单路流式问答实验清单

- [x] 记录实验环境、启动命令和视频采样参数。
- [x] 用合成画面构造连续片段 A、B，分别显示红色数字和黑色数字。
- [x] 输入 A 后只问字体颜色，保留数字作为未在问答中提及的细节。
- [x] 在同一会话追加 B，不重传 A。询问 B 的数字，再追问 A 中的数字。
- [x] 对照预期答案和实际输出，分别核对当前画面与历史追问。
- [ ] 在真实视频中标注只在 A 中发生的动作及时间点，按相同步骤复测。

参考 [StreamingInput 端到端测试](tests/v1/e2e/general/test_streaming_input.py)
和 [AsyncLLM 流式输入测试](tests/v1/streaming_input/test_async_llm_streaming.py)。

## 第一阶段复现

2026-12-13 使用本地 `main` 提交 `1b13e120aeeb`、Linux、单张 RTX 4090 24 GB，
模型为 `Qwen/Qwen3-VL-2B-Instruct` 的本地权重，未单独记录权重的 revision。
现有 `.venv` 中使用 Python 3.12.16、PyTorch 2.14.0+cu126、Transformers 5.25.1、
FastAPI 0.136.3 和 Uvicorn 0.56.0。其他依赖包括本仓库的 vLLM、websockets、
msgspec、NumPy、Pillow 和 tokenizers。此次做功能验证，后续性能实验按
[环境指南](docs/contributing/agent-workflow.md#environment-setup) 切换 Python 版本。

在仓库根目录使用已有环境和本地模型启动。

```bash
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 .venv/bin/python -u streaming_video_server.py \
    --model .cache/models/Qwen3-VL-2B-Instruct --host 127.0.0.1 --port 19877 \
    --max-model-len 16384 --gpu-memory-utilization 0.85 \
    --max-tokens 256 --chunk-size 2 --debug
```

`GET /health` 就绪时返回 `200` 和 `ready=true`、`model`，引擎检查失败返回 `503`。
默认监听 `127.0.0.1:8000`。上面的实测命令使用 `19877` 端口。
本地电脑跨机连接时可在可信内网绑定 GPU 服务器的内网地址，当前服务未配置鉴权或 TLS。

### WebSocket 协议

连接 `ws://127.0.0.1:19877/ws`。每条消息为一个 JSON 文本对象，单条上限 4 MiB。
客户端负责抽帧，按视频源时间顺序发送。下表中的消息分别举例。

| 客户端消息 | 约定 |
| --- | --- |
| `{"type":"frame","frame_id":1,"timestamp":0.5,"data":"<base64 JPEG>"}` | 非负整数帧号，时间戳为 0 到 10¹² 秒的非递减数值。JPEG 使用纯 Base64，最多 1600 万像素，长宽比不超过 200 |
| `{"type":"question","question_id":"q1","text":"刚刚发生了什么？"}` | ID 为 1 至 128 个字符，问题非空且不能包含 `<\|` |
| `{"type":"reset"}` | 取消旧请求、清空历史和待处理输入，保留连接，等 `reset_done` 后再发新输入 |
| `{"type":"close"}` | 结束会话并关闭连接，未完成的输入会被取消 |

服务端消息均带 `type` 和 `request_id`。重置后按新 ID 区分会话。

| 服务端消息 | 其他字段和含义 |
| --- | --- |
| `ready` / `reset_done` | `chunk_size`、`max_model_len`，新请求已就绪 |
| `frame_ack` | `frame_id`、`timestamp`，已接收并解码，尚未确认推理完成 |
| `chunk_processed` | `chunk_id`、`frame_ids`，这一组原始帧已完成推理 |
| `answer_start` → `answer_delta` → `answer_end` | 均含 `chunk_id`、`question_id`。按顺序拼接增量的 `text`，结束时读取 `finish_reason`，可能为 `stop` 或 `length` |
| `error` | `code`、`message`，处理中的错误还带 `chunk_id` 和可为空的 `question_id`。`invalid_message` 可直接纠正，`context_limit`、`inference_error`、`reset_required` 需重置 |

回答期间可以收到后续帧的 `frame_ack`，这些帧要等 `answer_end` 后才进入推理。
若恰好耗尽上下文，`answer_end` 后还会收到 `context_limit`。

### 读代码时重点看什么

1. [引擎与连接](streaming_video_server.py#L366)。FastAPI 启动时创建一次引擎。
   每次连接或重置创建独立的 `Session`，每个会话只调用一次 `AsyncLLM.generate()`。
   接收、推理和发送任务分开运行。断开或重置会关闭生成器，触发
   [AsyncLLM 的 abort](vllm/v1/engine/async_llm.py#L850)。
2. [收帧与分组](streaming_video_server.py#L132)。帧和问题共用容量 16 的 FIFO，
   输入流队列容量 1，发送队列容量 64。队列满时等待，不主动丢帧。
   遇到问题先提交前面不足一组的帧，每次只允许一个未完成的 Chunk。
3. [视频构造](streaming_video_server.py#L81)和[增量模板](streaming_video_server.py#L214)。
   JPEG 长边缩至最多 640，使用 `video` 模态。以毫秒为时间基表示源时间，关闭二次抽帧。
   按 `temporal_patch_size=2` 复制末帧补齐，补帧不计入回执。
   首段带 system 和 user 开头，同轮只追加视频占位符，提问时才补上 assistant 开头。
   对照 Qwen3-VL 的[时间戳](vllm/model_executor/models/qwen3_vl.py#L1139)、
   [占位符展开](vllm/model_executor/models/qwen3_vl.py#L1746)和
   [M-RoPE 位置计算](vllm/model_executor/models/qwen3_vl.py#L2697)。
4. [提交与输出](streaming_video_server.py#L234)。每个
   [StreamingInput](vllm/engine/protocol.py#L36) 独立携带采样参数。
   [AsyncLLM](vllm/v1/engine/async_llm.py#L632) 主动拉取输入。
   [OutputProcessor](vllm/v1/engine/output_processor.py#L882) 在段结束时保持
   `result.finished=False`，用 `out.finish_reason` 判断本段完成。
   服务端接收增量 Token ID，每个问题用独立的 `DecodeStream` 解码。
5. [调度器等待下一段](vllm/v1/core/sched/scheduler.py#L3191)时保留同一请求的 KV。
   [`_update_request_as_session`](vllm/v1/core/sched/scheduler.py#L2072)
   删除上一段最后一个采样 Token，保留其余输出，平移新视觉特征的偏移量并更新采样参数。
   服务端关闭了自动前缀缓存，未重发历史视频或完整对话。

### 已验证的结果

下表来自 RTX 4090 上通过 WebSocket 调用真实模型的功能测试。

| 场景 | 操作与结果 |
| --- | --- |
| 连续纯文本 | 让模型记住 832，后两轮依次回答 832 和 833 |
| 多段视频和多轮问答 | 依次输入数字 3、5、5，每个数字两帧。开头和末尾分别回答 3、5。回答后追加 9，回答 9。首段改为 7 也答对 |
| 追问未提及的细节 | A 在 0.5、1.0 秒显示红色 3 或 7，先只问颜色，均答“红色”。B 在 1.5、2.0 秒显示黑色 5，均答 5。再问开头的数字，两次分别答 3、7 |
| 真实视频 | `sample_demo_1.mp4` 从首帧到尾帧均匀抽 8 帧，分 4 段输入。模型回答“视频里的小孩戴着一副黑色的太阳镜，坐在床上翻阅一本打开的书。” |
| 零散帧和回答期间收帧 | 单帧 8 后立即提问，先处理该帧。回答期间确认了 4 张显示 2 的新帧，本轮仍答 8，下一轮答 2。另测 `--chunk-size 3`，补帧后正确识别 6 |
| 背压与截断 | 长回答期间连续发送 40 帧，全部按序确认、处理。回答达到 256 Token 截断后仍可继续问答 |
| 重置与隔离 | 回答中可重置，请求 ID 改变，追问旧画面答“没有”。两条同时连接的会话分别答 6 和 4 |
| 断开与退出 | 连续 3 次在回答中强制断开，后续等长首段的引擎 KV 占用均回到相同水平。主动关闭返回 1000。带连接 Ctrl+C 返回 1012，退出后未见残留 CUDA 计算进程 |
| 异常与上限 | 损坏 JPEG、非法消息可恢复。超长文本、累计视觉输入超限均返回 `context_limit`，可重置继续 |

**静默 Token 边界实验**　连续 5 段视频各采样 1 个 Token，展开后的输入长度共
`142 + 4 × 108 = 574`。追加含模板的 15809 个文本 Token，合计 16383。
在 16384 的上限下，模型恰好还能生成 1 个 Token，随后收到 `context_limit`。
结果与调度器逐段删除静默 Token 的逻辑一致。若保留了这 5 个 Token，最后一次追加将超限。

另用真实调度器和模拟模型输出核对 Token 序列、历史 M-RoPE 位置、取消后 KV 块释放，
并注入推理错误检查恢复流程。仓库相关 CPU 测试通过 28 项和 2 个子测试。
临时测试脚本未纳入项目。

### 当前限制和后续修改位置

- [SamplingParams](vllm/sampling_params.py#L731) 要求 `max_tokens >= 1`。
  静默观察仍会采样一次。若要支持纯 prefill，需要让调度器在预填充完成后直接等待下一段，
  保留全部输入并发出段结束事件，同时调整参数校验和上一段末 Token 的删除条件。
- 正常回答的结束符也会被删除。服务端在[下一轮前缀](streaming_video_server.py#L286)
  补回角色边界，`length` 截断时还会补回最后一个正文 Token。
  [前端请求状态](vllm/v1/engine/output_processor.py#L261) 尚未同步调度器保留的全部回答，
  因此服务端按每段 `输入数 + 生成数 − 1` 累加保留长度。改模板、停止条件或采样方式时需复测。
- [调试日志](streaming_video_server.py#L299) 记录排队、预处理、推理流耗时和待处理帧数。
  `receive_wait_ms` 包含等待客户端发送的空闲时间，无法单独测出网络耗时。
  `ttft_ms` 从服务端收到问题算到首个 Token，`decode_tok_s` 按首个输出之后的 Token 计算。
  `engine_kv_usage` 是引擎全局采样值，`num_cached_tokens` 无法衡量会话内的 KV 复用率。
- 当前上下文满后需要 `reset`。尚未实现 KV 淘汰、历史回看或无限时长输入。
  双连接只验证了隔离性，未测并发容量、长期显存趋势或投机解码收益。

参考 [PR #28973](https://github.com/vllm-project/vllm/pull/28973) 和
[PR #39642](https://github.com/vllm-project/vllm/pull/39642)，实现以上述本地提交为准。

## 第 5 阶段实验清单

- [ ] 以普通解码为基线，先验证 [N-gram](docs/features/speculative_decoding/n_gram.md)
  能否与当前 Qwen3-VL 和 StreamingInput 配合使用。
- [ ] 固定视频、提问时点和采样参数，用贪心解码对照两组输出，检查追加片段后有无漏字、重复或提前结束。
- [ ] 分别测试单路和多路，记录首 Token 延迟、Token 间延迟、输出吞吐、峰值显存和
  [草稿接受率](docs/features/speculative_decoding/acceptance_metrics.md)。
- [ ] 若测试的草稿模型启用了哈希前瞻，检查流式追加后重新计算 KV 时，块哈希是否与当前 Token 序列一致。

## 进度日志

### 2026-12-13

- 新增 [streaming_video_server.py](streaming_video_server.py)，完成原生 StreamingInput
  视频问答和跨轮追问验证。复现命令、协议、源码位置和实测结果见[第一阶段复现](#第一阶段复现)。
- 在 RTX 4090 上使用虚拟环境的 CUDA 12.6，运行[官方离线示例](examples/generate/multimodal/vision_language_offline.py)。
  本地 Qwen3-VL-2B-Instruct 根据 8 帧画面生成了关于婴儿戴眼镜看书的回答。
- 已跟踪从 `LLM.generate()` 到 EngineCore 接收 `ADD` 请求的过程。
  离线示例读到 [Scheduler.schedule()](vllm/v1/core/sched/scheduler.py#L1202) 的前缀缓存查询。
  后续可继续跟踪视觉编码预算、KV 块分配和请求从 `WAITING` 到 `RUNNING` 的变化。

### 2026-12-12

- 已有[源码阅读路线](reading_order.md)和示例阅读路线（原路径 `docs/examples/reading_order.md`，当前工作区未找到）。
- 根据项目规划整理了四阶段目标和首次实验清单。下一步是选定测试视频并标注事件。
