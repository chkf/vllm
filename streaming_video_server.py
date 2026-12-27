# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3-VL 流式视频问答服务。GET /health 检查引擎，WebSocket /ws 收发 JSON。"""

import argparse
import asyncio
import base64
import io
import logging
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from time import monotonic

import msgspec
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from tokenizers.decoders import DecodeStream

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import Gauge, get_metrics_snapshot

log = logging.getLogger("streaming_video")
MAX_SIDE = 640
MAX_MESSAGE = 4 * 1024 * 1024

# 按 Qwen3-VL 的 chat_template.json 拆开模板，整轮视频共享一个 user 前缀。
FIRST_USER = (
    "<|im_start|>system\n你是视频观察助手。请根据已看到的视频和对话回答问题，"
    "看不清或没有证据时请明确说明。<|im_end|>\n<|im_start|>user\n"
)
NEXT_USER = "<|im_end|>\n<|im_start|>user\n"
VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class Frame:
    frame_id: int
    timestamp: float
    image: Image.Image
    queued: float


@dataclass
class Question:
    question_id: str
    text: str
    queued: float


class ContextFull(Exception):
    pass


def decode_frame(data: str) -> Image.Image:
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            if max(image.size) > 200 * min(image.size):
                raise ValueError
            return image.convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "需要有效的 base64 JPEG，最多 1600 万像素，长宽比不超过 200"
        ) from exc


def make_video(frames: list[Frame], patch_size: int):
    size = frames[0].image.size
    images = [
        f.image if f.image.size == size else ImageOps.pad(f.image, size) for f in frames
    ]
    # 客户端已抽帧。用毫秒时间基表示非等间隔的绝对时间，禁止 HF 二次抽帧。
    indices = [round(f.timestamp * 1000) for f in frames]
    # 单帧也必须满足 temporal_patch_size。补帧不参与 ACK 或帧数统计。
    pad = -len(images) % patch_size
    images.extend([images[-1]] * pad)
    indices.extend([indices[-1]] * pad)
    total = max(indices[-1] + 1, len(indices))
    return np.stack(images), {
        "fps": 1000.0,
        "frames_indices": indices,
        "total_num_frames": total,
        "duration": total / 1000,
        "do_sample_frames": False,
    }


def sampling(max_tokens: int) -> SamplingParams:
    # OutputProcessor 在多段间共享反分词状态。按问题单独解码，隔离静默 token。
    return SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )


class Session:
    def __init__(
        self, engine: AsyncLLM, args: argparse.Namespace, outgoing: asyncio.Queue
    ):
        self.engine = engine
        self.args = args
        self.request_id = uuid.uuid4().hex
        self.outgoing = outgoing
        self.incoming: asyncio.Queue[Frame | Question] = asyncio.Queue(16)
        self.inputs: asyncio.Queue[StreamingInput] = asyncio.Queue(1)
        self.pending_frames = 0
        self.failed = False
        self.context = 0
        self.chunk_id = 0
        self.prefix = FIRST_USER
        self.tail: list[int] = []

    async def emit(self, kind: str, **fields):
        await self.outgoing.put(dict(type=kind, request_id=self.request_id, **fields))

    async def receive(self, ws: WebSocket) -> bool:
        last_ts = 0.0
        while True:
            start = monotonic()
            packet = await ws.receive()
            received = monotonic()
            if packet["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(packet["code"])
            try:
                msg = msgspec.json.decode(packet.get("text") or "")
                if not isinstance(msg, dict):
                    raise ValueError("消息必须是 JSON 对象")
                kind = msg.get("type")
                if kind in ("close", "reset"):
                    return kind == "reset"
                if kind == "frame":
                    fid, ts, data = (
                        msg.get("frame_id"),
                        msg.get("timestamp"),
                        msg.get("data"),
                    )
                    if type(fid) is not int or fid < 0 or not isinstance(data, str):
                        raise ValueError("frame_id 应为非负整数，data 应为字符串")
                    if type(ts) not in (int, float) or not last_ts <= ts <= 1e12:
                        raise ValueError("timestamp 应为非负、非递减的秒数")
                    image = await asyncio.to_thread(decode_frame, data)
                    item = Frame(fid, ts, image, monotonic())
                elif kind == "question":
                    qid, text = msg.get("question_id"), msg.get("text")
                    if not isinstance(qid, str) or not 1 <= len(qid) <= 128:
                        raise ValueError("question_id 应为 1 至 128 个字符")
                    if not isinstance(text, str) or not text.strip() or "<|" in text:
                        raise ValueError("问题不能为空或包含模板标记 <|")
                    item = Question(qid, text, received)
                else:
                    raise ValueError("未知消息类型")
            except (ValueError, OverflowError, RecursionError) as exc:
                await self.emit("error", code="invalid_message", message=str(exc))
                continue

            if self.failed:
                await self.emit("error", code="reset_required", message="请先 reset")
                continue
            if isinstance(item, Frame):
                last_ts = item.timestamp
                self.pending_frames += 1
                await self.emit("frame_ack", frame_id=item.frame_id, timestamp=last_ts)

            # 队列满时暂停读 WebSocket，让背压传到发送端。
            await self.incoming.put(item)
            log.debug(
                "request=%s type=%s id=%s timestamp=%s receive_wait_ms=%.1f "
                "parse_ms=%.1f backpressure_ms=%.1f pending_frames=%d",
                self.request_id,
                kind,
                item.frame_id if isinstance(item, Frame) else item.question_id,
                item.timestamp if isinstance(item, Frame) else None,
                (received - start) * 1000,
                (item.queued - received) * 1000,
                (monotonic() - item.queued) * 1000,
                self.pending_frames,
            )

    async def chunks(self) -> AsyncGenerator[list[Frame] | Question, None]:
        frames = []
        while True:
            item = await self.incoming.get()
            if isinstance(item, Frame):
                frames.append(item)
                if len(frames) < self.args.chunk_size:
                    continue
            # 问题是时间边界，先提交之前的零散帧，再单独提交问题。
            if frames:
                yield frames
                frames = []
            if isinstance(item, Question):
                yield item

    async def stream_inputs(self) -> AsyncGenerator[StreamingInput, None]:
        while True:
            yield await self.inputs.get()

    async def render(self, chunk: list[Frame] | Question):
        content = chunk.text + ASSISTANT if isinstance(chunk, Question) else VIDEO
        ids = await asyncio.to_thread(
            self.engine.get_tokenizer().encode,
            self.prefix + content,
            add_special_tokens=False,
        )
        prompt = TokensPrompt(prompt_token_ids=self.tail + ids)
        if self.context + len(prompt["prompt_token_ids"]) >= self.args.max_model_len:
            raise ContextFull
        if isinstance(chunk, list):
            vision = self.engine.model_config.hf_config.vision_config
            video = await asyncio.to_thread(
                make_video, chunk, vision.temporal_patch_size
            )
            prompt["multi_modal_data"] = {"video": video}
        # 只渲染增量。占位符展开后才能得到包含时间戳和视觉 token 的真实长度。
        (rendered,) = await self.engine.renderer.render_cmpl_async([prompt])
        return rendered

    async def process(
        self, chunk: list[Frame] | Question, outputs: AsyncIterator[RequestOutput]
    ):
        self.chunk_id += 1
        start = monotonic()
        question = isinstance(chunk, Question)
        queued = chunk.queued if question else chunk[0].queued
        rendered = await self.render(chunk)
        count = len(rendered["prompt_token_ids"])
        remaining = self.args.max_model_len - self.context - count
        if remaining < 1:
            raise ContextFull
        params = sampling(min(self.args.max_tokens, remaining) if question else 1)
        fields: dict[str, int | str] = {"chunk_id": self.chunk_id}
        if question:
            fields["question_id"] = chunk.question_id
            await self.emit("answer_start", **fields)
            decoder = DecodeStream(skip_special_tokens=True)
            tokenizer = self.engine.get_tokenizer().backend_tokenizer

        # 只允许一个待完成的 Chunk。vLLM 会主动拉取异步输入，不能无限预提交。
        submitted = monotonic()
        await self.inputs.put(StreamingInput(prompt=rendered, sampling_params=params))
        generated = 0
        first = None
        async for result in outputs:
            if result.finished:
                raise RuntimeError("vLLM 提前终止了会话")
            out = result.outputs[0]
            now = monotonic()
            if out.token_ids:
                generated += len(out.token_ids)
                last_token = out.token_ids[-1]
                if first is None:
                    first, first_count = now, generated
                if question:
                    text = "".join(
                        decoder.step(tokenizer, t) or "" for t in out.token_ids
                    )
                    if text:
                        await self.emit("answer_delta", text=text, **fields)
            # finished 属于整个请求，finish_reason 才标识本段结束。
            if out.finish_reason is not None:
                break
        else:
            raise RuntimeError("vLLM 输出流意外结束")

        if not generated and out.finish_reason == "length":
            raise ContextFull
        if first is None or out.finish_reason not in ("length", "stop"):
            raise RuntimeError(f"异常结束原因 {out.finish_reason}")

        # _update_request_as_session 丢弃上一段最后一个采样 token。
        # 静默段正好丢掉唯一的 token。回答被截断时，下一段需补回正文末 token。
        self.context += count + generated - 1
        self.tail = [last_token] if question and out.finish_reason == "length" else []
        self.prefix = NEXT_USER if question else ""
        if question:
            await self.emit("answer_end", finish_reason=out.finish_reason, **fields)
        else:
            self.pending_frames -= len(chunk)
            await self.emit(
                "chunk_processed", frame_ids=[f.frame_id for f in chunk], **fields
            )

        if self.args.debug:
            usage = next(
                (
                    m.value
                    for m in get_metrics_snapshot()
                    if isinstance(m, Gauge) and m.name == "vllm:kv_cache_usage_perc"
                ),
                None,
            )
            rate = (generated - first_count) / (now - first) if now > first else None
            log.debug(
                "request=%s chunk=%d type=%s ids=%s input=%d generated=%d "
                "retained_context=%d wait_ms=%.1f prepare_ms=%.1f "
                "engine_stream_ms=%.1f chunk_ms=%.1f ttft_ms=%s "
                "decode_tok_s=%s pending_frames=%d "
                "engine_kv_usage=%s num_cached_tokens=%s",
                self.request_id,
                self.chunk_id,
                "question" if question else "video",
                chunk.question_id if question else [f.frame_id for f in chunk],
                count,
                generated,
                self.context,
                (start - queued) * 1000,
                (submitted - start) * 1000,
                (now - submitted) * 1000,
                (now - start) * 1000,
                (first - queued) * 1000 if question else None,
                rate,
                self.pending_frames,
                usage,
                result.num_cached_tokens,
            )
        if generated >= remaining:
            raise ContextFull

    async def run(self):
        stream = self.engine.generate(
            self.stream_inputs(), sampling(1), self.request_id
        )
        chunk = None
        try:
            # 在等待下一段输入时取消也要 aclose，触发 AsyncLLM.generate 的 abort。
            async with aclosing(stream):
                async for chunk in self.chunks():
                    await self.process(chunk, stream)
        except ContextFull:
            code = "context_limit"
            message = f"上下文达到或将超过 {self.args.max_model_len} tokens，请 reset"
        except Exception:
            log.exception("request=%s inference failed", self.request_id)
            code, message = "inference_error", "推理失败，请 reset 或检查服务端日志"
        else:
            return

        self.failed = True
        while not self.incoming.empty():
            self.incoming.get_nowait()
        await self.emit(
            "error",
            code=code,
            message=message,
            chunk_id=self.chunk_id,
            question_id=chunk.question_id if isinstance(chunk, Question) else None,
        )


async def serve_socket(ws: WebSocket, engine: AsyncLLM, args: argparse.Namespace):
    await ws.accept()
    outgoing = asyncio.Queue(maxsize=64)

    async def send():
        while (event := await outgoing.get()) is not None:
            await asyncio.wait_for(ws.send_json(event), timeout=30)
        await ws.close()

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(send())
            event = "ready"
            while True:
                session = Session(engine, args, outgoing)
                await session.emit(
                    event, chunk_size=args.chunk_size, max_model_len=args.max_model_len
                )
                async with asyncio.TaskGroup() as tasks:
                    worker = tasks.create_task(session.run())
                    reset = await session.receive(ws)
                    worker.cancel()
                log.debug("request=%s session closed", session.request_id)
                if not reset:
                    await outgoing.put(None)
                    break
                # 旧请求已经关闭，单一发送队列保证 reset_done 后没有旧会话消息。
                event = "reset_done"
    except* (WebSocketDisconnect, OSError, TimeoutError):
        pass


def create_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=args.model,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=4,
                enable_prefix_caching=False,
                limit_mm_per_prompt={"image": 0, "video": 1},
                mm_processor_cache_gb=0,
                mm_processor_kwargs={
                    "videos_kwargs": {
                        "size": {"shortest_edge": 4096, "longest_edge": 2 * MAX_SIDE**2}
                    }
                },
            )
        )
        try:
            await engine.check_health()
            app.state.engine = engine
            yield
        finally:
            engine.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        try:
            await app.state.engine.check_health()
        except Exception:
            return JSONResponse({"ready": False}, status_code=503)
        return {"ready": True, "model": args.model}

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        await serve_socket(ws, app.state.engine, args)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.chunk_size <= 64:
        parser.error("--chunk-size must be between 1 and 64")
    if args.max_tokens < 1 or args.max_model_len < 2:
        parser.error("expected --max-tokens >= 1 and --max-model-len >= 2")
    return args


if __name__ == "__main__":
    options = parse_args()
    logging.basicConfig(level=logging.INFO)
    log.setLevel(logging.DEBUG if options.debug else logging.INFO)
    uvicorn.run(
        create_app(options),
        host=options.host,
        port=options.port,
        ws_max_size=MAX_MESSAGE,
        ws_max_queue=8,
        timeout_graceful_shutdown=15,
    )
