# voxprep

**让你的 AI 听得见。** 任何音视频进去，字幕和带时间戳的文字稿出来，AI 的回答还能指到录音里的具体秒数。
不用 API key，不用装 PyTorch，也不用装 FFmpeg。

[![PyPI](https://img.shields.io/pypi/v/voxprep)](https://pypi.org/project/voxprep/)
[![Python](https://img.shields.io/pypi/pyversions/voxprep)](https://pypi.org/project/voxprep/)
[![CI](https://github.com/LL333111/voxprep/actions/workflows/ci.yml/badge.svg)](https://github.com/LL333111/voxprep/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![voxprep MCP server](https://glama.ai/mcp/servers/LL333111/voxprep/badges/score.svg)](https://glama.ai/mcp/servers/LL333111/voxprep)

[English](README.md)

```bash
pip install voxprep
voxprep subtitle 讲座.mp4            # 输出 讲座.srt
voxprep transcribe 讲座.mp4 -f md    # 输出 讲座.transcript.md，给 AI 读
```

就这两行。语音模型在你自己的 CPU 上跑，录音不上传，也不用注册任何账号。
（中文录音加 `--language zh`，见下面"选哪个语音模型"。）

![voxprep 转写 35 分钟的 NASA 播客，Claude 据此回答问题，并标出每句话在录音里的时间](https://raw.githubusercontent.com/LL333111/voxprep/main/docs/demo.gif)

35 分钟的 NASA 播客先变成文字稿，Claude 根据它回答问题，答案里每一句都带着录音里的时间点。
画面是真实运行的输出，脚本在 [examples/ask.py](examples/ask.py)。

发布前在 70 多段真实录音上测出来的数字：

- **有长停顿的录音，错误率减半**（9.8% → 4.3%）：Whisper 跳过的话会单独重发，
  它在静音上编出来的"Thank you."、"请不吝点赞订阅"会被去掉。
- **字幕起点和真实时间只差 0.07 秒**（中位数），文件切成多少段都一样。
- **3 小时的文件 3 分钟准备好**，内存约 1 GB。

## 交给你的 AI 助手

Claude、Cursor 这些自己听不了音频。装一次 voxprep，以后直接问"会议.mp4 里最后定了什么"就行。

**Claude Code**（需要先装 [uv](https://docs.astral.sh/uv/)）：

```text
/plugin marketplace add LL333111/voxprep
/plugin install voxprep@voxprep
```

**Claude Desktop、Cursor、Windsurf 等支持 MCP 的工具**：在 MCP 配置里加上：

```json
{
  "mcpServers": {
    "voxprep": { "command": "uvx", "args": ["--from", "voxprep[mcp]", "voxprep", "mcp"] }
  }
}
```

**Codex、Gemini CLI 等读规则文件的工具**：

```bash
pip install voxprep
voxprep install-skill           # Claude Code：把 skill 装进 ~/.claude/skills/
voxprep install-skill --print   # 其他工具：把输出贴进 AGENTS.md
```

每个命令都支持 `--json`。安装细节和首次运行的注意事项见 [docs/agents.md](docs/agents.md)。

## 回答能指到具体哪一秒

把文字稿交给 Claude，它回答里的每条引用都能换算回录音里的时间。
我们测下来，英文 100%、中文 90% 落在正确的句子上。

```python
import anthropic

msg = anthropic.Anthropic().messages.create(
    model="claude-opus-5-5",
    max_tokens=2000,
    messages=[{"role": "user", "content": [
        t.to_claude(title="周会"),             # 开启 citations 的 document 块
        {"type": "text", "text": "上线日期最后怎么定的？"},
    ]}],
)
for block in msg.content:
    if block.type == "text":
        print(block.text)
        for c in block.citations or []:
            start, end = t.locate(c)            # 录音里的秒数
            print(f"  在第 {start:.0f} 秒")
```


其他聊天模型：

```python
t = vp.transcribe("会议.mp4")
t.to_markdown()        # "[00:12:41] 文本" 格式
t.estimate_tokens()    # 能不能放进上下文窗口
```

## 它替你做了什么

- **什么文件都能读。** MP4、MKV、MOV、M4A、MP3、Opus、FLAC、WAV、5.1 声道，甚至下载到一半的坏文件，
  只要 FFmpeg 能读就行，而且不用你装 FFmpeg。
- **只在没人说话的地方切。** 超过模型上限才切，切点放在 Silero 语音检测模型找到的停顿上；
  一直不停嘴的话，就切在最安静的那一刻。
- **时间轴始终是一条。** 每一段都还原到原文件的时间轴上。切段转写和整段转写的准确率相差不到 1 个百分点。
- **修掉语音模型常犯的错。** 跳过的话单独重发；静音和音乐上凭空编出来的字去掉；
  还是缺的地方列在 `possible_gaps` 里，不会假装没事。
- **要什么格式有什么格式。** SRT、VTT、带时间戳的 Markdown、纯文本、JSON，或者带引用的 Claude document。
- **轻。** 只依赖 numpy、PyAV 和 onnxruntime，装完约 200 MB。Windows、macOS、Linux，Python 3.11+。

## 选哪个语音模型

`voxprep subtitle 讲座.mp4` 会自己挑：

| 你有什么 | voxprep 用什么 | 说明 |
| --- | --- | --- |
| 什么都没有 | 本地模型，在 CPU 上跑 | 英文用 NVIDIA Parakeet：20 分钟演讲词错误率 6.6%，笔记本上约 5 倍实时，只下载一次（660 MB）。免费、离线 |
| `GROQ_API_KEY`（[免费申请](https://console.groq.com/keys)） | Groq Whisper | 最快：一小时录音约一分钟。同一段演讲 5.8% |
| `OPENAI_API_KEY` | OpenAI gpt-transcribe | 想要字幕时间最准，加 `--model whisper-1` |

```bash
pip install "voxprep[groq]"     # 用 Groq 或 OpenAI 时再装（同一个客户端）
```

- 想自己指定就加 `--via groq|openai|local`。设了 key 时录音会发给对应的服务；
  `--via local`（或设 `VOXPREP_VIA=local`）让所有录音都留在本机。
- 本地默认模型只认英文。**普通话、粤语、日语、韩语加 `--language zh`**（或 `yue`、`ja`、`ko`），
  改用 SenseVoice（240 MB）。其他语言用 Groq 或 OpenAI；用错了，voxprep 跑完第一分钟就会停下来提醒你。
- 别的模型效果会更好时，voxprep 会告诉你。不想看提醒就设 `VOXPREP_QUIET=1`。

## 用你自己的模型

voxprep 准备好音频，你调用任何模型，voxprep 再把结果拼回去：

```python
import voxprep as vp

result = vp.prepare("通话.m4a", target="openai")   # 或者 max_mb=..., max_seconds=..., fmt=...
texts = [my_model(chunk.to_bytes()) for chunk in result.chunks]
vp.stitch(result, texts).refine().to_srt("通话.srt")
```

模型返回什么，`stitch` 都能接：带分段的 OpenAI 风格 JSON、SRT、VTT，或者纯文本。
没有时间戳的纯文本，会按句子分布到这一段检测到的人声上。

命令行也一样：

```bash
voxprep prepare 讲座.mp4 --for custom --max-mb 10 --max-sec 300 --format wav -o chunks
# ……把 chunks/chunk_000.wav 等发给你的模型，结果存成 chunks/chunk_000.txt……
voxprep stitch chunks -o 讲座.srt
```

更多命令：

```bash
voxprep inspect 讲座.mp4                # 时长、格式、静音比例，以及哪些模型能直接用
voxprep presets                         # 所有 preset 及其限制
voxprep ref-clip 播客.mp4 --for cosyvoice  # 挑出最干净的一段人声，给 TTS 声音克隆做参考
```

## 支持的模型

| Preset | 模型 | voxprep 遵守的限制 |
| --- | --- | --- |
| `openai` | OpenAI 转写（gpt-transcribe、whisper-1、gpt-4o-*-transcribe） | 24 MB |
| `groq` | Groq Whisper | 24 MB；避免出现不足 10 秒的段（按 10 秒计费） |
| `gemini` | Gemini 音频（直接上传） | 14 MB；切成 5 分钟一段，时间戳更准 |
| `parakeet` | NVIDIA Parakeet TDT（内置英文模型） | 20 秒 |
| `sensevoice` | SenseVoice / FunASR | 28 秒 |
| `qwen3-asr-flash` | 通义 Qwen3-ASR-Flash | 9.5 MB，290 秒 |


其他模型用 `--for custom`，自己指定 `--max-mb`、`--max-sec`、`--rate`、`--format`。
`ref-clip` 的 preset 有 `f5`、`cosyvoice`、`qwen3-tts`、`generic`。

## 用真实录音测过

发布前，70 多段录音用 Groq、OpenAI、Gemini 和内置本地模型完整跑了一遍：播客、会议、电话音质、
人声底下垫音乐和咖啡馆噪音、削波和音量极低的音频、长达 3 小时的文件，覆盖英语、普通话和粤语。

单元测试和正确性 benchmark（每段都不超限、每个切点都在停顿上、拼回后的时间误差 1 毫秒以内）
在 CI 里跑 Windows、macOS、Linux 三个系统，CI 还会在三个系统上真的下载本地模型并转写：

```bash
uv run pytest
uv run python benchmarks/bench_correctness.py
```

## 和其他工具比

- **pydub 加手写循环**：要装系统 FFmpeg，各家 API 的限制要自己查，时间戳要自己对，模型漏掉的句子也要自己找。
- **faster-whisper / WhisperX**：在自己机器上跑 Whisper，最好有 GPU。voxprep 是套在任何模型外面的那一层：
  云端 API、你自己的模型、或者内置的 CPU 模型，修正方法和输出格式都是同一套。
- **silero-vad**：用的是同一个语音检测模型，但 voxprep 跑在 onnxruntime 上，不用装 PyTorch。

## 还没有的

- 区分说话人（谁说了什么）。
- 英语、普通话、粤语、日语、韩语以外语言的本地模型。
- 直接读链接：请先把文件下载下来。

缺了什么？[提个 issue](https://github.com/LL333111/voxprep/issues)，或者看
[CONTRIBUTING.md](CONTRIBUTING.md)；加一个新模型通常只是一小段 preset。

## 许可证

MIT。内置 Silero VAD v6（MIT）。PyAV 的 wheel 里带有 FFmpeg 库（LGPL）。

内置本地模型不在包里，也不是 MIT 许可。voxprep 在第一次使用时下载，ONNX 版本由 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 转换：

- 英文：NVIDIA 的 [Parakeet-TDT-0.6B-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)，
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，int8 量化版。NVIDIA 不为 voxprep 背书。
- 普通话、粤语、日语、韩语：FunAudioLLM / 阿里巴巴的 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)，
  遵循 [FunASR 模型开源协议](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)。
