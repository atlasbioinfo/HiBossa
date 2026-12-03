# HiBossa

**Bossa** is a voice assistant that lives on your own Linux laptop. The whole screen is its face. Say "Hi Bossa" and it wakes up (if the voice is yours), talk to it, and say "Bye Bossa" to send it back to a black, low-power screen. The language model, speech recognition, speech synthesis and voiceprint check all run locally; the only thing that touches the internet is the optional web-search tool.

Bossa 是一个跑在自己笔记本上的语音助理：整块屏幕是它的脸，说 “Hi Bossa” 唤醒（要声纹对得上），直接说话让它查东西、操作电脑，说 “Bye Bossa” 回到黑屏休眠。大模型、语音识别、语音合成、声纹全部在本机运行，只有联网搜索工具会访问外网。

## 它能做什么

- **语音对话**：麦克风一直开着，说完停一下就回答；不是对它说的话会被忽略。
- **随时打断**：Bossa 说话时直接开口就能打断它（靠 PipeWire 的回声消除，它听不到自己）；点一下屏幕或按空格也行。只是噪音的话它会停一下再接着说。
- **改掉听错的字**：点屏幕下方那句“你：……”，把识别错的字改掉，回车后按改好的重新回答；也可以直接打字提问。
- **表情**：十几种表情（开心、好奇、惊讶、抱歉、担心、得意、害羞、专注、犯困……），跟着对话内容和它正在做的事变化。
- **操作电脑**：以普通用户身份执行命令、读写文件、打开应用和网址、设提醒。只读命令直接执行，会改动系统的操作先显示出来，等你说 “Yes”（或按回车）。永远不用 sudo。
- **联网搜索**：`web_search` 查搜索引擎，`fetch_page` 读网页正文。
- **本地知识库**：把 Markdown / 文本笔记放进知识库文件夹，Bossa 用多语言向量检索来回答“我之前那个实验结论是什么”这类问题。
- **常驻模式**：平时黑屏并关掉显示器，显卡上的大模型也不加载；唤醒时才加载（约半分钟，`sleep_model_minutes` 设成 -1 可以一直留着）。退出要输密码。

## 组成

| 文件 | 作用 |
|---|---|
| `assistant.py` | 核心：对话循环、工具、安全规则、命令行入口 |
| `voice.py` | 语音：录音、VAD、识别、合成、过滤误触发 |
| `face.py` | 全屏的脸（pygame）、休眠黑屏、退出密码框 |
| `wake.py` | “Hi Bossa” 声纹唤醒、录入声纹、常驻循环 |
| `knowledge.py` | 联网搜索和本地知识库 |
| `install_models.py` | 下载语音模型 |
| `eval_tools.py` | 工具使用能力的小测验（干跑，不改动电脑） |
| `systemd/` | 两个用户级服务的示例 |
| `docs/` | 开发记录：每一阶段的目的、方法、结果、踩坑和经验 |

用到的模型：Qwen3-4B-AWQ（[vLLM](https://github.com/vllm-project/vllm) 提供 OpenAI 兼容接口）；SenseVoice、MeloTTS、Silero VAD、3D-Speaker CAM++（都通过 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 在 CPU 上跑）；paraphrase-multilingual-mpnet-base-v2（知识库向量，[fastembed](https://github.com/qdrant/fastembed)）。

## 安装

开发环境是 Ubuntu 24.04、GNOME（X11 会话）、PipeWire、一块 6 GB 显存的 RTX 2060。别的环境没有测过。

```bash
git clone git@github.com:atlasbioinfo/HiBossa.git && cd HiBossa

# 1. 助理本身
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python install_models.py            # 语音模型，约 1.6 GB

# 2. 大模型服务（单独一个环境）
uv venv ~/vllm-env --python 3.12
uv pip install --python ~/vllm-env/bin/python vllm==0.10.1.1 transformers==4.56.2

# 3. 启动命令和服务
mkdir -p ~/.local/bin ~/.config/systemd/user
printf '#!/bin/sh\nexec "%s/.venv/bin/python" "%s/assistant.py" "$@"\n' "$PWD" "$PWD" > ~/.local/bin/assistant
chmod +x ~/.local/bin/assistant
cp systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start vllm-assistant   # 第一次会下载模型；不用 enable，Bossa 被叫醒时会自己拉起它
```

vLLM 的版本是按老显卡驱动（535 / CUDA 12）选的；驱动够新的话可以用最新版，显存更大的话可以在 `systemd/vllm-assistant.service` 里换更大的模型。

## 使用

```bash
assistant                # 终端里打字对话
assistant --voice        # 终端里语音对话
assistant --face         # 全屏的脸 + 语音，Esc 退出
assistant --enroll       # 录入声纹：对着电脑说 6 遍 Hi Bossa
systemctl --user enable --now bossa   # 常驻模式：登录后自动启动，黑屏等你叫它
assistant --set-password # 修改常驻模式的退出密码（出厂密码是 bossa）
assistant --kb-index     # 建立 / 更新知识库索引
assistant --kb 问题      # 在终端里试一次知识库检索
assistant --mic-test     # 只测麦克风和识别
```

常驻模式下：说 **Hi Bossa** 唤醒，说 **Bye Bossa**（或“再见”“拜拜”）休眠，按 **Esc** 输入密码后退出。

### 知识库

把 `.md` 或 `.txt` 文件放进 `~/.local/share/assistant/knowledge/`（可以分子文件夹），下一次检索时会自动收录。要收录别的文件夹，在 `~/.local/share/assistant/config.json` 里加：

```json
{ "knowledge_dirs": ["~/.local/share/assistant/knowledge", "~/notes"] }
```

文件开头如果有 `description:` 这样的 frontmatter，会被当成标题参与检索。第一次建索引要算全部向量，几百篇笔记在 CPU 上大约十分钟，之后只算改动过的文件。

### 配置和数据

都在 `~/.local/share/assistant/`，不在仓库里：`config.json`（设置）、`memory.md`（长期记忆）、`audit.log`（执行过的操作、搜索过的词）、`voiceprint/`（声纹）、`wake.log`（每次唤醒判断）、`debug/`（最近的语音片段，排查误触发用）、`knowledge/`、`models/`。

## 安全方面要知道的事

这是个人项目，下面这些都只是“挡住路人”的程度：

- **声纹很弱。** “Hi Bossa” 不到一秒，放一段主人的录音就能通过。
- **退出密码不是锁屏。** 休眠时程序独占键盘鼠标，醒着时不独占；它还会阻止系统自动锁屏和睡眠（否则听不到唤醒词）。电脑上有要紧的东西就不要把它当锁用。
- **命令执行有规则但不是沙箱。** 提权、删家目录、磁盘工具、关机之类直接拒绝；只读命令白名单自动执行；其余要口头确认。大模型只有 4B，会犯错。
- **联网和私人内容之间有一道闸。** 同一次提问里，读过网页之后再动本机、或者读过本机内容之后再联网，都要你确认，防止网页里藏的指令把文件内容带出去。跨多次提问就没有这道闸了。
- **常驻监听会在本机留录音。** 最近的语音片段保存在数据目录里，循环覆盖。

## License

MIT © 2026 Haopeng Yu
