"""下载语音用的几个模型到 ~/.local/share/assistant/models（约 1.6 GB，全部来自 sherpa-onnx 的 GitHub Releases）。
知识库用的向量模型由 fastembed 在第一次建索引时自动下载；大模型由 vLLM 在第一次启动时从 Hugging Face 下载。"""
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
MODELS = Path.home() / ".local/share/assistant/models"
ITEMS = [   # (子目录, 下载地址, 下载后应该存在的文件或目录)
    ("asr", "asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
    ("tts", "tts-models/vits-melo-tts-zh_en.tar.bz2", "vits-melo-tts-zh_en"),
    ("vad", "asr-models/silero_vad.onnx", "silero_vad.onnx"),
    ("spk", "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", "campplus_zh_en.onnx"),
]

for sub, url, target in ITEMS:
    folder = MODELS / sub
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / target).exists():
        print(f"已有 {sub}/{target}")
        continue
    print(f"下载 {url} …")
    if url.endswith(".tar.bz2"):
        tmp = folder / "download.tar.bz2"
        urllib.request.urlretrieve(BASE + url, tmp)
        with tarfile.open(tmp) as t:
            t.extractall(folder, filter="data")
        tmp.unlink()
    else:
        urllib.request.urlretrieve(BASE + url, folder / target)
print("完成。")
