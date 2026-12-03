"""语音模式：一直听麦克风，说完一句就交给助理，回答按句朗读。全部在本机 CPU 上运行。

链路：arecord → Silero VAD（断句）→ SenseVoice（识别）→ assistant.answer → MeloTTS（合成）→ aplay
助理说话时暂停收音，避免它听到自己的声音。
"""
import collections
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import json

import numpy as np
import sherpa_onnx
from pypinyin import lazy_pinyin

import assistant as core

MODELS = core.DATA / "models"
ASR_DIR = MODELS / "asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
TTS_DIR = MODELS / "tts/vits-melo-tts-zh_en"
VAD_MODEL = MODELS / "vad/silero_vad.onnx"
RATE = 16000
console = core.console


# ---------------------------------------------------------------- 模型
def load_vad():
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.7   # 停顿这么久算一句话说完
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 25
    cfg.sample_rate = RATE
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60), cfg.silero_vad.window_size


def load_asr(language="auto"):
    """language="zh"：强制按中文识别。很短的话（一句“可以”）让模型自己猜语种时常被猜成日语，变成“はい”。"""
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(ASR_DIR / "model.int8.onnx"), tokens=str(ASR_DIR / "tokens.txt"),
        num_threads=4, use_itn=True, language=language)


def load_tts():
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(TTS_DIR / "model.onnx"), lexicon=str(TTS_DIR / "lexicon.txt"),
        tokens=str(TTS_DIR / "tokens.txt"), dict_dir=str(TTS_DIR / "dict"))
    fsts = ",".join(str(TTS_DIR / f) for f in ("date.fst", "number.fst", "phone.fst", "new_heteronym.fst"))
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=4, provider="cpu"),
        rule_fsts=fsts, max_num_sentences=1)
    return sherpa_onnx.OfflineTts(cfg)


SPK_MODEL = MODELS / "spk/campplus_zh_en.onnx"


def load_spk():
    return sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(SPK_MODEL), num_threads=2))


def voiceprint(spk, samples):
    """一段声音的声纹向量（已归一化，两个向量点乘就是相似度）。"""
    st = spk.create_stream()
    st.accept_waveform(RATE, samples)
    st.input_finished()
    e = np.array(spk.compute(st), dtype=np.float32)
    return e / (np.linalg.norm(e) + 1e-9)


def recognize(asr, samples):
    """返回 (文本, 语言)。语言是模型自己判断的 zh/en/yue/ja/ko；杂音常被判成 ja 或 ko。"""
    peak = float(np.abs(samples).max()) if len(samples) else 0.0
    if peak > 0.01:
        samples = samples * (0.9 / peak)
    st = asr.create_stream()
    st.accept_waveform(RATE, samples)
    asr.decode_stream(st)
    return st.result.text.strip(), st.result.lang.strip("<|>")


def transcribe(asr, samples):
    return recognize(asr, samples)[0]


def loudness(samples):
    """这句话里较响的一半（25ms 一帧）的平均音量。对着电脑说话约 0.06 以上，远处的人声和回声明显更小。"""
    frames = samples[:len(samples) // 400 * 400].reshape(-1, 400)
    if not len(frames):
        return 0.0
    rms = np.sqrt((frames ** 2).mean(axis=1))
    return float(np.sort(rms)[len(rms) // 2:].mean())


# ---------------------------------------------------------------- 朗读
SENT_END = re.compile(r"[。！？!?；;\n]")


EMOTION_TAG = re.compile(r"\s*〔([^〕]{1,6})〕\s*")


def guess_emotion(text):
    """模型没写表情标记时，从措辞里猜一个。"""
    for name, words in (("sorry", "抱歉|对不起|不好意思|很遗憾|sorry"), ("happy", "哈哈|太好了|恭喜|真棒|好消息|不客气|great|congrat"),
                        ("worried", "小心|注意安全|危险|警告|恐怕|糟糕"), ("surprised", "居然|竟然|没想到|哇|wow"),
                        ("curious", "你是说|能再说|是指|哪一个|什么意思")):
        if re.search(words, text, re.I):
            return name
    return ""


def speakable(text):
    """去掉不适合朗读的东西（代码块、markdown 符号、网址、表情）。"""
    text = re.sub(r"```.*?(```|$)", "", text, flags=re.S)
    text = re.sub(r"https?://\S+", "链接", text)
    text = re.sub(r"[*#`_>|~\[\]{}<>\\]", "", text)
    text = re.sub(r"[\U0001F000-\U0001FFFF☀-➿️]", "", text)
    return text.strip()


class Speaker:
    """按句合成并播放。合成和播放各一个线程，播上一句时已在合成下一句。
    stop() 随时打断：正在播的那句立刻掐掉，排队的、正在合成的都作废（靠 gen 这个代数来认）。"""

    def __init__(self, tts, speed=1.0):
        self.tts = tts
        self.speed = speed
        self.buf = ""
        self.fresh = True    # 这次回答还没开口：第一段切短一点，尽快出声
        self.gen = 0
        self.text_q = queue.Queue()
        self.audio_q = queue.Queue()
        self.player = None
        self.paused = False   # 暂停：疑似有人插话，先闭嘴等判断；不是的话从被掐断的那一句重新说起
        self.now = None   # 正在播放的 (int16 样本, 采样率, 开始时间)，给界面做口型用
        threading.Thread(target=self._synth, daemon=True).start()
        threading.Thread(target=self._play, daemon=True).start()

    def feed(self, piece):
        self.buf += piece
        while True:
            m = SENT_END.search(self.buf)
            cut = m.end() if m else None
            if self.fresh:   # 第一段：遇到第一个逗号就先说，不等整句（长句整句合成要好几秒）
                c = re.search(r"[，,、：:]", self.buf[6:])
                if c and (cut is None or 6 + c.end() < cut):
                    cut = 6 + c.end()
            width = sum(2 if ord(ch) > 0x2e80 else 1 for ch in self.buf)   # 汉字算两格
            if (cut is None or cut > 60) and width > 56:   # 句子太长：在逗号处先切一段去合成，免得两句之间干等
                c = [k.end() for k in re.finditer(r"[，,；;：:]\s?", self.buf) if k.end() > 8]
                if c:
                    cut = c[-1] if cut is None else min(cut, c[-1])
            if cut is None:
                return
            self._say(self.buf[:cut])
            self.buf = self.buf[cut:]

    def flush(self):
        self._say(self.buf)
        self.buf = ""
        self.fresh = True

    def say(self, text):
        self._say(text)

    def _say(self, text):
        text = speakable(text)
        if re.search(r"[\w一-鿿]", text):
            self.fresh = False
            self.text_q.put((self.gen, text))

    def _synth(self):
        while True:
            gen, text = self.text_q.get()
            try:
                if gen == self.gen:
                    audio = self.tts.generate(text, sid=0, speed=self.speed)
                    pcm = (np.clip(np.asarray(audio.samples, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
                    if gen == self.gen:
                        self.audio_q.put((gen, audio.sample_rate, pcm))
            except Exception as e:
                console.print(f"[red]语音合成出错：{e}[/red]")
            finally:
                self.text_q.task_done()

    def _play(self):
        while True:
            gen, rate, pcm = self.audio_q.get()
            try:
                while gen == self.gen:
                    if self.paused:
                        time.sleep(0.03)
                        continue
                    self.player = subprocess.Popen(["aplay", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"],
                                                   stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    self.now = (np.frombuffer(pcm, dtype="<i2"), rate, time.time())
                    self.player.communicate(pcm)
                    self.player = self.now = None
                    if not self.paused:   # 正常播完；如果是被暂停掐断的，回到循环开头等着，继续后把这一句重说一遍
                        break
            except Exception as e:
                console.print(f"[red]播放出错：{e}[/red]")
            finally:
                self.player = None
                self.now = None
                self.audio_q.task_done()

    def mouth(self):
        """当前这一刻的音量（0~1），没在说话时为 None。"""
        now = self.now
        if not now:
            return None
        samples, rate, t0 = now
        i = int((time.time() - t0 - 0.12) * rate)   # 0.12s：声卡缓冲带来的播放延迟
        chunk = samples[max(0, i):max(0, i) + rate // 25]
        if not len(chunk):
            return 0.0
        return min(1.0, float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) / 6000)

    def busy(self):
        return self.text_q.unfinished_tasks > 0 or self.audio_q.unfinished_tasks > 0

    def wait(self, cancelled=None):
        """等所有排队的话说完。cancelled() 变真就立刻停嘴，返回 False。"""
        while self.busy():
            if cancelled and cancelled():
                self.stop()
                return False
            time.sleep(0.03)
        return True

    def pause(self):
        self.paused = True
        player = self.player
        if player:
            try:
                player.kill()
            except OSError:
                pass

    def resume(self):
        self.paused = False

    def stop(self):
        self.gen += 1
        self.paused = False
        self.buf = ""
        self.fresh = True
        player = self.player
        if player:
            try:
                player.kill()
            except OSError:
                pass


class HighPass:
    """减去滑动平均的高通滤波（约 100Hz 以下衰减）。

    这台机器的内置麦克风有很强的次声漂移（能量集中在 8Hz 左右，比语音大得多），
    不滤掉的话 VAD 和音量归一化都会被它带偏。
    """
    N = 128   # 8ms 窗：8Hz 处衰减约 43dB，300Hz 以上基本不受影响

    def __init__(self):
        self.tail = np.zeros(self.N, dtype=np.float32)

    def __call__(self, x):
        z = np.concatenate([self.tail, x])
        c = np.cumsum(z, dtype=np.float64)
        avg = (c[self.N:] - c[:-self.N]) / self.N
        self.tail = z[-self.N:]
        return (x - avg).astype(np.float32)


def _die_with_parent():
    """让 arecord 在助理进程被杀时一起退出，不留下占着麦克风的孤儿进程。"""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG


EC_SOURCE = "bossa_ec_source"
_ec_proc = None


def start_echo_cancel():
    """让 PipeWire 造一个“消掉了扬声器回声”的虚拟麦克风（WebRTC 回声消除，参考信号取默认输出的监听口）。
    有了它，Bossa 说话时麦克风可以一直开着，用户一开口就能打断。成功返回 True。模块随本进程退出而卸载。"""
    global _ec_proc

    def present():
        r = subprocess.run(["pw-cli", "ls", "Node"], capture_output=True, text=True)
        return EC_SOURCE in r.stdout

    try:
        if present():
            return True
        args = ('{ library.name=aec/libspa-aec-webrtc monitor.mode=true capture.props={ node.name=bossa_ec_capture } '
                'source.props={ node.name=%s node.description="Bossa mic (echo cancelled)" } '
                'aec.args={ webrtc.gain_control=false webrtc.noise_suppression=true webrtc.extended_filter=true } }' % EC_SOURCE)
        _ec_proc = subprocess.Popen(["pw-cli", "-m", "load-module", "libpipewire-module-echo-cancel", args], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=_die_with_parent)
        for _ in range(30):
            time.sleep(0.1)
            if present():
                return True
    except OSError:
        pass
    return False


class Mic:
    """后台线程持续读麦克风并做 VAD，把说完的每一句（float32 数组）放进 self.segments。"""

    window_guess = 512

    def __init__(self, source=None):
        self.source = source   # PipeWire 节点名；None = 系统默认麦克风
        self.speech_run = 0.0  # VAD 已经连续判定“有人在说话”多少秒、其间最大的音量
        self.speech_peak = 0.0
        self.recent = collections.deque(maxlen=12)    # 最近 12 帧（约 0.4 秒）每帧的音量：用来发现用户插话
        self.floor = 0.002                            # 安静时（含 Bossa 自己说话被消掉后的残余）的音量水平
        self.ring = collections.deque(maxlen=int(1.0 * RATE / self.window_guess))   # 最近 1 秒的声音，插话时回放给 VAD
        self._rewind = False
        self.vad, self.window = load_vad()
        self.segments = queue.Queue()
        self.muted = True
        self._reset = False
        self.level = 0.0
        self.hearing = False   # VAD 认为此刻有人在说话
        self.noise = 0.0       # 没人说话时的环境底噪（慢慢跟踪）
        self.hp = HighPass()
        self.proc = subprocess.Popen(["arecord", "-q", "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=_die_with_parent,
                                     env=dict(os.environ, PIPEWIRE_NODE=source) if source else None)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        nbytes = self.window * 2
        self.proc.stdout.read(int(RATE * 1.5) * 2)   # 声卡刚唤醒时有一秒左右的满幅爆音，丢掉
        while True:
            data = self.proc.stdout.read(nbytes)
            if len(data) < nbytes:
                self.segments.put(None)   # 录音进程退出
                return
            x = self.hp(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)
            self.level = 0.9 * self.level + 0.1 * float(np.sqrt(np.mean(x * x)))
            if self._reset:
                self.vad.reset()
                self._reset = False
            if self.muted:
                self.hearing = False
                self.speech_run = self.speech_peak = 0.0
                self.recent.clear()
                continue
            rms = float(np.sqrt(np.mean(x * x)))
            self.recent.append(rms)
            if rms < 0.01:
                self.floor = 0.98 * self.floor + 0.02 * rms
            if self._rewind:   # 刚发现插话：VAD 可能没赶上这句话的开头，把最近一秒重新喂给它
                self._rewind = False
                self.vad.reset()
                while not self.vad.empty():
                    self.vad.pop()
                for old in list(self.ring):
                    self.vad.accept_waveform(old)
            self.ring.append(x)
            self.vad.accept_waveform(x)
            self.hearing = self.vad.is_speech_detected()
            if self.hearing:
                self.speech_run += len(x) / RATE
                self.speech_peak = max(self.speech_peak, rms)
            else:
                self.speech_run = self.speech_peak = 0.0
                self.noise = rms if self.noise == 0 else 0.99 * self.noise + 0.01 * rms
            while not self.vad.empty():
                self.segments.put(np.array(self.vad.front.samples, dtype=np.float32))
                self.vad.pop()

    def loud_frames(self, floor_times=5.0):
        """最近约 0.4 秒里，有几帧明显比安静时响。"""
        gate = max(BARGE_LOUD, floor_times * self.floor)
        return sum(r > gate for r in list(self.recent))

    def rewind(self):
        self._rewind = True

    def mute(self):
        self.muted = True

    def unmute(self):
        """丢掉静音期间的残留，重新开始听。"""
        self._reset = True
        while not self.segments.empty():
            self.segments.get_nowait()
        self.muted = False

    def close(self):
        self.proc.kill()


# ---------------------------------------------------------------- 主循环
MIN_SECONDS = 0.5    # 短于这个的声音不算一句话
MIN_LOUD = 0.03      # 音量门槛：低于它当作不是对着电脑说的；底噪高（风扇转起来）时略抬高，但不超过 MAX_GATE
MAX_GATE = 0.045     # 门槛上限。实测对着电脑正常说话是 0.047~0.14，门槛再高就会把真话挡掉
SPEECH_LANGS = {"zh", "en", "yue"}
SLEEP = "【休眠】"    # 大模型判断“用户在道别”时输出它
IGNORE = "【忽略】"   # 大模型判断“这句不是对我说的”时输出它，见 assistant.VOICE_RULES
# 插话检测：Bossa 说话时听的是消掉回声的那路麦克风，它自己的声音只剩很小的残余。
# 最近 12 帧（0.4 秒）里有 BARGE_FRAMES 帧的音量超过 BARGE_LOUD（且明显高于残余水平），就算用户开口了。
# 不用 VAD 来判断：回声消除在两边同时说话时会把人声压得断断续续，VAD 经常认不出来。
PROBE_SECONDS = 1.3     # 疑似插话后最多停下来听这么久；没听出人声就接着说
PROBE_SPEECH = 0.55     # 这期间连续这么久被判定为人声，就算真的插话
STOP_WORDS = re.compile(r"停|等一下|等等|别说|不用说|够了|好了|闭嘴|安静|\bstop\b|\bwait\b|ストップ", re.I)
BARGE_FRAMES = 6
BARGE_LOUD = 0.012
KEEP_DEBUG = 200     # 保留最近多少段录音供排查

# 确认用的词。提示语让用户说 Yes / No，中文的“可以 / 不要”照样算数。
# 没有“嗯”：识别器会把各种很短的声音（包括一声 No）都听成“嗯”，拿它当同意太危险。
YES = re.compile(r"\byes\b|\byeah\b|\byep\b|\bok(ay)?\b|\bsure\b|イエス|いえす|はい|可以|好|行|是的|对|确认|执行|同意|允许|没问题", re.I)
NO = re.compile(r"\bno\b|\bnope\b|\bnot\b|ノー|不|别|取消|算了|停|否", re.I)
BYE = {"退出", "再见", "拜拜", "退出语音", "结束对话", "关闭助理"}
NEW = {"清空对话", "新对话", "重新开始"}


CONFIG = core.DATA / "config.json"
DEFAULT_CONFIG = {
    "exit_password_sha256": "d9618d7a54484a367e528623ab98a9e3cc7b86c7c3f937ca3bc6f1088d9d9d7a",   # 退出常驻界面的密码（存的是 SHA-256，出厂密码是 bossa）；改密码：assistant --set-password
    "sleep_model_minutes": 0,      # 休眠多少分钟后把显卡上的大模型停掉。0 = 一休眠就停（唤醒时再加载，要等一会儿）；-1 = 一直留在显卡上（唤醒秒回）
    "echo_cancel": True,           # 回声消除：开着才能在 Bossa 说话时用声音打断它
    "tts_speed": 1.1,              # 说话速度
    "guest_mode": False,           # 访客模式总开关。关着时（默认）界面一启动就是完整功能，下面三项不起作用
    "wake_words": ["芝麻开门"],     # 说出其中任何一个：解锁全部功能（操作电脑、记忆）
    "lock_words": ["锁定助理"],     # 说出其中任何一个：立刻回到访客模式
    "unlock_minutes": 5,           # 解锁后这么久没有对话就自动回到访客模式
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg.update(json.loads(CONFIG.read_text()))
    except FileNotFoundError:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError) as e:
        console.print(f"[yellow]配置文件 {CONFIG} 读不了（{e}），先用默认设置。[/yellow]")
    return cfg


def syllables(text):
    """转成不带声调的拼音，并把常被识别混淆的音归并（zh/z、ch/c、sh/s、n/l、前后鼻音）。"""
    out = []
    for syl in lazy_pinyin(bare(text)):
        syl = re.sub(r"^([zcs])h", r"\1", syl.lower())
        syl = re.sub(r"^n", "l", syl)
        out.append(re.sub(r"ng$", "n", syl))
    return out


def rhyme(syl):
    return re.sub(r"^[^aeiouv]+", "", syl)


def find_phrase(text, phrases):
    """在一句话里按读音找口令。四个字以上的口令允许错一个音，但要和原音押韵（识别短语时常把一个字认成近音字）。
    找到返回口令后面剩下的音节数对应的文字位置（用于取出口令后面的指令），找不到返回 None。"""
    chars = bare(text)
    heard = syllables(text)
    if len(heard) != len(chars):   # 夹了英文等情况，拼音和字对不上：只做整句匹配，不取余下部分
        chars = None
    for phrase in phrases:
        want = syllables(phrase)
        slack = 1 if len(want) >= 4 else 0
        for i in range(len(heard) - len(want) + 1):
            wrong = [(a, b) for a, b in zip(heard[i:i + len(want)], want) if a != b]
            # 错的那个音必须和原音押韵（“是/芝”“太/开”），否则“知道开门”这种普通话也会被当成口令
            if len(wrong) <= slack and all(rhyme(a) == rhyme(b) for a, b in wrong):
                return chars[i + len(want):] if chars is not None else ""
    return None


class EditRequest(Exception):
    """用户在界面上点开了修改框。"""


def is_real_speech(text):
    """过滤噪声被误识别出的东西：单个语气词，或纯日文假名/韩文（杂音常被认成这些）。"""
    core_text = bare(text)
    if len(core_text) < 2:
        return False
    return bool(re.search(r"[\u4e00-\u9fff]|[a-z]{2}", core_text))


def bare(text):
    return re.sub(r"[^\w一-鿿]", "", text).lower()


def mic_test():
    """只测收音和识别：不调用大模型、不出声。每句话存成 wav 方便排查。"""
    import wave
    out = core.DATA / "debug"
    out.mkdir(parents=True, exist_ok=True)
    with console.status("正在加载识别模型…"):
        asr, mic = load_asr(), Mic()
    time.sleep(2.5)
    console.print(f"麦克风测试：请随便说几句话，每句停顿一下。Ctrl-C 结束。（底噪 {mic.level:.4f}）")
    mic.unmute()
    n = 0
    try:
        while True:
            try:
                seg = mic.segments.get(timeout=1)
            except queue.Empty:
                print(f"\r  电平 {mic.level:.4f} {'#' * min(40, int(mic.level * 400)):<40}", end="", flush=True)
                continue
            if seg is None:
                sys.exit("\n录音进程退出了，请检查麦克风（arecord -l）。")
            n += 1
            t = time.time()
            text = transcribe(asr, seg)
            with wave.open(str(out / f"seg{n:02d}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
                w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
            print(f"\r第 {n} 句  {len(seg) / RATE:.1f} 秒  峰值 {np.abs(seg).max():.2f}  识别 {time.time() - t:.2f}s → {text or '（空）'}" + " " * 20)
    except KeyboardInterrupt:
        print(f"\n录音片段保存在 {out}")
    finally:
        mic.close()


def run(ui=None, res=None):
    """语音对话主循环。ui 是可选的共享字典，图形界面（face.py）靠它知道当前状态：
    mode（loading/listening/thinking）、user、reply、tool、confirm、mic、spk；界面把 quit 设为 True 来结束。"""
    ui = ui if ui is not None else {}
    ui.update(mode="loading", user="", reply="", tool="", confirm=None)
    import wake   # 这里才导入：wake 也要用本模块
    cfg = load_config()
    if res:   # 常驻模式（wake.bossa）：模型、麦克风、扬声器由外面建好并反复使用，说再见后回到休眠而不是退出
        asr, mic, spk = res["asr"], res.get("talk_mic") or res["mic"], res["spk"]
    else:
        asr, tts = load_asr(), load_tts()
        mic = Mic(EC_SOURCE if cfg["echo_cancel"] and start_echo_cancel() else None)
        spk = Speaker(tts, cfg["tts_speed"])
        time.sleep(2.5)
    ui.update(mic=mic, spk=spk)
    asr_zh = (res or {}).get("asr_zh") or load_asr("zh")   # 只用来听“可以 / 不要”
    barge_ok = mic.source == EC_SOURCE   # 没有回声消除就不能边说边听（会听到自己），只能点屏幕 / 按空格打断
    if mic.level > 0.15:
        console.print("[yellow]⚠ 麦克风信号很强（可能在削波），识别会变差。"
                      "可调低输入音量：wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.3[/yellow]")

    def listen(timeout=None, short_ok=False, keep=False):
        """听一句话并返回识别文本；超时返回 None。short_ok：在等“可以/不要”这种很短的回答，放宽过滤。
        keep：用户是插话打断的，他那句话已经录了一半，接着听，不要清空。"""
        if not keep:
            mic.unmute()
        ui["mode"] = "listening"
        deadline = time.time() + timeout if timeout else None
        try:
            while True:
                try:
                    seg = mic.segments.get(timeout=0.2)
                except queue.Empty:
                    if ui.get("quit"):
                        raise KeyboardInterrupt
                    if ui.get("editing") and not short_ok:
                        raise EditRequest
                    if short_ok and "confirm_answer" in ui:   # 在屏幕上按了回车 / Esc
                        return "可以" if ui.pop("confirm_answer") else "不要"
                    if deadline and time.time() > deadline and not mic.vad.is_speech_detected():
                        return None
                    continue
                if seg is None:
                    ui["error"] = "录音进程退出了，请检查麦克风"
                    sys.exit("录音进程退出了，请检查麦克风（arecord -l）。")
                text, why = judge(seg, short_ok)
                if not why:
                    return text
                console.print(f"[dim]  （没理会：{why}{'：' + text if text else ''}）[/dim]")
        finally:
            mic.mute()
            ui["mode"] = "thinking"

    def judge(seg, short_ok=False):
        """判断一段声音是不是该理会的话。返回 (文本, 不理会的原因)；原因为空表示接受。每段都记进 debug 目录。"""
        seconds, loud = len(seg) / RATE, loudness(seg)
        gate = MIN_LOUD if short_ok else min(MAX_GATE, max(MIN_LOUD, 1.8 * mic.noise))
        text, lang, why = "", "", ""
        if seconds < (0.2 if short_ok else MIN_SECONDS):
            why = "太短"
        elif loud < gate:
            why = "声音太小"
        else:
            text, lang = recognize(asr, seg)
            if short_ok:   # 等确认时，一个“好”“行”也算数；自动语种没听出来就按中文再认一遍
                if not (YES.search(text) or NO.search(text)):
                    text, lang = recognize(asr_zh, seg)
                why = "" if (YES.search(text) or NO.search(text)) else "不是 Yes 或 No"
            elif wake.is_bye(text):   # “Bye Bossa” 常被识别成日文假名，别让下面的语种过滤挡掉
                why = ""
            elif lang not in SPEECH_LANGS:
                why = "不像中文或英文"
            elif not is_real_speech(text):
                why = "没有实际内容"
        record(seg, f"{seconds:.2f}\t{loud:.4f}\t{gate:.4f}\t{lang}\t{why or '接受'}\t{text}")
        return text, why

    def record(seg, line):
        try:
            import wave
            out = core.DATA / "debug"
            out.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            with wave.open(str(out / f"{name}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
                w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
            with (out / "segments.tsv").open("a") as f:
                f.write(f"{name}\t{line}\n")
            for old in sorted(out.glob("*.wav"))[:-KEEP_DEBUG]:
                old.unlink()
        except OSError:
            pass

    def speak_and_wait(text=None):
        if text:
            spk.say(text)
        spk.flush()
        done = spk.wait(lambda: core.state["cancel"])
        if done:
            time.sleep(0.15 if barge_ok else 0.5)   # 等扬声器余音散掉再开麦（有回声消除时几乎不用等）
        return done

    # ---- 打断：回答（生成 + 朗读）期间有个小线程盯着三件事——用户开口、点屏幕 / 按空格、点开修改框
    turn = {"on": False, "why": "", "alive": True, "probing": False, "heard": None}
    stat = {"frames": 0, "peak": 0.0}   # 这一轮里麦克风最响的情况，记进日志，调门槛用

    def arm():
        said.update(raw="", started=False)
        ui["emotion"] = ("", 0)
        ui.pop("stop", None)
        stat.update(frames=0, peak=0.0)
        turn.update(on=True, why="", heard=None)
        if barge_ok:
            mic.unmute()

    def probe():
        """麦克风突然响了：先闭嘴（只是暂停，回答还在后台继续生成），花一两秒听听是不是真有人在说话。
        是 → 返回打断的原因；只是关门、咳嗽、敲键盘这类噪音 → 返回空，外面会从断掉的那句接着说。"""
        spk.pause()
        mic.rewind()
        t0, speech_since = time.time(), None
        while time.time() - t0 < PROBE_SECONDS or (speech_since and time.time() - t0 < PROBE_SECONDS + 1):
            time.sleep(0.04)
            if ui.pop("stop", None):
                return "点击"
            if ui.get("editing"):
                return "修改"
            if ui.get("quit") or not turn["alive"]:
                return "退出"
            try:
                seg = mic.segments.get_nowait()
            except queue.Empty:
                seg = None
            if seg is not None:
                text, why = judge(seg)
                if not why:
                    turn["heard"] = text       # 一整句已经说完了：直接当作下一句
                    return "插话"
                if len(seg) / RATE >= 0.25 and loudness(seg) >= MIN_LOUD and STOP_WORDS.search(text or recognize(asr, seg)[0]):
                    turn["heard"] = ""         # “停”“等一下”：太短成不了一句话，但意思很清楚
                    return "插话"
                console.print(f"[dim]  （麦克风响了一下，不是说话：{why}{'：' + text if text else ''}）[/dim]")
                speech_since = None
                continue
            if mic.vad.is_speech_detected():
                speech_since = speech_since or time.time()
                if time.time() - speech_since > PROBE_SPEECH:
                    return "插话"              # 持续在说：是真的插话，让他说完
            else:
                speech_since = None
        return ""

    def watcher():
        while turn["alive"] and not ui.get("quit"):
            time.sleep(0.04)
            if not turn["on"]:
                continue
            why = ""
            if ui.pop("stop", None):
                why = "点击"
            elif ui.get("editing"):
                why = "修改"
            elif barge_ok and not mic.muted:
                n = mic.loud_frames()
                stat["frames"] = max(stat["frames"], n)
                stat["peak"] = max(stat["peak"], max(mic.recent, default=0))
                if n >= BARGE_FRAMES:
                    turn.update(on=False, probing=True)
                    try:
                        why = probe()
                    finally:
                        turn["probing"] = False
                    if not why:            # 只是噪音：接着说
                        spk.resume()
                        turn["on"] = True
                        continue
            if why:
                turn.update(on=False, why=why)
                core.state["cancel"] = True
                spk.stop()
                if why != "修改":
                    ui["event"] = ("surprised", time.time())   # 被打断：愣一下

    threading.Thread(target=watcher, daemon=True).start()

    def voice_confirm(title, detail):
        console.print(f"\n[yellow]⚠ {title}[/yellow]\n  [bold]{detail}[/bold]", markup=True)
        ui["confirm"] = f"{title}{detail}"
        turn["on"] = False   # 确认的问答期间不算打断
        mic.mute()
        try:
            return ask_confirm()
        finally:
            ui["confirm"] = None
            if not core.state["cancel"]:
                arm()

    def ask_confirm():
        spk.flush()
        ui.pop("confirm_answer", None)
        for prompt in ("我要执行一个会改动电脑的操作，内容在屏幕上。同意请说 Yes，不同意请说 No。", "没听清。请说 Yes，或者 No。"):
            speak_and_wait(prompt)
            reply = listen(timeout=15, short_ok=True)
            console.print(f"  [dim]🎤 {reply or '（没有听到回答）'}[/dim]")
            if reply and NO.search(reply):
                return False
            if reply and YES.search(reply):
                return True
        speak_and_wait("没有得到确认，我先不执行。")
        return False

    said = {"raw": "", "started": False}   # 这次回答：开头可能有个表情标记〔开心〕，摘下来给脸用，不念也不显示

    def on_text(piece):
        if not said["started"]:
            said["raw"] += piece
            raw = said["raw"].lstrip()
            if raw.startswith("〔") and "〕" not in raw and len(raw) < 10:
                return   # 标记还没写完
            m = EMOTION_TAG.match(raw)
            if m:
                import face
                ui["emotion"] = (face.EMOTION_TAGS.get(m.group(1), "calm"), time.time() + 3600)
                piece = raw[m.end():]
            else:
                piece = raw
            said["started"] = True
        ui["reply"] += piece
        if ui.get("emotion", ("",))[0] in ("", "calm") and len(ui["reply"]) < 80:
            guess = guess_emotion(ui["reply"])
            if guess:
                ui["emotion"] = (guess, time.time() + 3600)
        if not ui["reply"].lstrip().startswith(("【", "忽")):   # 可能是【忽略】：先别念出来
            spk.feed(piece)

    def on_tool(name, shown):
        ui["tool"] = f"{name}  {shown}"[:120]

    def wait_edit():
        """修改框开着：停下来等用户改完。返回 {"text": 改好的话或空, "replace": 是不是在改上一句}。"""
        mic.mute()
        ui["mode"] = "listening"
        while "edit_result" not in ui:
            if ui.get("quit"):
                raise KeyboardInterrupt
            time.sleep(0.05)
        ui["editing"] = False
        return ui.pop("edit_result")

    core.state.update(voice=True, think=False, cancel=False, on_text=on_text, on_tool=on_tool, confirm_fn=voice_confirm)
    console.print("[bold green]语音助理已就绪[/bold green]：直接说话，说完停一下我就回答。"
                  "说“再见”或按 Ctrl-C 退出。", markup=True)
    ui["emotion"] = ("happy", time.time())
    speak_and_wait("我在，请说。")
    history = []
    last = {"mark": 0, "text": ""}   # 上一句话从对话记录的哪里开始：改写时从这里截掉重来
    guest_mode = bool(cfg.get("guest_mode"))   # 访客模式目前停用：只在主人在场时用，由“Hi Bossa”+声纹启动（见 wake.py）
    core.state["guest"] = guest_mode
    ui["guest_mode"] = guest_mode
    ui["unlocked_until"] = 0.0

    def set_locked(locked):
        """在访客模式和解锁状态之间切换。切换时清空对话，免得访客接着问出主人刚才查到的东西。"""
        if core.state["guest"] != locked:
            history.clear()
        core.state["guest"] = locked
        ui["unlocked_until"] = 0.0 if locked else time.time() + cfg["unlock_minutes"] * 60

    keep = False      # 上一轮是被插话打断的：那句话已经在录了
    pending = None    # 用户在修改框里打好的一句话
    pending_voice = None   # 插话时已经听完的一句话
    try:
        while True:
            typed = False
            if ui.get("editing"):
                r = wait_edit()
                keep = False
                if not r["text"].strip():
                    continue
                if r["replace"]:
                    del history[last["mark"]:]   # 丢掉听错的那一句和它的回答，按改好的重来
                pending = r["text"].strip()
            if pending is not None:
                text, pending, typed = pending, None, True
            elif pending_voice:
                text, pending_voice = pending_voice, None
            else:
                console.print("[dim]🎤 正在听…[/dim]")
                try:
                    text = listen(keep=keep)
                except EditRequest:
                    continue
                finally:
                    keep = False
            if guest_mode and not core.state["guest"] and time.time() > ui["unlocked_until"]:
                set_locked(True)   # 解锁超时
            ui.update(user=text, reply="", tool="", mode="thinking")
            console.print(f"[bold]你>[/bold] {text}", markup=True)
            if not guest_mode:
                pass
            elif find_phrase(text, cfg["lock_words"]) is not None:
                set_locked(True)
                ui["user"] = ""
                speak_and_wait("已锁定，回到访客模式。")
                continue
            rest = find_phrase(text, cfg["wake_words"]) if guest_mode else None
            if rest is not None:
                set_locked(False)
                ui["user"] = rest   # 不把口令显示在屏幕上
                console.print("[green]  （口令正确，已解锁）[/green]")
                if len(rest) < 2:
                    speak_and_wait("已解锁，请吩咐。")
                    continue
                text = rest   # 口令后面直接跟了指令：接着执行
            elif guest_mode and not core.state["guest"]:
                ui["unlocked_until"] = time.time() + cfg["unlock_minutes"] * 60   # 主人还在用，顺延
            if bare(text) in BYE or (not typed and wake.is_bye(text)):
                ui["user"] = "Bye Bossa"
                speak_and_wait("再见。")
                break
            if bare(text) in NEW:
                history.clear()
                speak_and_wait("好的，我们重新开始。")
                continue
            console.print("[bold magenta]助理>[/bold magenta] ", end="", markup=True)
            mark = len(history)
            last.update(mark=mark, text=text)
            core.state["cancel"] = False
            arm()
            try:
                core.answer(history, text)
                if not core.state["cancel"]:
                    if IGNORE in ui["reply"] or "忽略" in ui["reply"][:6]:   # 模型认为这句不是对它说的：不出声，也不记入对话
                        turn["on"] = False
                        mic.mute()
                        del history[mark:]
                        spk.buf = ""
                        ui.update(user="", reply="")
                        last.update(mark=len(history), text="")
                        console.print("[dim]  （没理会：模型判断不是对它说的）[/dim]")
                        continue
                    if SLEEP in ui["reply"] or "休眠" in ui["reply"][:6]:   # 模型听出用户要走了
                        turn["on"] = False
                        mic.mute()
                        spk.buf = ""
                        ui["reply"] = ""
                        speak_and_wait("再见。")
                        break
            except core.APIError as e:   # 包括连不上，以及电脑睡眠唤醒后推理引擎崩掉
                turn["on"] = False
                mic.mute()
                console.print(f"[red]模型服务出错（{type(e).__name__}），正在恢复…[/red]")
                spk.stop()
                core.state["cancel"] = False
                ui.update(mode="loading", reply="")
                speak_and_wait("我的大脑断线了，稍等一分钟，我重新启动一下。")
                core.ensure_server()
                history.clear()
                speak_and_wait("好了，请再说一遍。")
                continue
            speak_and_wait()
            while turn["probing"]:          # 正在判断是不是插话：等结果；如果只是噪音，回来把剩下的说完
                time.sleep(0.03)
                if not turn["probing"]:
                    speak_and_wait()
            if ui.get("emotion", ("",))[0]:
                ui["emotion"] = (ui["emotion"][0], time.time())   # 说完后表情再留两三秒
            turn["on"] = False
            why = turn["why"]
            core.state["cancel"] = False
            if why:
                console.print(f"\n[dim]  （被打断：{why}）[/dim]")
            if barge_ok:
                console.print(f"[dim]  （这一轮麦克风：最多 {stat['frames']}/12 帧过线，峰值 {stat['peak']:.3f}，残余水平 {mic.floor:.4f}）[/dim]")
            if why == "插话" and turn["heard"]:
                pending_voice = turn["heard"]   # 判断插话时他那句已经说完并识别好了
                mic.mute()
            elif why == "插话":
                keep = True      # 麦克风不关：他正在说的这句就是下一句
            else:
                mic.mute()
    except KeyboardInterrupt:
        console.print("\n已退出语音模式。")
    finally:
        turn.update(on=False, alive=False)
        spk.stop()
        mic.mute()
        core.state.update(cancel=False, on_text=None, on_tool=None, confirm_fn=None)
        if not res:
            mic.close()
            ui["mode"] = "done"
