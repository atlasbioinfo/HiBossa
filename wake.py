"""“Hi Bossa” + 声纹，以及常驻模式。

  assistant --bossa    常驻（bossa.service）：平时黑屏休眠、屏幕关掉；听到一小段话 → 文字像 Hi Bossa → 声纹像主人 → 醒来对话；
                       说 Bye Bossa 回到休眠。休眠久了把显卡上的大模型也停掉。退出要输密码（界面部分在 face.py）。
  assistant --enroll   重新录入声纹：借全屏的脸显示提示，说几遍 Hi Bossa

唤醒判断全在 CPU 上跑，不需要大模型在线。每个候选片段都记在 wake.log 里（文字、是否像唤醒词、声纹分数、结论），调门槛就看它。

要有数：一句 Hi Bossa 不到一秒，这么短的声纹只能挡住“随便谁喊一声”，挡不住有心人放录音；
退出密码和休眠时的键盘独占也只是挡路人，不是真正的锁屏。
"""
import difflib
import getpass
import hashlib
import json
import urllib.request
import queue
import re
import subprocess
import time
import wave

import numpy as np

import assistant as core
import voice
from voice import RATE

DIR = core.DATA / "voiceprint"
PRINT = DIR / "owner.npz"        # 录入的声纹向量
META = DIR / "owner.json"        # 录入时识别出的文字、门槛
LOG = core.DATA / "wake.log"
KEEP = DIR / "heard"             # 最近的候选片段录音，调试用
KEEP_N = 60
SAMPLES = 6                      # 录入时说几遍
NEAR = 0.08                      # 文字对得上时，声纹可以比门槛低这么多（离电脑远、声音小的时候分数会掉到 0.45 上下）
RETRY = 0.14                     # 十秒内连叫两次、两次声纹都只差这么一点，也算数
LEARN = DIR / "learned.npz"      # 平时成功唤醒的声纹：让声纹慢慢适应实际使用时的距离和音量
LEARN_N = 24
SURE = 0.12                      # 声纹分数比门槛高出这么多时，不管识别出的文字
MIN_S, MAX_S = 0.3, 2.5          # 唤醒词片段的长度范围（秒）
# 语音识别对 “Hi Bossa” 可能给出的写法；录入时实际识别出的文字也会算进来
BUILTIN = re.compile(r"bos+a|boss|both|basa|posa|bosser|busa|博萨|波萨|博莎|波莎|巴萨|伯萨")


GREET = re.compile(r"^(ハイ|hi|hai|hey|嗨|嘿|海|你好)")
BYE_PRE = re.compile(r"^(goodbye|bye|by|buy|bai|バイ|拜|掰|白|再见)+")
BYE_ALONE = {"bye", "byebye", "goodbye", "拜拜", "再见", "バイバイ"}


def norm(text):
    """只留字母、数字、汉字和日文假名（SenseVoice 常把 Hi Bossa 听成日文“はいボさ”）。"""
    t = re.sub(r"[^a-z0-9ぁ-ヿ一-鿿]", "", text.lower())
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in t)   # 平假名一律换成片假名再比


def text_like(text, known):
    """识别出的文字像不像唤醒词。known：录入时得到的几种写法（已规整）。"""
    t = norm(text)
    if not t:
        return False
    if BUILTIN.search(t):
        return True
    if any(k and (k in t and len(t) <= len(k) + 6 or difflib.SequenceMatcher(None, t, k).ratio() >= 0.75) for k in known):
        return True
    # 前半句听岔了、但结尾像名字也算（实测 Hi Bossa 出过“父さん”）；反正后面还有声纹把关
    if 3 <= len(t) <= 8 and any(difflib.SequenceMatcher(None, t[-len(n):], n).ratio() >= 0.6 for n in name_tails()):
        return True
    # 只听到了名字（Hi 被吞掉）：“坊さ”对“坊さん”
    return 2 <= len(t) <= 4 and any(difflib.SequenceMatcher(None, t, n).ratio() >= 0.8 for n in name_tails())


def score(emb, owner):
    """和录入样本里最像的三个的平均相似度。"""
    sims = np.sort(owner @ emb)[::-1]
    return float(sims[:3].mean())


def save_wav(path, seg):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())


_names = (None, set())


def name_tails():
    """录入时 “Hi Bossa” 被识别成的各种写法里，去掉 Hi 之后剩下的名字部分（比如“ボさ”）。"""
    global _names
    stamp = META.stat().st_mtime if META.exists() else None
    if stamp != _names[0]:
        tails = set()
        if stamp:
            for t in json.loads(META.read_text())["texts"]:
                k = norm(t)
                m = GREET.match(k)
                if m and len(k) - m.end() >= 2:
                    tails.add(k[m.end():])
        _names = (stamp, tails)
    return _names[1]


def is_bye(text):
    """是不是 “Bye Bossa”（或单独一句 bye / 拜拜）。只在醒着时用。
    识别对 “Bye” 很不稳（实测出过“拜ばい”“あぼさん”），所以：名字前面是 bye 类的音，或者只有一两个不像 Hi 的字，都算道别。"""
    t = norm(text)
    names = name_tails()

    def named(rest, builtin=True):
        return 0 < len(rest) <= 8 and (bool(builtin and BUILTIN.search(rest))
                                       or any(difflib.SequenceMatcher(None, rest, n).ratio() >= 0.6 for n in names))

    m = BYE_PRE.match(t)
    if m:
        rest = t[m.end():]
        return (t in BYE_ALONE or len(t) >= 3) if not rest else named(rest)
    if GREET.match(t):
        return False
    return any(named(t[i:], builtin=False) for i in (1, 2))


def check_password(typed):
    return hashlib.sha256(typed.encode()).hexdigest() == voice.load_config()["exit_password_sha256"]


def set_password():
    a = getpass.getpass("新的退出密码：")
    if not a or a != getpass.getpass("再输一遍："):
        print("两次不一样（或为空），没有修改。")
        return
    voice.load_config()   # 确保配置文件存在
    cfg = json.loads(voice.CONFIG.read_text())
    cfg["exit_password_sha256"] = hashlib.sha256(a.encode()).hexdigest()
    voice.CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    print("已修改，立刻生效。")


def load_owner():
    if not (PRINT.exists() and META.exists()):
        return None
    meta = json.loads(META.read_text())
    E = np.load(PRINT)["emb"]
    try:
        extra = np.load(LEARN)["emb"]
        if extra.ndim == 2 and extra.shape[1] == E.shape[1]:
            E = np.vstack([E, extra])
    except (OSError, ValueError, KeyError):
        pass
    return E, meta


def learn(emb):
    """把一次很有把握的唤醒记下来（最多留最近 LEARN_N 条）。重新录入声纹时会清空。"""
    try:
        try:
            old = np.load(LEARN)["emb"]
        except (OSError, ValueError, KeyError):
            old = np.zeros((0, len(emb)), dtype=np.float32)
        np.savez(LEARN, emb=np.vstack([old, emb[None, :]])[-LEARN_N:].astype(np.float32))
    except OSError:
        pass


# ---------------------------------------------------------------- 录入
def enroll(ui, res=None):
    """在脸的界面里跑：提示用户说 SAMPLES 遍 Hi Bossa，存下声纹。res：常驻模式传进来的现成模型和麦克风。"""
    ui.update(mode="loading", user="", reply="", tool="", confirm=None)
    if res:
        asr, spk, mic = res["asr"], res["spkm"], res["mic"]
    else:
        asr, spk = voice.load_asr(), voice.load_spk()
        mic = voice.Mic()
        ui["mic"] = mic
        time.sleep(2.5)
    mic.unmute()
    ui["mode"] = "listening"
    segs, embs, texts = [], [], []
    hint = ""
    while len(segs) < SAMPLES:
        ui["reply"] = f"录入声纹 {len(segs) + 1}/{SAMPLES}：请像平时叫我那样说  Hi Bossa{hint}"
        try:
            seg = mic.segments.get(timeout=0.2)
        except queue.Empty:
            if ui.get("quit"):
                return
            continue
        if seg is None:
            ui["error"] = "录音进程退出了，请检查麦克风"
            return
        seconds, loud = len(seg) / RATE, voice.loudness(seg)
        if seconds < MIN_S or loud < voice.MIN_LOUD:
            continue   # 杂音，不提示
        if seconds > MAX_S:
            hint = "（刚才太长了，只说 Hi Bossa）"
            continue
        text, _ = voice.recognize(asr, seg)
        segs.append(seg)
        embs.append(voice.voiceprint(spk, seg))
        texts.append(text)
        ui["user"] = f"{text}  （{seconds:.1f} 秒）"
        hint = ""
    mic.mute()
    ui["mode"] = "thinking"
    E = np.stack(embs)
    loo = [score(E[i], np.delete(E, i, axis=0)) for i in range(len(E))]   # 每一遍和其余几遍有多像
    keep = [i for i, s in enumerate(loo) if s >= 0.3]
    if len(keep) < 4:
        ui["mode"] = "listening"
        ui["error"] = "这几遍互相差别太大（可能混进了别的声音），请按 Esc 后重录"
        _write_log("录入失败\t" + " ".join(f"{s:.2f}" for s in loo) + "\t" + " | ".join(texts))
        return
    E = E[keep]
    loo_kept = [score(E[i], np.delete(E, i, axis=0)) for i in range(len(E))]
    threshold = round(float(min(0.6, max(0.38, min(loo_kept) - 0.15))), 3)
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PRINT, emb=E)
    LEARN.unlink(missing_ok=True)
    for n, i in enumerate(keep):
        save_wav(DIR / f"enroll-{n}.wav", segs[i])
    META.write_text(json.dumps({"threshold": threshold, "texts": [texts[i] for i in keep],
                                "self_scores": [round(s, 3) for s in loo_kept],
                                "time": time.strftime("%F %T")}, ensure_ascii=False, indent=2))
    _write_log(f"录入完成\t门槛 {threshold}\t自测 " + " ".join(f"{s:.2f}" for s in loo_kept) + "\t" + " | ".join(texts))
    ui.update(user="", reply="声纹录好了。以后对着电脑说 Hi Bossa，我就会醒来。")
    ui["mode"] = "listening"
    end = time.time() + 5
    while time.time() < end and not ui.get("quit"):
        time.sleep(0.1)
    mic.mute()
    ui["reply"] = ""
    if not res:
        ui["mode"] = "done"


# ---------------------------------------------------------------- 常驻：休眠 ↔ 对话
def _write_log(line):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(time.strftime("%F %T") + "\t" + line + "\n")
    print(line, flush=True)


def _model_up():
    try:
        with urllib.request.urlopen(core.BASE_URL.rsplit("/v1", 1)[0] + "/health", timeout=3) as r:
            ok = r.status == 200
    except OSError:
        return False
    return ok and subprocess.run(["systemctl", "--user", "is-active", core.SERVICE], capture_output=True, text=True).stdout.strip() == "active"


def sleep_until_called(ui, res):
    """休眠：界面是黑的（face.py 负责关屏），这里一直听，直到主人说 Hi Bossa。"""
    asr, spkm, mic = res["asr"], res["spkm"], res["mic"]
    E, meta = load_owner()
    threshold, known = float(meta["threshold"]), {norm(t) for t in meta["texts"]}
    minutes = voice.load_config()["sleep_model_minutes"]
    stop_at = None if minutes < 0 else time.time() + minutes * 60   # 到点把显卡上的大模型停掉；0 = 一休眠就停
    n = 0
    near = {"t": 0.0, "like": False}   # 上一次“差一点”的唤醒尝试
    ui.update(mode="sleeping", user="", reply="", tool="", error=None)
    mic.unmute()
    _write_log("休眠")
    while True:
        if ui.get("quit"):
            raise SystemExit
        if stop_at is not None and time.time() >= stop_at:
            stop_at = None
            subprocess.run(["systemctl", "--user", "stop", "--no-block", core.SERVICE], capture_output=True)
            _write_log("已停掉显卡上的大模型，下次唤醒时再加载")
        try:
            seg = mic.segments.get(timeout=1)
        except queue.Empty:
            continue
        if seg is None:
            ui.update(error="录音进程退出了，请检查麦克风", fatal=True)
            raise SystemExit
        seconds, loud = len(seg) / RATE, voice.loudness(seg)
        if not (MIN_S <= seconds <= MAX_S) or loud < voice.MIN_LOUD:
            continue
        text, _ = voice.recognize(asr, seg)
        like = text_like(text, known)
        emb = voice.voiceprint(spkm, seg)
        s = score(emb, E)
        # 文字像 + 声纹差不多；或者声纹非常像（识别对不到一秒的英文名字很不稳，别让它卡住主人）；
        # 或者十秒内连叫了两次，两次都只差一点、至少一次文字对得上（第一次没叫醒，人自然会再叫一次）
        ok = (like and s >= threshold - NEAR) or (s >= threshold + SURE and seconds <= 1.5)
        now = time.time()
        if not ok and s >= threshold - RETRY and now - near["t"] < 10 and (like or near["like"]):
            ok = True
        near = {"t": now, "like": like} if s >= threshold - RETRY else {"t": 0.0, "like": False}
        if ok and like and s >= threshold:
            learn(emb)
        n += 1
        save_wav(KEEP / f"{n % KEEP_N:02d}.wav", seg)
        _write_log(f"{seconds:.2f}s\t音量 {loud:.3f}\t文字 {'✓' if like else '✗'}\t声纹 {s:.2f}/{threshold}\t"
                   f"{'唤醒' if ok else '忽略'}\t{n % KEEP_N:02d}.wav\t{text}")
        if ok:
            mic.mute()
            return


def bossa(ui):
    """常驻主循环（在 face.py 的后台线程里跑）。"""
    ui.update(mode="loading", user="", reply="", tool="", confirm=None)
    cfg = voice.load_config()
    res = {"asr": voice.load_asr(), "asr_zh": voice.load_asr("zh"), "spkm": voice.load_spk(), "mic": voice.Mic(),
           "spk": voice.Speaker(voice.load_tts(), cfg["tts_speed"])}
    # 唤醒用原始麦克风（声纹是用它录的）；对话用消掉回声的那一路，这样 Bossa 说话时也能听见用户插话
    if cfg["echo_cancel"] and voice.start_echo_cancel():
        res["talk_mic"] = voice.Mic(voice.EC_SOURCE)
    ui.update(mic=res["mic"], spk=res["spk"])
    time.sleep(2.5)
    if load_owner() is None:
        enroll(ui, res)
    while not ui.get("quit") and load_owner() is not None:
        sleep_until_called(ui, res)
        ui["mode"] = "loading"
        ui["loading_text"] = "正在醒来…"
        if not _model_up():
            ui["loading_text"] = "正在把模型加载到显卡，大约半分钟…"
            res["spk"].say("稍等，我在加载模型，大概要半分钟。")
        try:
            core.ensure_server()
        except SystemExit as e:
            ui["error"] = "模型服务没有起来，稍后再叫我一次"
            _write_log(f"模型没起来：{e}")
            time.sleep(8)
            continue
        voice.run(ui, res)
