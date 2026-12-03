"""全屏“脸”界面：整块屏幕是一张脸，眼睛和嘴巴反映助理的状态。

  醒来中   眼睛闭着
  在听     眼睛睁着、偶尔眨眼；听到你说话时睁大
  在想     眼神往上游移，嘴的位置是三个跳动的点
  在说     嘴巴随声音开合

语音对话本身在后台线程里跑（voice.run），这里只负责画。Esc 或 Q 退出。

常驻模式（assistant --bossa，kiosk=True）多一个“休眠”状态：全黑、几秒后把屏幕关掉、独占键盘鼠标（挡住路人切到桌面）；
这时 Esc 是调出密码框，密码对了才退出。醒着的时候不独占，可以照常切换到别的窗口。

鼠标（醒着时）：
  点屏幕下方那句“你：……”   打开修改框，把听错的字改掉，回车后按改好的重新回答（也可以直接打字提问）
  点别的地方 / 按空格        让 Bossa 立刻停嘴（它还在想的话就不想了）
对着它说话同样能打断，见 voice.py。
"""
import math
import os
import random
import subprocess
import sys
import threading
import time

def _find_display():
    """从终端外（SSH、systemd）启动时没有 DISPLAY；桌面的编号也不固定（:0 或 :1），按实际存在的 X 套接字来定。"""
    cur = os.environ.get("DISPLAY", "")
    if cur and os.path.exists("/tmp/.X11-unix/X" + cur.split(":")[-1].split(".")[0]):
        return cur
    socks = sorted(f for f in os.listdir("/tmp/.X11-unix") if f.startswith("X")) if os.path.isdir("/tmp/.X11-unix") else []
    return ":" + socks[0][1:] if socks else cur


os.environ["DISPLAY"] = _find_display()
os.environ.setdefault("SDL_VIDEODRIVER", "x11")   # 连不上桌面就报错，不要悄悄退到看不见的后端
if "XAUTHORITY" not in os.environ:
    _xa = f"/run/user/{os.getuid()}/gdm/Xauthority"
    if os.path.exists(_xa):
        os.environ["XAUTHORITY"] = _xa
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

BG = (10, 12, 18)
EYE = (120, 225, 255)          # 已解锁
EYE_GUEST = (205, 210, 235)    # 访客模式：偏白
EYE_HEARING = (170, 245, 255)
DIM = (110, 125, 145)
TEXT = (225, 232, 240)
WARN = (255, 200, 80)
FONT_PATHS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/arphic/uming.ttc"]


def lerp(a, b, k):
    return a + (b - a) * k


# 表情 = 一组数值（眼睛开合、眼皮、眉毛、嘴角……），每帧朝目标值平滑过渡，所以任何两个表情之间都能自然切换。
#   open 眼睛睁开程度   lid 上眼皮盖住多少   slant 眼皮斜度（正：内侧低＝专注/凶；负：外侧低＝难过）
#   squint 下眼皮上抬    arc 笑眼（弯成 ^ ^）  big 左右眼大小差（好奇时一大一小）
#   brow 眉毛显现程度    brow_y 眉毛抬高       brow_slant 眉毛斜度（正：内侧低；负：内侧高＝担心）
#   smile 嘴角（1 笑，-1 撇嘴）  mouth_w 嘴宽   skew 歪嘴   blush 脸红   tilt 歪头
NEUTRAL = dict(open=1.0, lid=0.0, slant=0.0, squint=0.0, arc=0.0, big=0.0, brow=0.0, brow_y=0.0, brow_slant=0.0,
               smile=1.0, mouth_w=1.0, skew=0.0, blush=0.0, tilt=0.0)
EXPRESSIONS = {   # 名字 → (和 NEUTRAL 不同的数值, 嘴型, 旁边的小符号)
    "calm":      ({}, "smile", ""),
    "happy":     (dict(arc=1.0, smile=1.5, mouth_w=1.25, blush=0.8), "smile", "sparkle"),
    "curious":   (dict(big=0.22, brow=1.0, brow_y=0.9, tilt=0.8, smile=0.25, mouth_w=0.6, skew=0.5), "smile", "?"),
    "surprised": (dict(open=1.22, brow=1.0, brow_y=1.4), "o", "!"),
    "sorry":     (dict(open=0.9, lid=0.18, slant=-0.9, brow=1.0, brow_slant=-0.9, smile=-0.8, mouth_w=0.8), "smile", ""),
    "worried":   (dict(lid=0.1, slant=-0.5, brow=1.0, brow_slant=-0.7, brow_y=0.3, smile=0.0), "wavy", "sweat"),
    "proud":     (dict(lid=0.32, squint=0.12, brow=1.0, brow_y=0.5, smile=1.1, skew=0.9, tilt=-0.5), "smile", "sparkle"),
    "shy":       (dict(open=0.85, lid=0.15, blush=1.0, smile=0.7, mouth_w=0.55, tilt=0.4), "smile", ""),
    "focused":   (dict(open=0.82, lid=0.2, slant=0.55, brow=1.0, brow_slant=0.6, smile=0.1, mouth_w=0.5), "smile", ""),
    "attentive": (dict(open=1.15, brow=0.8, brow_y=0.8, smile=0.6, mouth_w=0.7), "smile", ""),
    "sleepy":    (dict(open=0.75, lid=0.5, smile=0.3, mouth_w=0.6), "smile", "zzz"),
    "yawn":      (dict(open=0.08, brow=0.6, brow_y=0.6), "yawn", ""),
    "dizzy":     (dict(open=0.8, lid=0.25, slant=-0.4, brow=1.0, brow_slant=-0.5, smile=-0.3), "wavy", "sweat"),
    "wink":      (dict(smile=1.3, blush=0.4), "smile", ""),
}
# 大模型在回答开头写的表情标记（见 assistant.VOICE_RULES）→ 表情名
EMOTION_TAGS = {"开心": "happy", "好奇": "curious", "惊讶": "surprised", "抱歉": "sorry", "担心": "worried",
                "得意": "proud", "害羞": "shy", "平静": "calm"}


class Face:
    def __init__(self, size):
        self.w, self.h = size
        path = next((p for p in FONT_PATHS if os.path.exists(p)), None)
        self.font = pygame.font.Font(path, max(18, self.h // 30))
        self.small = pygame.font.Font(path, max(14, self.h // 45))
        self.big = pygame.font.Font(path, max(40, self.h // 9))
        self.p = dict(NEUTRAL, open=0.0)   # 当前各项表情数值
        self.mouth = 0.0         # 嘴张开程度 0~1（跟着说话的声音）
        self.gaze = [0.0, 0.0]   # 视线偏移 -1~1
        self.gaze_to = [0.0, 0.0]
        now = time.time()
        self.next_blink = now + 2
        self.blink_until = 0.0
        self.blink_twice = False
        self.next_gaze = now + 3
        self.idle_since = now    # 从什么时候起没人理它：久了会走神、打哈欠、犯困
        self.fidget = ("", 0.0)  # 走神时的小动作 (表情名, 到什么时候)
        self.next_fidget = now + random.uniform(8, 15)
        self.last = now
        self.name, self.mouth_kind, self.deco = "calm", "smile", ""
        self.deco_since = now

    # ---- 状态 → 现在该是什么表情
    def choose(self, ui, mode, speaking, hearing, busy, now):
        """返回表情名。优先级：出错 > 刚被打断 > 等确认 > 在听 > 这次回答的情绪 > 在想/在查 > 发呆的小动作。"""
        event, at = ui.get("event", ("", 0))
        if mode in ("loading", "done"):
            return "sleepy" if mode == "done" else "calm"
        if ui.get("error"):
            return "dizzy"
        if event and now - at < 0.9:
            return event
        if ui.get("confirm"):
            return "curious"
        if hearing:
            return "attentive"
        emotion, e_at = ui.get("emotion", ("", 0))
        if emotion and (speaking or busy or now - e_at < 2.5) and emotion != "calm":
            return emotion
        if mode == "thinking" and not speaking and not busy:
            return "focused" if ui.get("tool") else "calm"
        if speaking or busy:
            return "calm"
        idle = now - self.idle_since
        if idle > 150:
            return "sleepy"
        if now < self.fidget[1]:
            return self.fidget[0]
        if now > self.next_fidget and idle > 6:
            pick = random.choices(["happy", "curious", "wink", "yawn", "proud"], [3, 3, 2, 2 if idle > 40 else 0.3, 1])[0]
            self.fidget = (pick, now + {"yawn": 1.8, "wink": 0.5}.get(pick, 1.3))
            self.next_fidget = now + random.uniform(9, 22)
            return pick
        return "calm"

    def update(self, ui):
        now = time.time()
        dt, self.last = min(0.1, now - self.last), now
        mode = ui.get("mode", "loading")
        spk, mic = ui.get("spk"), ui.get("mic")
        level = spk.mouth() if spk else None
        speaking = level is not None
        busy = bool(spk and getattr(spk, "busy", lambda: False)())   # 两句话之间的空档也算在说
        hearing = bool(mic and mic.hearing) and mode == "listening" and not speaking
        if hearing or speaking or busy or mode != "listening" or ui.get("mouse_until", 0) > now:
            self.idle_since = now

        name = self.choose(ui, mode, speaking, hearing, busy, now)
        if name != self.name:
            self.name, self.deco_since = name, now
        values, self.mouth_kind, self.deco = EXPRESSIONS[name]
        target = dict(NEUTRAL, **values)

        if now > self.next_blink:   # 眨眼；偶尔连眨两下
            self.blink_until = now + 0.13
            self.blink_twice = random.random() < 0.2
            self.next_blink = now + (random.uniform(4, 9) if name == "sleepy" else random.uniform(2.5, 6.0))
        blinking = now < self.blink_until or (self.blink_twice and 0.22 < now - self.blink_until + 0.13 < 0.35)
        if mode in ("loading", "done"):
            target["open"] = 0.06
        elif blinking and name not in ("happy", "yawn"):
            target["open"] = 0.05
        elif name == "calm":
            target["open"] = 1.0 + 0.02 * math.sin(now * 1.3)   # 轻微“呼吸”
        speed = 22 if blinking or target["open"] < 0.1 else 12
        for k, v in target.items():
            self.p[k] = lerp(self.p[k], v, min(1, dt * (speed if k == "open" else 9)))

        tool = ui.get("tool", "")
        if mode == "thinking" and not speaking and not busy:
            if tool.startswith(("web_search", "fetch_page")):          # 上网查：眼睛左右扫
                self.gaze_to = [0.9 * math.sin(now * 3.2), 0.15]
            elif tool.startswith("search_knowledge"):                   # 翻自己的笔记：往左上方回忆
                self.gaze_to = [-0.7 + 0.15 * math.sin(now * 1.5), -0.7]
            elif tool:                                                   # 动手操作：盯着下面干活
                self.gaze_to = [0.3 * math.sin(now * 5), 0.55]
            else:
                self.gaze_to = [0.75 * math.sin(now * 1.1), -0.8]
        elif ui.get("editing"):
            self.gaze_to = [0.0, 0.9]                                    # 你在改字：低头看着输入框
        elif name == "shy":
            self.gaze_to = [0.5, 0.6]
        elif hearing or speaking or busy or name in ("surprised", "attentive", "dizzy"):
            self.gaze_to = [0.0, 0.0]
        elif now > self.next_gaze:
            self.gaze_to = [random.uniform(-0.5, 0.5), random.uniform(-0.3, 0.3)] if random.random() < 0.6 else [0, 0]
            self.next_gaze = now + random.uniform(2, 5)
        for i in (0, 1):
            self.gaze[i] = lerp(self.gaze[i], self.gaze_to[i], min(1, dt * 7))

        target_mouth = level if speaking else 0.0
        self.mouth = lerp(self.mouth, target_mouth, min(1, dt * (30 if target_mouth > self.mouth else 14)))
        return mode, speaking, hearing, busy

    # ---- 画
    def arc(self, surf, color, cx, cy, half_w, depth, thick, skew=0.0, wave=0.0):
        """一条弧线嘴（或笑眼）：depth>0 嘴角上扬，<0 下撇；用一串圆点连成，draw.arc 画粗线会有空洞。"""
        for i in range(41):
            x = i / 20 - 1
            y = depth * (1 - x * x) - depth * 0.5 + skew * x + (wave * math.sin(x * math.pi * 2.5) if wave else 0)
            pygame.draw.circle(surf, color, (int(cx + x * half_w), int(cy + y)), thick)

    def draw(self, surf, ui, captions=True):
        if ui.get("mode") == "sleeping":   # 休眠：全黑；刚碰过键盘鼠标时给一行提示
            surf.fill((0, 0, 0))
            self.p["open"], self.last, self.idle_since = 0.0, time.time(), time.time()
            if ui.get("hint_until", 0) > time.time():
                img = self.small.render("说  Hi Bossa  唤醒我", True, (70, 80, 95))
                surf.blit(img, ((self.w - img.get_width()) // 2, int(self.h * 0.9)))
            return
        mode, speaking, hearing, busy = self.update(ui)
        w, h, p = self.w, self.h, self.p
        now = time.time()
        surf.fill(BG)
        unlocked = not ui.get("guest_mode") or ui.get("unlocked_until", 0) > now
        color = EYE_HEARING if hearing else (EYE if unlocked else EYE_GUEST)
        if ui.get("guest_mode") and mode not in ("loading", "done"):
            left = int(ui.get("unlocked_until", 0) - now)
            label = f"已解锁  {left // 60}:{left % 60:02d}" if unlocked else "访客模式"
            surf.blit(self.small.render(label, True, EYE if unlocked else DIM), (20, 14))

        bob = math.sin(now * 6) * h * 0.006 if self.name == "happy" else 0   # 开心时轻轻颠
        gx, gy = self.gaze[0] * w * 0.03, self.gaze[1] * h * 0.035 + bob
        thick = max(3, int(h * 0.008))
        for side in (-1, 1):   # -1 左眼，1 右眼
            scale = 1 + side * p["big"]
            if self.name == "wink" and side == 1:
                scale = 1.0
            ew, eh = w * 0.105 * scale, h * 0.27 * scale * p["open"]
            cx = w * (0.5 + side * 0.17) + gx
            cy = h * 0.36 + gy + side * p["tilt"] * h * 0.03
            winking = self.name == "wink" and side == 1
            if p["arc"] > 0.5 or winking:   # 笑眼：一道向上拱的弧
                self.arc(surf, color, cx, cy + h * 0.02, ew * 0.5, -h * 0.07, int(thick * 1.6))
            else:
                r = pygame.Rect(0, 0, int(ew), max(int(h * 0.012), int(eh)))
                r.center = (int(cx), int(cy))
                pygame.draw.rect(surf, color, r, border_radius=int(min(r.w, r.h) * 0.45))
                inner, outer = (r.right, r.left) if side < 0 else (r.left, r.right)   # 靠脸中间的一侧 / 靠外的一侧
                lid_in = p["lid"] + max(0, p["slant"]) * 0.38
                lid_out = p["lid"] + max(0, -p["slant"]) * 0.38
                if max(lid_in, lid_out) > 0.02 and r.h > h * 0.03:   # 上眼皮：用背景色盖掉眼睛上面一块
                    pygame.draw.polygon(surf, BG, [(inner, r.top - 2), (outer, r.top - 2),
                                                   (outer, r.top + r.h * lid_out), (inner, r.top + r.h * lid_in)])
                if p["squint"] > 0.02:
                    pygame.draw.rect(surf, BG, (r.left - 1, int(r.bottom - r.h * p["squint"]), r.w + 2, r.h))
            if p["brow"] > 0.05:   # 眉毛
                bc = tuple(int(lerp(BG[k], color[k], min(1, p["brow"]))) for k in range(3))
                by = cy - h * 0.27 * scale * 0.5 - h * (0.045 + 0.03 * p["brow_y"])
                dy = p["brow_slant"] * h * 0.028
                x_in, x_out = cx - side * ew * 0.45, cx + side * ew * 0.45
                pygame.draw.line(surf, bc, (int(x_in), int(by + dy)), (int(x_out), int(by - dy)), max(4, int(h * 0.013)))
                for x, y in ((x_in, by + dy), (x_out, by - dy)):
                    pygame.draw.circle(surf, bc, (int(x), int(y)), max(2, int(h * 0.0065)))
            if p["blush"] > 0.05:   # 脸红
                a = min(1, p["blush"]) * 0.5
                pink = tuple(int(lerp(BG[k], (255, 110, 150)[k], a)) for k in range(3))
                b = pygame.Rect(0, 0, int(w * 0.075), int(h * 0.045))
                b.center = (int(w * (0.5 + side * 0.25) + gx * 0.6), int(h * 0.56 + gy * 0.6))
                pygame.draw.ellipse(surf, pink, b)

        mx, my = w * 0.5 + gx * 0.4, h * 0.66 + gy * 0.4
        kind = self.mouth_kind
        if mode == "thinking" and not speaking and not busy and not ui.get("confirm"):
            for i in range(3):   # 三个依次跳动的点
                bounce = max(0.0, math.sin(now * 5 - i * 0.9)) * h * 0.025
                pygame.draw.circle(surf, color, (int(mx + (i - 1) * w * 0.045), int(my - bounce)), int(h * 0.016))
        elif speaking or self.mouth > 0.03:
            wide = 1.2 if self.name in ("happy", "proud") else (0.8 if self.name in ("sorry", "worried", "shy") else 1.0)
            mw, mh = w * (0.11 + 0.03 * self.mouth) * wide, h * (0.022 + 0.17 * self.mouth)
            r = pygame.Rect(0, 0, int(mw), int(mh))
            r.center = (int(mx), int(my))
            pygame.draw.rect(surf, color, r, border_radius=int(min(r.w, r.h) * 0.5))
        elif mode in ("loading", "done"):
            r = pygame.Rect(0, 0, int(w * 0.07), int(h * 0.012))
            r.center = (int(mx), int(my))
            pygame.draw.rect(surf, color, r, border_radius=r.h // 2)
        elif kind == "o":
            r = pygame.Rect(0, 0, int(w * 0.045), int(h * 0.1))
            r.center = (int(mx), int(my))
            pygame.draw.ellipse(surf, color, r, width=thick * 2)
        elif kind == "yawn":
            t = min(1.0, (now - self.deco_since) / 0.5)
            r = pygame.Rect(0, 0, int(w * 0.06), int(h * (0.03 + 0.12 * t)))
            r.center = (int(mx), int(my))
            pygame.draw.ellipse(surf, color, r)
        elif kind == "wavy":
            self.arc(surf, color, mx, my, w * 0.07, 0, thick, wave=h * 0.012)
        else:
            self.arc(surf, color, mx, my - h * 0.01, w * 0.085 * p["mouth_w"], h * 0.07 * p["smile"], thick,
                     skew=p["skew"] * h * 0.02)

        self.decorate(surf, color, now)
        if captions:
            self.captions(surf, ui, mode, speaking)

    def decorate(self, surf, color, now):
        """表情旁边的小符号：问号、感叹号、汗滴、星星、Zzz。"""
        w, h, t = self.w, self.h, now - self.deco_since
        if self.deco in ("?", "!"):
            pop = min(1.0, t / 0.15)
            img = self.big.render(self.deco, True, WARN if self.deco == "!" else color)
            img = pygame.transform.rotozoom(img, -12 + 6 * math.sin(now * 3), 0.6 + 0.4 * pop)
            surf.blit(img, (int(w * 0.79), int(h * 0.11 + math.sin(now * 2.5) * h * 0.012)))
        elif self.deco == "zzz":
            for i in range(3):
                ph = (now * 0.35 + i / 3) % 1
                c = tuple(int(lerp(BG[k], color[k], math.sin(ph * math.pi) * 0.8)) for k in range(3))
                img = pygame.transform.rotozoom(self.font.render("z", True, c), 0, 1.0 + ph * 1.6)
                surf.blit(img, (int(w * (0.76 + 0.06 * ph)), int(h * (0.28 - 0.2 * ph))))
        elif self.deco == "sweat":
            ph = (now * 0.6) % 1
            x, y = int(w * 0.795), int(h * (0.2 + 0.07 * ph))
            c = tuple(int(lerp(BG[k], (150, 215, 255)[k], 1 - ph * 0.8)) for k in range(3))
            r = int(h * 0.016)
            pygame.draw.circle(surf, c, (x, y), r)
            pygame.draw.polygon(surf, c, [(x - r, y - 2), (x + r, y - 2), (x, y - int(r * 2.6))])
        elif self.deco == "sparkle":
            for i, (fx, fy) in enumerate(((0.2, 0.2), (0.8, 0.17), (0.86, 0.52))):
                a = max(0.0, math.sin(now * 3 + i * 2.1))
                c = tuple(int(lerp(BG[k], (255, 235, 150)[k], a)) for k in range(3))
                r = h * 0.022 * (0.6 + 0.4 * a)
                x, y = w * fx, h * fy
                pygame.draw.polygon(surf, c, [(x, y - r), (x + r * 0.28, y - r * 0.28), (x + r, y), (x + r * 0.28, y + r * 0.28),
                                              (x, y + r), (x - r * 0.28, y + r * 0.28), (x - r, y), (x - r * 0.28, y - r * 0.28)])

    def wrap(self, text, font, width, max_lines):
        lines, cur = [], ""
        for ch in text.replace("\n", " "):
            if font.size(cur + ch)[0] > width:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        lines.append(cur)
        return lines[-max_lines:]   # 太长时只留最后几行

    def captions(self, surf, ui, mode, speaking):
        w, h = self.w, self.h
        width = int(w * 0.8)
        rows = []   # (文字, 字体, 颜色)
        if ui.get("error"):
            rows.append((ui["error"], self.font, WARN))
        elif mode == "loading":
            rows.append((ui.get("loading_text") or "正在醒来…", self.font, DIM))
        elif ui.get("confirm"):
            for line in self.wrap(ui["confirm"], self.font, width, 3):
                rows.append((line, self.font, WARN))
            rows.append(("说 Yes 执行，说 No 取消   ·   也可以按 回车 / Esc", self.small, DIM))
        else:
            if ui.get("user"):
                rows.append((self.wrap("你：" + ui["user"], self.small, width, 1)[0], self.small, DIM))
            if ui.get("reply"):
                for line in self.wrap(ui["reply"].strip(), self.font, width, 2):
                    rows.append((line, self.font, TEXT))
            elif mode == "thinking" and ui.get("tool"):
                rows.append((self.wrap(ui["tool"], self.small, width, 1)[0], self.small, DIM))
            if ui.get("mouse_until", 0) > time.time() and mode in ("listening", "thinking"):   # 动了鼠标：告诉他能点什么
                tip = "点这句话可以修改  ·  点别处或按空格让我停下" if ui.get("user") else "点这里可以打字"
                rows.append((tip, self.small, (80, 92, 110)))
        y = h * 0.955 - sum(f.get_linesize() for _, f, _ in rows)
        for text, font, color in rows:
            img = font.render(text, True, color)
            surf.blit(img, ((w - img.get_width()) // 2, int(y)))
            y += font.get_linesize()
        if not ui.get("kiosk"):
            hint = self.small.render("Esc 退出", True, (45, 52, 64))
            surf.blit(hint, (w - hint.get_width() - 20, 14))

    def password(self, surf, typed, msg):
        """退出密码框：盖在画面中间。"""
        w, h = self.w, self.h
        box = pygame.Rect(0, 0, int(w * 0.36), int(h * 0.2))
        box.center = (w // 2, h // 2)
        pygame.draw.rect(surf, (18, 22, 30), box, border_radius=18)
        pygame.draw.rect(surf, DIM, box, width=2, border_radius=18)
        rows = [("输入密码后按回车退出（Esc 取消）", self.small, DIM), ("●" * len(typed) or " ", self.font, TEXT), (msg or " ", self.small, WARN)]
        y = box.centery - sum(f.get_linesize() for _, f, _ in rows) // 2
        for text, font, color in rows:
            img = font.render(text, True, color)
            surf.blit(img, ((w - img.get_width()) // 2, y))
            y += font.get_linesize()


class Editor:
    """修改上一句话的输入框：盖在屏幕下方，支持输入法、左右移动光标、点击定位。"""

    def __init__(self, text):
        self.origin = text
        self.text = text
        self.pos = len(text)
        self.comp = ""       # 输入法里还没上屏的拼音
        self.lines = []      # 上次画出来的每一行：(起始下标, 文字, 矩形)，点击定位用
        self.box = pygame.Rect(0, 0, 1, 1)

    def insert(self, t):
        self.text = self.text[:self.pos] + t + self.text[self.pos:]
        self.pos += len(t)

    def key(self, ev):
        ctrl = ev.mod & pygame.KMOD_CTRL
        if ev.key == pygame.K_LEFT:
            self.pos = max(0, self.pos - 1)
        elif ev.key == pygame.K_RIGHT:
            self.pos = min(len(self.text), self.pos + 1)
        elif ev.key == pygame.K_HOME or (ctrl and ev.key == pygame.K_a):
            self.pos = 0
        elif ev.key == pygame.K_END or (ctrl and ev.key == pygame.K_e):
            self.pos = len(self.text)
        elif ev.key == pygame.K_BACKSPACE and self.pos:
            self.text = self.text[:self.pos - 1] + self.text[self.pos:]
            self.pos -= 1
        elif ev.key == pygame.K_DELETE:
            self.text = self.text[:self.pos] + self.text[self.pos + 1:]
        elif ctrl and ev.key == pygame.K_u:   # 清空重打
            self.text, self.pos = "", 0

    def click(self, at):
        if self.comp:
            return
        for start, line, rect in self.lines:
            if rect.top <= at[1] < rect.bottom:
                x, k = rect.left, 0
                for k, ch in enumerate(line):
                    wch = self.font.size(ch)[0]
                    if at[0] < x + wch / 2:
                        break
                    x += wch
                else:
                    k = len(line)
                self.pos = min(len(self.text), start + k)
                return

    def draw(self, surf, face):
        self.font = font = face.font
        w, h = face.w, face.h
        width = int(w * 0.76)
        shown = self.text[:self.pos] + self.comp + self.text[self.pos:]
        caret = self.pos + len(self.comp)
        rows, cur, start = [], "", 0
        for i, ch in enumerate(shown):
            if font.size(cur + ch)[0] > width:
                rows.append((start, cur))
                cur, start = "", i
            cur += ch
        rows.append((start, cur))
        lh, pad = font.get_linesize(), int(h * 0.02)
        box = pygame.Rect(0, 0, width + pad * 2, lh * len(rows) + face.small.get_linesize() + pad * 3)
        box.midbottom = (w // 2, int(h * 0.965))
        self.box = box
        pygame.draw.rect(surf, (18, 22, 30), box, border_radius=16)
        pygame.draw.rect(surf, EYE, box, width=2, border_radius=16)
        tip = face.small.render("改好后按回车发送  ·  Esc 取消", True, DIM)
        surf.blit(tip, (box.left + pad, box.top + pad))
        y = box.top + pad * 2 + face.small.get_linesize()
        self.lines = []
        for start, line in rows:
            rect = pygame.Rect(box.left + pad, y, width, lh)
            surf.blit(font.render(line, True, TEXT), rect.topleft)
            if self.comp and start <= self.pos < start + len(line) + 1:   # 给没上屏的拼音画下划线
                a = font.size(line[:max(0, self.pos - start)])[0]
                b = font.size(line[:max(0, min(len(line), caret - start))])[0]
                pygame.draw.line(surf, DIM, (rect.left + a, rect.bottom - 3), (rect.left + b, rect.bottom - 3), 2)
            if start <= caret <= start + len(line) and (caret < start + len(line) or (start, line) == rows[-1]):
                cx = rect.left + font.size(line[:caret - start])[0]
                if time.time() % 1 < 0.6:
                    pygame.draw.line(surf, TEXT, (cx, y + 3), (cx, y + lh - 3), 2)
                pygame.key.set_text_input_rect(pygame.Rect(cx, y, 2, lh))   # 输入法候选框跟着光标走
            if not self.comp:   # 点击定位用的下标是不含拼音的
                self.lines.append((start, line, rect))
            y += lh


def screen_power(on):
    """开关显示器（GNOME/mutter 的省电模式）；不行就退回 xset。"""
    r = subprocess.run(["busctl", "--user", "set-property", "org.gnome.Mutter.DisplayConfig", "/org/gnome/Mutter/DisplayConfig",
                        "org.gnome.Mutter.DisplayConfig", "PowerSaveMode", "i", "0" if on else "3"], capture_output=True)
    if r.returncode:
        subprocess.run(["xset", "dpms", "force", "on" if on else "off"], capture_output=True)


def main(target=None, kiosk=False):
    """target(ui)：在后台线程里跑的东西，默认是语音对话；声纹录入（wake.enroll）、常驻循环（wake.bossa）也借这张脸。
    kiosk：常驻模式，见文件开头。"""
    import assistant as core
    import voice
    import wake
    target = target or voice.run

    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("Bossa")
    pygame.mouse.set_visible(False)
    pygame.key.stop_text_input()   # 不走输入法，密码框才能直接收到按键
    face = Face(screen.get_size())
    ui = {"mode": "loading", "kiosk": kiosk}

    def worker():
        try:
            target(ui)
        except SystemExit:
            pass
        except Exception as e:   # 把后台线程的错误显示到脸上，而不是悄悄死掉
            ui["error"] = f"出错了：{e}"
            core.console.print_exception()

    import signal
    signal.signal(signal.SIGTERM, lambda *_: ui.update(quit=True))   # systemctl stop：照常收尾退出（SDL 默认把它变成 QUIT 事件，常驻模式下会被忽略）
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    clock = pygame.time.Clock()
    done_at = None
    started = last_input = time.time()
    mouse_at = 0.0                 # 上次动鼠标的时间：动了才显示指针和“能点什么”的提示
    pw, pw_msg = None, ""          # pw 不是 None 表示密码框开着
    editor = None                  # 修改框
    screen_off = grabbed = cursor = blanked = False

    def close_editor(text):
        nonlocal editor
        ui["edit_result"] = {"text": text or "", "replace": bool(editor.origin)}
        editor = None
        pygame.key.stop_text_input()

    while True:
        now = time.time()
        mode = ui.get("mode")
        awake = mode in ("listening", "thinking") and not ui.get("confirm") and not ui.get("error")
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT and not kiosk:
                ui["quit"] = True
            elif ev.type == pygame.MOUSEMOTION and now - started > 2:
                last_input = mouse_at = now
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                last_input = mouse_at = now
                if pw is not None or not awake:
                    pass
                elif editor:
                    editor.click(ev.pos)
                elif ev.pos[1] > face.h * 0.8:       # 屏幕下方那一条（“你：……”所在的地方）：打开修改框
                    editor = Editor(ui.get("user", ""))
                    ui.pop("edit_result", None)
                    ui["editing"] = True
                    pygame.key.start_text_input()
                else:                                 # 点脸：让它停嘴
                    ui["stop"] = True
            elif ev.type == pygame.TEXTINPUT and editor:
                editor.comp = ""
                editor.insert(ev.text)
            elif ev.type == pygame.TEXTEDITING and editor:
                editor.comp = ev.text
            elif ev.type == pygame.KEYDOWN:
                last_input = now
                if editor:
                    if editor.comp:
                        pass                          # 输入法正在组字：按键归输入法
                    elif ev.key == pygame.K_ESCAPE:
                        close_editor(None)
                    elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        close_editor(editor.text)
                    else:
                        editor.key(ev)
                elif pw is None and ui.get("confirm") and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_y,
                                                                     pygame.K_ESCAPE, pygame.K_n):
                    ui["confirm_answer"] = ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_y)
                elif pw is None and ev.key == pygame.K_SPACE and awake:
                    ui["stop"] = True
                elif not kiosk:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        ui["quit"] = True
                elif pw is None:
                    if ev.key == pygame.K_ESCAPE:
                        pw, pw_msg = "", ""
                elif ev.key == pygame.K_ESCAPE:
                    pw = None
                elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if wake.check_password(pw):
                        ui["quit"], pw = True, None
                    else:
                        pw, pw_msg = "", "密码不对"
                elif ev.key == pygame.K_BACKSPACE:
                    pw = pw[:-1]
                else:
                    name = pygame.key.name(ev.key)
                    ch = ev.unicode if ev.unicode and ev.unicode.isprintable() else (name if len(name) == 1 else "")
                    pw = (pw + ch)[:64]
        if pw is not None and now - last_input > 20:
            pw = None
        if editor and not awake:      # 修改到一半 Bossa 进了别的状态（比如休眠）：收起来
            close_editor(None)
        want_cursor = editor is not None or (awake and now - mouse_at < 4)
        if want_cursor != cursor:
            pygame.mouse.set_visible(want_cursor)
            cursor = want_cursor
        ui["mouse_until"] = mouse_at + 4
        if kiosk:
            sleeping = mode == "sleeping" and not ui.get("quit")
            want_off = sleeping and pw is None and now - last_input > 8
            if want_off != screen_off:
                # 关屏期间不能留着全屏窗口：gnome-shell 会对着关掉的显示器空转，一个核跑满、风扇狂转（实测 100% → 0%）。
                # 所以关屏前缩成一个无边框小窗口，开屏前再变回全屏；反正屏幕是黑的，看不出来。
                if want_off:
                    screen = pygame.display.set_mode((320, 200), pygame.NOFRAME)
                    screen.fill((0, 0, 0))
                    pygame.display.flip()
                    pygame.event.pump()
                    screen_power(False)
                else:
                    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    screen.fill((0, 0, 0))
                    pygame.display.flip()
                    screen_power(True)
                pygame.mouse.set_visible(False)
                cursor = grabbed = False       # 窗口变过了，下面重新独占一次
                screen_off = want_off
            if sleeping != grabbed:   # 休眠时独占键盘鼠标；醒着时放开，方便切到 Bossa 打开的窗口
                pygame.event.set_grab(sleeping)
                pygame.event.set_keyboard_grab(sleeping)
                grabbed = sleeping
            ui["hint_until"] = last_input + 8 if now - started > 2 else 0
        if not (screen_off and blanked):   # 显示器关着时不再送帧：否则 gnome-shell 等不到垂直同步会空转，一个核跑满、风扇狂转
            face.draw(screen, ui, captions=editor is None)
            if editor:
                editor.draw(screen, face)
            if pw is not None:
                face.password(screen, pw, pw_msg)
            pygame.display.flip()
            blanked = screen_off
        clock.tick(5 if screen_off else 30)
        if ui.get("fatal") or ui.get("quit") or (ui.get("mode") == "done" and not ui.get("error")):
            done_at = done_at or time.time()
            if not thread.is_alive() or time.time() - done_at > 3:
                break
    spk, mic = ui.get("spk"), ui.get("mic")
    if spk:
        spk.stop()
    if mic:
        mic.close()
    if screen_off:
        screen_power(True)
    pygame.quit()
    if ui.get("fatal"):
        sys.exit(1)   # 让 systemd 重启


def preview(path, size=(640, 360)):
    """不开窗口，把每种表情各画一帧拼成一张图（开发时检查外观用）。"""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))

    class Fake:
        def __init__(self, level=None, hearing=False):
            self.level, self.hearing = level, hearing

        def mouth(self):
            return self.level

        def busy(self):
            return self.level is not None

    names = list(EXPRESSIONS)
    extra = [("在说话", {"mode": "thinking", "spk": Fake(0.8), "mic": Fake(), "reply": "硬盘还剩三百零四个G。"}),
             ("在想", {"mode": "thinking", "spk": Fake(), "mic": Fake(), "tool": "web_search vLLM"})]
    cols = 4
    rows = (len(names) + len(extra) + cols - 1) // cols
    sheet = pygame.Surface((size[0] * cols, size[1] * rows))
    for n, item in enumerate(names + extra):
        face = Face(size)
        surf = pygame.Surface(size)
        if isinstance(item, str):
            label, ui = item, {"mode": "listening", "spk": Fake(), "mic": Fake()}
            face.choose = lambda *a, _n=item: _n
        else:
            label, ui = item
        for _ in range(60):   # 多画几帧让缓动走到位
            face.last = time.time() - 0.05
            face.next_blink = time.time() + 99
            face.deco_since = time.time() - 1
            face.draw(surf, ui)
        surf.blit(face.small.render(label, True, TEXT), (8, 4))
        sheet.blit(surf, ((n % cols) * size[0], (n // cols) * size[1]))
    pygame.image.save(sheet, path)


if __name__ == "__main__":
    main()
