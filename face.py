"""全屏“脸”界面：整块屏幕是一张脸，眼睛和嘴巴反映助理的状态。

  醒来中   眼睛闭着
  在听     眼睛睁着、偶尔眨眼；听到你说话时睁大
  在想     眼神往上游移，嘴的位置是三个跳动的点
  在说     嘴巴随声音开合

语音对话本身在后台线程里跑（voice.run），这里只负责画。Esc 或 Q 退出。

常驻模式（assistant --bossa，kiosk=True）多一个“休眠”状态：全黑、几秒后把屏幕关掉、独占键盘鼠标（挡住路人切到桌面）；
这时 Esc 是调出密码框，密码对了才退出。醒着的时候不独占，可以照常切换到别的窗口。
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


class Face:
    def __init__(self, size):
        self.w, self.h = size
        path = next((p for p in FONT_PATHS if os.path.exists(p)), None)
        self.font = pygame.font.Font(path, max(18, self.h // 30))
        self.small = pygame.font.Font(path, max(14, self.h // 45))
        self.open = 0.0          # 眼睛睁开程度 0~1.15
        self.mouth = 0.0         # 嘴张开程度 0~1
        self.gaze = [0.0, 0.0]   # 视线偏移 -1~1
        self.gaze_to = [0.0, 0.0]
        self.next_blink = time.time() + 2
        self.blink_until = 0.0
        self.next_gaze = time.time() + 3
        self.last = time.time()

    # ---- 状态 → 动画目标
    def update(self, ui):
        now = time.time()
        dt, self.last = min(0.1, now - self.last), now
        mode = ui.get("mode", "loading")
        spk, mic = ui.get("spk"), ui.get("mic")
        level = spk.mouth() if spk else None
        speaking = level is not None
        hearing = bool(mic and mic.hearing) and mode == "listening" and not speaking

        if now > self.next_blink:
            self.blink_until = now + 0.13
            self.next_blink = now + random.uniform(2.5, 6.0)
        if mode in ("loading", "done"):
            target_open = 0.06
        elif now < self.blink_until:
            target_open = 0.05
        elif hearing:
            target_open = 1.15
        elif mode == "thinking" and not speaking:
            target_open = 0.8
        else:
            target_open = 1.0 + 0.02 * math.sin(now * 1.3)   # 轻微“呼吸”
        self.open = lerp(self.open, target_open, min(1, dt * 22))

        if mode == "thinking" and not speaking:
            self.gaze_to = [0.75 * math.sin(now * 1.1), -0.8]
        elif hearing or speaking:
            self.gaze_to = [0.0, 0.0]
        elif now > self.next_gaze:
            self.gaze_to = [random.uniform(-0.5, 0.5), random.uniform(-0.3, 0.3)] if random.random() < 0.6 else [0, 0]
            self.next_gaze = now + random.uniform(2, 5)
        for i in (0, 1):
            self.gaze[i] = lerp(self.gaze[i], self.gaze_to[i], min(1, dt * 7))

        target_mouth = level if speaking else 0.0
        self.mouth = lerp(self.mouth, target_mouth, min(1, dt * (30 if target_mouth > self.mouth else 14)))
        return mode, speaking, hearing

    # ---- 画
    def draw(self, surf, ui):
        if ui.get("mode") == "sleeping":   # 休眠：全黑；刚碰过键盘鼠标时给一行提示
            surf.fill((0, 0, 0))
            self.open, self.last = 0.0, time.time()
            if ui.get("hint_until", 0) > time.time():
                img = self.small.render("说  Hi Bossa  唤醒我", True, (70, 80, 95))
                surf.blit(img, ((self.w - img.get_width()) // 2, int(self.h * 0.9)))
            return
        mode, speaking, hearing = self.update(ui)
        w, h = self.w, self.h
        now = time.time()
        surf.fill(BG)
        unlocked = not ui.get("guest_mode") or ui.get("unlocked_until", 0) > now
        color = EYE_HEARING if hearing else (EYE if unlocked else EYE_GUEST)
        if ui.get("guest_mode") and mode not in ("loading", "done"):
            left = int(ui.get("unlocked_until", 0) - now)
            label = f"已解锁  {left // 60}:{left % 60:02d}" if unlocked else "访客模式"
            surf.blit(self.small.render(label, True, EYE if unlocked else DIM), (20, 14))

        ew, eh = w * 0.105, h * 0.27 * self.open
        gx, gy = self.gaze[0] * w * 0.03, self.gaze[1] * h * 0.035
        for cx in (w * 0.33, w * 0.67):
            r = pygame.Rect(0, 0, int(ew), max(int(h * 0.012), int(eh)))
            r.center = (int(cx + gx), int(h * 0.36 + gy))
            pygame.draw.rect(surf, color, r, border_radius=int(min(r.w, r.h) * 0.45))

        mx, my = w * 0.5 + gx * 0.4, h * 0.66 + gy * 0.4
        if mode == "thinking" and not speaking:
            for i in range(3):   # 三个依次跳动的点
                bounce = max(0.0, math.sin(now * 5 - i * 0.9)) * h * 0.025
                pygame.draw.circle(surf, color, (int(mx + (i - 1) * w * 0.045), int(my - bounce)), int(h * 0.016))
        elif speaking or self.mouth > 0.03:
            mw, mh = w * (0.11 + 0.03 * self.mouth), h * (0.022 + 0.17 * self.mouth)
            r = pygame.Rect(0, 0, int(mw), int(mh))
            r.center = (int(mx), int(my))
            pygame.draw.rect(surf, color, r, border_radius=int(min(r.w, r.h) * 0.5))
        elif mode in ("loading", "done"):
            r = pygame.Rect(0, 0, int(w * 0.07), int(h * 0.012))
            r.center = (int(mx), int(my))
            pygame.draw.rect(surf, color, r, border_radius=r.h // 2)
        else:   # 微笑
            rad, thick = w * 0.085, max(3, int(h * 0.008))   # 用一串圆点连成弧线（draw.arc 画粗线会有空洞）
            for i in range(41):
                a = math.pi * (0.20 + 0.60 * i / 40)
                pygame.draw.circle(surf, color, (int(mx + rad * math.cos(a)), int(my - h * 0.07 + rad * math.sin(a))), thick)

        self.captions(surf, ui, mode, speaking)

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
            rows.append(("正在醒来…", self.font, DIM))
        elif ui.get("confirm"):
            for line in self.wrap(ui["confirm"], self.font, width, 3):
                rows.append((line, self.font, WARN))
            rows.append(("说“可以”或“不要”", self.small, DIM))
        else:
            if ui.get("user"):
                rows.append((self.wrap("你：" + ui["user"], self.small, width, 1)[0], self.small, DIM))
            if ui.get("reply"):
                for line in self.wrap(ui["reply"].strip(), self.font, width, 2):
                    rows.append((line, self.font, TEXT))
            elif mode == "thinking" and ui.get("tool"):
                rows.append((self.wrap(ui["tool"], self.small, width, 1)[0], self.small, DIM))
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
    pw, pw_msg = None, ""          # pw 不是 None 表示密码框开着
    screen_off = grabbed = False
    while True:
        now = time.time()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT and not kiosk:
                ui["quit"] = True
            elif ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN) and now - started > 2:
                last_input = now
            elif ev.type == pygame.KEYDOWN:
                last_input = now
                if not kiosk:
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
        if kiosk:
            sleeping = ui.get("mode") == "sleeping" and not ui.get("quit")
            want_off = sleeping and pw is None and now - last_input > 8
            if want_off != screen_off:
                screen_power(not want_off)
                screen_off = want_off
            if sleeping != grabbed:   # 休眠时独占键盘鼠标；醒着时放开，方便切到 Bossa 打开的窗口
                pygame.event.set_grab(sleeping)
                pygame.event.set_keyboard_grab(sleeping)
                grabbed = sleeping
            ui["hint_until"] = last_input + 8 if now - started > 2 else 0
        face.draw(screen, ui)
        if pw is not None:
            face.password(screen, pw, pw_msg)
        pygame.display.flip()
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


def preview(path, size=(1280, 720)):
    """不开窗口，把几种状态各画一帧拼成一张图（开发时检查外观用）。"""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1, 1))

    class Fake:
        def __init__(self, level=None, hearing=False):
            self.level, self.hearing = level, hearing

        def mouth(self):
            return self.level

    scenes = [
        {"mode": "loading"},
        {"mode": "listening", "spk": Fake(), "mic": Fake()},
        {"mode": "listening", "spk": Fake(), "mic": Fake(hearing=True), "user": "现在几点了？"},
        {"mode": "thinking", "spk": Fake(), "mic": Fake(), "user": "帮我看一下硬盘还剩多少空间", "tool": "run_shell  df -h /"},
        {"mode": "thinking", "spk": Fake(0.8), "mic": Fake(), "user": "帮我看一下硬盘还剩多少空间",
         "reply": "硬盘一共四百六十八个G，现在还剩三百零四个G可以用。"},
        {"mode": "listening", "spk": Fake(), "mic": Fake(), "user": "在桌面新建一个文件夹叫测试",
         "confirm": "助理想执行命令：mkdir ~/Desktop/测试"},
    ]
    sheet = pygame.Surface((size[0] * 2, size[1] * 3))
    for i, ui in enumerate(scenes):
        face = Face(size)
        surf = pygame.Surface(size)
        for _ in range(40):   # 多画几帧让缓动走到位
            face.last = time.time() - 0.05
            face.next_blink = time.time() + 99
            face.draw(surf, ui)
        sheet.blit(surf, ((i % 2) * size[0], (i // 2) * size[1]))
    pygame.image.save(sheet, path)


if __name__ == "__main__":
    main()
