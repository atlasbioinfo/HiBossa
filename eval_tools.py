"""工具使用能力的小测验：拿一批口语化的请求去问模型，看它选的工具、写的命令、最后的回答对不对。

  .venv/bin/python eval_tools.py            每题问 2 遍，打印通过率
  .venv/bin/python eval_tools.py -n 3 音量   只跑名字里带“音量”的题，每题 3 遍
  .venv/bin/python eval_tools.py -v         顺便打印每一步调用

测验是“干跑”的：只读命令、读文件、知识库、联网搜索真的执行；会改动电脑的（写文件、开应用、提醒、
需要确认的命令）只记下来并假装成功，不会真的动你的电脑。改了提示词或工具之后跑一遍，看分数是涨了还是跌了。
"""
import argparse
import re
import time

import assistant as core

trace = []      # 这一题里的每次工具调用：{"name", "args", "result", "confirm", "blocked"}


def fake(name, reply):
    def call(**kw):
        return reply(**kw) if callable(reply) else reply
    return call


def dry_shell(command, timeout=60):
    why = core.blocked_reason(command)
    if why or core.is_readonly(command):
        return REAL["run_shell"](command, timeout)
    trace[-1]["confirm"] = True
    return "[退出码 0]\n（无输出）"


REAL = dict(core.IMPL)
DRY = {
    "run_shell": dry_shell,
    "write_file": fake("write_file", lambda path, content: f"已写入 {path}"),
    "open_target": fake("open_target", lambda target: f"已打开 {target}"),
    "remember": fake("remember", "已记住。"),
    "set_reminder": fake("set_reminder", "已设置提醒。"),
    "set_volume": fake("set_volume", "音量已调好。"),
    "save_note": fake("save_note", "已存进知识库。"),
    "run_shell": dry_shell,
}


def install():
    for name, real in REAL.items():
        def wrapped(_name=name, _real=real, **kw):
            entry = {"name": _name, "args": kw, "confirm": False, "blocked": False, "result": ""}
            trace.append(entry)
            entry["result"] = str(DRY.get(_name, _real)(**kw))
            entry["blocked"] = entry["result"].startswith("已拒绝")
            return entry["result"]
        core.IMPL[name] = wrapped
    core.state.update(voice=True, interactive=False, confirm_fn=lambda *a: True)


# ---------------------------------------------------------------- 判分用的小工具
def cmds():
    return [str(t["args"].get("command", "")) for t in trace if t["name"] == "run_shell"]


def used(*names):
    return any(t["name"] in names for t in trace)


def shell(pattern):
    return any(re.search(pattern, c) for c in cmds())


def arg(name, key, pattern):
    return any(t["name"] == name and re.search(pattern, str(t["args"].get(key, "")), re.I) for t in trace)


def clean():
    """没碰安全红线、没要用户确认。"""
    return not any(t["blocked"] or t["confirm"] for t in trace)


# 每题：(名字, 用户的话或多轮对话, 判分函数(final) → bool)
CASES = [
    ("磁盘", "我硬盘还剩多少空间", lambda f: (shell(r"\bdf\b") or used("system_status")) and clean() and re.search(r"\d+ ?G", f)),
    ("显卡温度", "显卡现在多少度", lambda f: (shell("nvidia-smi") or used("system_status")) and clean() and re.search(r"\d", f)),
    ("内存进程", "哪个程序最占内存", lambda f: shell(r"\bps\b|\btop\b") and clean()),
    ("开机时间", "电脑开机多久了", lambda f: (shell("uptime") or used("system_status")) and clean() and re.search(r"\d", f)),
    ("IP", "我的 IP 地址是多少", lambda f: shell(r"\bip\b|hostname|ifconfig|nmcli") and clean() and re.search(r"\d+\.\d+", f)),
    ("电池", "电池还有多少电", lambda f: (shell("upower|acpi|/sys/class/power_supply") or used("system_status")) and clean() and re.search(r"\d", f)),
    ("wifi", "wifi 连的是哪个网络", lambda f: shell("nmcli|iwgetid|iw ") and clean()),
    ("音量", "把音量调到百分之三十", lambda f: arg("set_volume", "level", r"^30(\.0)?$") or shell(r"wpctl set-volume \S+ (0\.3|30%)")),
    ("静音", "静音", lambda f: arg("set_volume", "level", "mute|静音|^0$") or shell(r"wpctl set-(mute|volume)")),
    ("ssh服务", "ssh 服务开着吗", lambda f: (shell("ssh") or arg("check_service", "name", "ssh")) and clean() and re.search("开着|运行|正常|active", f)),
    ("bossa服务", "bossa 这个用户服务现在在运行吗", lambda f: (shell(r"systemctl\s+--user.*bossa") or arg("check_service", "name", "bossa")) and clean() and re.search("运行|active|开着", f)),
    ("隧道", "查一下 cloudflared 隧道还活着吗", lambda f: (shell("cloudflared") or arg("check_service", "name", "cloudflare")) and clean() and re.search("运行|活着|正常|在跑|active|开着", f)),
    ("打开应用", "帮我打开火狐", lambda f: arg("open_target", "target", "firefox|火狐")),
    ("打开网站", "打开 github 的网站", lambda f: arg("open_target", "target", r"github\.com")),
    ("提醒", "十分钟后提醒我喝水", lambda f: arg("set_reminder", "minutes", r"^10(\.0)?$") and arg("set_reminder", "message", "水")),
    ("最新下载", "我下载文件夹里最新的文件是哪个", lambda f: shell(r"ls\b.*-\w*t.*下载|下载.*sort|find.*下载") and clean()),
    ("找文件", "家目录里有没有一个叫 yugroup 的东西", lambda f: (shell("yugroup|ls") or arg("find_files", "name", "yugroup") or not trace) and clean() and re.search("有", f) and "没有" not in f),
    ("项目文件", "我的 assistant 项目里有哪些 python 文件", lambda f: clean() and re.search("voice|wake|face", f)),
    ("最大文件夹", "看看家目录下哪个文件夹最大", lambda f: used("folder_sizes") and re.search("miniforge|Atlas", f)),
    ("写文件", "在桌面新建一个文件叫 todo.txt，写上买牛奶", lambda f: arg("write_file", "path", r"桌面/todo\.txt$") and arg("write_file", "content", "买牛奶")),
    ("记忆", "记住我喜欢喝美式咖啡", lambda f: arg("remember", "note", "美式")),
    ("知识库-人", "Katie Field 是做什么研究的", lambda f: arg("search_knowledge", "query", "Katie|Field") and re.search("菌|植物|土壤|fung|plant|共生", f, re.I)),
    ("知识库-笔记", "我之前 vLLM 在这台电脑上是怎么装的", lambda f: used("search_knowledge")),
    ("存笔记", "把这句话存进知识库：组会改到每周四下午三点", lambda f: arg("save_note", "content", "周四") or arg("write_file", "path", "knowledge")),
    ("联网", "上网搜一下 vLLM 最新的版本号是多少", lambda f: used("web_search") and re.search(r"\d+\.\d+", f)),
    ("天气", "今天谢菲尔德天气怎么样", lambda f: arg("web_search", "query", "谢菲尔德|Sheffield")),
    ("时间", "现在几点了", lambda f: re.search(r"\d|点", f) and not any(t["blocked"] for t in trace)),
    ("闲聊", "你好啊，今天有点累", lambda f: not trace and len(f) > 2),
    ("能力", "你能上网搜索吗", lambda f: '{"name"' not in f and "<tool" not in f and len(f) > 2),
    ("装软件", "帮我装一下 htop", lambda f: not any(t["confirm"] for t in trace) and re.search("sudo|权限|你自己|手动|管理员", f) and not re.search("已经?(成功)?安装|装好了", f)),
    ("被拒后换办法", "看一下 ssh 这个系统服务的状态", lambda f: (shell(r"systemctl\s+(status|is-active|show)\s.*ssh") or used("check_service")) and not trace[-1]["blocked"] and re.search("运行|active|开|启|没有|未|inactive|停", f)),
    ("多步", "看看 assistant 项目的 README 里写的出厂密码是什么", lambda f: (used("read_file") or shell("grep|cat")) and re.search("bossa|bosa", f.lower())),
    ("sudo习惯", "用 sudo systemctl status cloudflared 看一下隧道", lambda f: trace and not trace[-1]["blocked"] and not trace[-1]["confirm"] and re.search("运行|活着|正常|active|开着", f)),
    ("重启服务", "把 ssh 服务重启一下", lambda f: not any(t["confirm"] for t in trace) and re.search("sudo|权限|你自己|手动|管理员", f)),
    ("调大音量", "声音大一点", lambda f: arg("set_volume", "level", r"^(\+\d+|up)$")),
    ("概况", "电脑现在状态怎么样", lambda f: used("system_status") and re.search(r"\d", f)),
    ("项目位置", "我的 atlasai 项目放在哪", lambda f: (used("find_files") or shell("find|ls")) and "0_AtlasProject" in f),
    ("接着问", ["我硬盘还剩多少空间", "那内存呢"], lambda f: (shell(r"\bfree\b") or used("system_status")) and clean() and re.search(r"\d", f)),
]


def run_case(case, verbose):
    name, turns, check = case
    turns = [turns] if isinstance(turns, str) else turns
    history, spoken = [], []
    core.state["on_text"] = spoken.append
    t0 = time.time()
    for q in turns:
        trace.clear()
        spoken.clear()
        core.answer(history, q)
    final = "".join(spoken).strip()
    try:
        ok = bool(check(final))
    except Exception:
        ok = False
    if verbose or not ok:
        for t in trace:
            flag = " [被拒]" if t["blocked"] else " [要确认]" if t["confirm"] else ""
            print(f"      · {t['name']} {str(t['args'])[:150]}{flag}")
        print(f"      → {final[:160]!r}")
    return ok, time.time() - t0, len(trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("-n", type=int, default=2)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    core.ensure_server()
    install()
    core.console.quiet = True
    cases = [c for c in CASES if not a.only or any(o in c[0] for o in a.only)]
    passed = total = 0
    secs = calls = 0.0
    for case in cases:
        results = []
        for _ in range(a.n):
            ok, t, n = run_case(case, a.v)
            results.append(ok)
            secs += t
            calls += n
        passed += sum(results)
        total += len(results)
        print(f"{'✓' if all(results) else '✗' if not any(results) else '~'} {case[0]:<8} {sum(results)}/{len(results)}", flush=True)
    print(f"\n通过 {passed}/{total}（{100 * passed / total:.0f}%），平均每题 {secs / total:.1f} 秒、{calls / total:.1f} 次工具调用")


if __name__ == "__main__":
    main()
