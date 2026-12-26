"""一键启动：检查并拉起日语语音引擎、翻译服务，然后启动同传服务并打开界面。"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "app")
VOICEVOX_EXE = os.path.join(ROOT, "voicevox", "windows-cpu", "run.exe")
OLLAMA_EXE = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
PORT = 8765


def port_open(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def http_ok(url, timeout=2):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_for(fn, seconds, label):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if fn():
            print(f"  ✓ {label} 就绪（{time.time() - t0:.1f}s）")
            return True
        time.sleep(0.6)
    print(f"  × {label} 未就绪（等待 {seconds}s 超时）")
    return False


def main():
    print("=" * 52)
    print(" 中日同传 启动中")
    print("=" * 52)

    # 1. 日语语音引擎
    if http_ok("http://127.0.0.1:50021/version"):
        print("  · VOICEVOX 已在运行")
    elif os.path.exists(VOICEVOX_EXE):
        print("  · 启动 VOICEVOX 日语语音引擎…")
        subprocess.Popen(
            [VOICEVOX_EXE, "--host", "127.0.0.1", "--port", "50021",
             "--cpu_num_threads", "8"],
            cwd=os.path.dirname(VOICEVOX_EXE),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        wait_for(lambda: http_ok("http://127.0.0.1:50021/version"), 40, "日语语音引擎")
    else:
        print("  ! 未找到 VOICEVOX，日语播报将不可用")

    # 2. 本地翻译服务（Ollama）
    if http_ok("http://127.0.0.1:11434/api/tags"):
        print("  · 翻译服务已在运行")
    elif os.path.exists(OLLAMA_EXE):
        print("  · 启动 Ollama 翻译服务…")
        subprocess.Popen([OLLAMA_EXE, "serve"],
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        wait_for(lambda: http_ok("http://127.0.0.1:11434/api/tags"), 40, "翻译服务")
    else:
        print("  ! 未找到 Ollama，翻译将不可用")

    # 3. 同传服务
    if port_open(PORT):
        print(f"  · 端口 {PORT} 已被占用，可能已在运行，直接打开界面")
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return

    print("  · 启动同传服务…")
    time.sleep(1.0)
    webbrowser.open(f"http://127.0.0.1:{PORT}")

    os.chdir(APP)
    subprocess.run(
        [sys.executable, os.path.join(APP, "main.py")],
        cwd=APP,
    )


if __name__ == "__main__":
    main()
