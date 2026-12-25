# 在 Kaggle 上启动 SGLang

原稿为 Kaggle 的 `zer0fire/notebookb0cebb066c`。下面每个 Python 代码块对应一个代码 Cell。默认使用 **Qwen/Qwen3-0.6B**、**Triton**、**30000** 端口和 **0.65** 静态显存比例。即使挂载两张 T4，也按原稿的单卡方式启动。

| 目的 | 执行顺序 | 成功标志 |
| --- | --- | --- |
| 首次启动 | 01 → 02 → 03 → 04 → 05 → 06 → 07 | 显示模型名称，并收到一条非空回复 |
| 同一会话再次提问 | 07 | 返回新回复，无需重装或重启 |
| 临时从电脑访问 | 先通过 07，再手动调用 08 | 显示临时公网 Base URL |
| 查看故障或停机 | 09 查看状态，10 手动停止 | 只处理这份 Notebook 启动的进程 |

**运行前**在 Kaggle 选择 GPU，首次安装及下载模型时开启 Internet。在 **Add-ons → Secrets** 新建或更新 `SGLANG_API_KEY`，授权当前 Notebook 读取。使用新的随机长密钥，避免复用曾显示在原稿输出中的值。建议在新会话中运行。

**Run All** 默认只启动本地服务并测试。第 08 和 10 步只定义函数。需要时单独运行对应的调用语句，避免下次全量运行时意外开启隧道或停止服务。

## Cell 01 · 确认 Python、GPU 和工具链

看到 GPU 名称和可用显存后再安装。保留当前内核的 Python 路径，安装和启动共用它。

```python
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PYTHON = sys.executable
print("Python", sys.version.split()[0], PYTHON)
if not shutil.which("nvidia-smi"):
    raise RuntimeError("请在 Kaggle Settings 中启用 NVIDIA GPU，再运行本单元。")
subprocess.run(["nvidia-smi"], check=True)
for name in ("nvcc", "c++", "cargo"):
    print(name, shutil.which(name) or "未找到")
```

## Cell 02 · 安装推理服务和客户端

按原稿输出固定 SGLang 1.0.1，避免每次安装都换版本。已装好时跳过安装。仅在构建报错明确提到缺少 Rust 或 Cargo 时，将 `INSTALL_RUST` 改为 `True` 后重跑。升级了内核已加载的依赖时，先重启内核，再从 01 开始。

```python
from importlib import metadata, util

INSTALL_RUST = False
if INSTALL_RUST and not shutil.which("cargo"):
    installer = subprocess.check_output(
        ["curl", "--proto", "=https", "--tlsv1.2", "-sSf", "https://sh.rustup.rs"]
    )
    subprocess.run(["sh", "-s", "--", "-y", "--profile", "minimal"],
                   input=installer, check=True)
os.environ["PATH"] = f"{Path.home()}/.cargo/bin:" + os.environ["PATH"]

try:
    installed = (metadata.version("sglang") == "1.0.1"
                 and int(metadata.version("openai").split(".")[0]) >= 1
                 and util.find_spec("requests") is not None)
except metadata.PackageNotFoundError:
    installed = False

if not installed:
    subprocess.run([PYTHON, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run([PYTHON, "-m", "uv", "pip", "install", "--python", PYTHON,
                    "--prerelease=allow", "sglang==1.0.1", "openai>=1", "requests"],
                   check=True)
else:
    print("依赖已就绪，跳过安装。")
```

## Cell 03 · 验证 CUDA，准备编译时的驱动库

在单独的 Python 进程里测试 GPU，避免 Notebook 内核长期占用显存。原稿直接覆盖系统的 `libcuda.so`，这里在临时目录建立链接，仅给 SGLang 子进程添加编译搜索路径。

```python
import ctypes

subprocess.run([PYTHON, "-c", """
import torch, sglang, openai, requests
print("SGLang", sglang.__version__, "| Torch", torch.__version__,
      "| CUDA", torch.version.cuda, "| OpenAI SDK", openai.__version__)
if not torch.cuda.is_available():
    raise RuntimeError("Torch 无法使用 CUDA，请检查 GPU、驱动和 Torch 版本。")
print("GPU 0", torch.cuda.get_device_name(0), "| 可见 GPU", torch.cuda.device_count())
print("FP16 测试", torch.ones(1, device="cuda", dtype=torch.float16).item())
"""], check=True)

cuda_driver = ctypes.CDLL("libcuda.so.1")
driver = next(Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libcuda.so." in line and Path(line.split()[-1]).is_file())
if "runtime" not in globals():
    runtime = Path(tempfile.mkdtemp(prefix="kaggle-sglang-", dir="/tmp"))
link = runtime / "libcuda.so"
if not link.exists():
    link.symlink_to(driver)
lib_path = os.pathsep.join(filter(None, [str(runtime), os.getenv("LIBRARY_PATH")]))
print("CUDA 驱动库", link.resolve())
```

## Cell 04 · 集中设置模型、端口和密钥

只在本机回环地址监听。模型也可以替换成 Kaggle 已挂载的本地权重目录。变更模型或密钥前，先用 10 停止旧服务。

```python
from kaggle_secrets import UserSecretsClient

if globals().get("server") is not None and server.poll() is None:
    raise RuntimeError("已有服务在运行。要变更配置，请先执行 10 的 stop_services()。")

MODEL = "Qwen/Qwen3-0.6B"
HOST, PORT = "127.0.0.1", 30000
BASE = f"http://{HOST}:{PORT}"
MEM_FRACTION = 0.65
TIMEOUT = 600
LOG = runtime / "sglang.log"
TUNNEL_LOG = runtime / "cloudflared.log"

try:
    api_key = UserSecretsClient().get_secret("SGLANG_API_KEY").strip()
except Exception:
    raise RuntimeError("请在 Add-ons → Secrets 配置并授权 SGLANG_API_KEY。") from None
if not api_key or not api_key.isascii() or any(c.isspace() for c in api_key):
    raise ValueError("请使用非空、无空白字符的 ASCII 随机密钥。")
print("模型", MODEL, "| 本地 Base URL", BASE + "/v1")
```

## Cell 05 · 在后台启动 SGLang

沿用原稿的 `python -m sglang.launch_server` 和独立进程组，T4 显式使用 FP16。密钥通过私有临时配置传入，避免出现在进程命令行。显示 PID 仅说明进程已创建，继续执行 06 确认服务可用。

```python
import json
import socket

def running(proc):
    return proc is not None and proc.poll() is None

if running(globals().get("server")):
    raise RuntimeError("当前服务已启动。请运行 06 检查，或用 10 停止后再重启。")
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((HOST, PORT))
    except OSError as exc:
        raise RuntimeError(f"端口 {PORT} 不可用，请检查旧服务或在 04 更换端口。") from exc

config = runtime / "auth.yaml"
config.write_text("api-key: " + json.dumps(api_key) + "\n", encoding="utf-8")
config.chmod(0o600)
cmd = [
    PYTHON, "-m", "sglang.launch_server", "--config", str(config),
    "--model-path", MODEL, "--host", HOST, "--port", str(PORT),
    "--attention-backend", "triton", "--dtype", "float16",
    "--mem-fraction-static", str(MEM_FRACTION),
]
tested_pid = None
with LOG.open("w") as log:
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, LIBRARY_PATH=lib_path),
                              start_new_session=True)
print("SGLang PID", server.pid, "| 日志", LOG)
```

## Cell 06 · 等待服务就绪并查询模型

使用同一把密钥访问 `/health` 和 `/v1/models`。只重试连接失败、超时或服务预热中的 503，鉴权失败和进程退出会立即报错。超时后可先用 09 看日志，若仍在下载模型，重跑本单元即可。

```python
import requests

local = requests.Session()
local.trust_env = False
headers = {"Authorization": f"Bearer {api_key}"}

def check_local():
    for route in ("/health", "/v1/models"):
        resp = local.get(BASE + route, headers=headers, timeout=5, allow_redirects=False)
        if resp.status_code == 503:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"{route} 返回 HTTP {resp.status_code}，请检查 04 和 09。")
    ids = [item["id"] for item in resp.json()["data"]]
    if MODEL not in ids:
        raise RuntimeError(f"预期模型 {MODEL}，实际为 {ids}，请检查端口。")
    return ids

deadline = time.monotonic() + TIMEOUT
while time.monotonic() < deadline:
    if not running(server):
        config.unlink(missing_ok=True)
        raise RuntimeError(f"SGLang 已退出，退出码 {server.returncode}。请运行 09。")
    try:
        models = check_local()
    except (requests.ConnectionError, requests.Timeout):
        models = None
    if models:
        config.unlink(missing_ok=True)
        print("\n服务已就绪，模型", models)
        break
    print(".", end="", flush=True)
    time.sleep(3)
else:
    raise TimeoutError("启动超时。请运行 09，暂勿开启公网隧道。")
```

## Cell 07 · 用 OpenAI SDK 发送一次本地对话

请求发给当前 Kaggle 会话中的 SGLang。这里使用一个简短的 SQL 血缘问题，可以直接替换 `prompt`。

```python
from openai import OpenAI

tested_pid = None
if not running(server) or not check_local():
    raise RuntimeError("服务尚未就绪，请先运行 06。")
prompt = "用一句中文解释 SELECT price * qty AS amount FROM orders 中 amount 的来源。"
with OpenAI(base_url=BASE + "/v1", api_key=api_key, timeout=90, max_retries=0) as client:
    answer = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        max_tokens=128, temperature=0, stream=False,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
text = (answer.choices[0].message.content or "").strip()
if not text:
    raise RuntimeError("接口返回了空内容，请检查 09 中的日志。")
tested_pid = server.pid
print(text)
```

## Cell 08 · 可选，临时开放 Cloudflare Tunnel

只在需要从电脑联调时取消最后一行注释。此操作会将本地服务暴露到公网，使用新生成的长密钥，避免发送真实业务数据。代码先核实 07 成功、接口会拒绝匿名请求，再按需下载一次 `cloudflared`。临时 URL 仅供测试，客户端用 `stream=False`，用完在 10 关闭。

```python
import re
import urllib.request

def open_tunnel():
    global tunnel
    if not running(server) or tested_pid != server.pid or not check_local():
        raise RuntimeError("请先通过 06 和 07 的本地检查。")
    if len(api_key) < 32:
        raise ValueError("公网联调请先配置至少 32 个字符的随机密钥，再重启服务。")
    if running(globals().get("tunnel")):
        raise RuntimeError("隧道已运行，请先用 10 关闭旧隧道。")
    anonymous = local.get(BASE + "/v1/models", timeout=5, allow_redirects=False)
    if anonymous.status_code not in (401, 403):
        raise RuntimeError("未确认匿名访问被拒绝，已取消公网开放。")

    binary = Path(shutil.which("cloudflared") or runtime / "cloudflared")
    if not binary.exists():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        part = binary.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=90) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        part.chmod(0o700)
        part.replace(binary)

    with TUNNEL_LOG.open("w") as log:
        tunnel = subprocess.Popen([str(binary), "tunnel", "--url", BASE],
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(60):
            if not running(tunnel) or not running(server):
                raise RuntimeError("隧道或服务已退出，请运行 09。")
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com\b",
                              TUNNEL_LOG.read_text(errors="replace"))
            if match:
                print("临时 Base URL", match.group() + "/v1")
                print("模型查询地址", match.group() + "/v1/models")
                return
            time.sleep(1)
        raise TimeoutError("未获取临时地址，请运行 09。")
    except BaseException:
        if running(tunnel):
            tunnel.terminate()
        raise

# open_tunnel()
```

## Cell 09 · 可选，检查进程及最近日志

启动失败时可从 05 直接跳到这里。只显示当前进程的 PID、状态和最近日志，隐藏密钥及临时域名。不要公开原始日志、进程完整命令行或旧 Notebook 的输出。

```python
import re
from collections import deque

def diagnose(name, proc, path):
    if proc is None:
        return
    status = "运行中" if running(proc) else f"已退出，退出码 {proc.returncode}"
    print(name, proc.pid, status)
    if path.exists():
        with path.open(errors="replace") as f:
            tail = "".join(deque(f, maxlen=25))
        tail = tail.replace(api_key, "[密钥已隐藏]")
        tail = re.sub(r"https://[a-z0-9-]+\.trycloudflare\.com", "[临时地址]", tail)
        print(tail)

diagnose("SGLang", globals().get("server"), LOG)
diagnose("Cloudflare", globals().get("tunnel"), TUNNEL_LOG)
```

## Cell 10 · 可选，停止隧道或释放 GPU

需要时取消其中一行的注释。默认只定义函数。停止服务后，同一会话从 04 重新开始。

```python
import signal

def stop_process(proc):
    if not running(proc):
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    except ProcessLookupError:
        pass

def stop_services(only_tunnel=False):
    stop_process(globals().get("tunnel"))
    if not only_tunnel:
        stop_process(globals().get("server"))
        (runtime / "auth.yaml").unlink(missing_ok=True)
    print("已关闭隧道" if only_tunnel else "已停止本 Notebook 的隧道和推理服务")

# stop_services(only_tunnel=True)
# stop_services()
```

## 快速排查

| 现象 | 下一步 |
| --- | --- |
| 找不到 `sglang` | 重跑 02、03，核对安装目标和启动时的 `PYTHON` 路径。 |
| `Ninja build failed` | 用 09 找第一条编译错误。若为 `cannot find -lcuda`，复查 03 的驱动库和 05 的 `LIBRARY_PATH`。若缺编译器或 CUDA 版本不匹配，检查 01、03。 |
| 本地连接被拒绝 | 先用 09 确认进程是否已退出。若在下载权重或预热，继续运行 06。 |
| 收到 401 或 403 | 确认服务端、客户端使用同一份 Secret。修改后运行 10 停止服务，再由 04 重启。 |
| 隧道返回 502 | 先通过 06、07，再检查 09 的隧道日志和当前临时域名。只有本地服务正常时才重开隧道。 |
| `Text file busy` | 不要覆盖正在运行的二进制。08 优先复用它，重开隧道前先执行 10 的仅关闭隧道选项。 |

**环境说明**　原稿输出显示 Torch 2.15.0+cu132 和 SGLang 1.0.1。这里沿用原稿的安装来源，实际 CUDA 驱动、编译工具及预编译内核能否配合使用，以 03、06、07 的运行结果为准。

**原稿对应关系**　原第 1 个 Cell 拆到 01–03 和 08，原第 2 个拆到 04–05。原第 3 个重复下载合并到 08。原第 4 个折叠的 OpenAI 示例在 07 用项目示例重写。原第 5 个进程检查改为 09，第 6 个模型查询移到 06，第 7 个健康检查和隧道分别放在 06、08。10 是新增的清理操作。
