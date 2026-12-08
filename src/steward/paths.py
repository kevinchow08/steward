"""steward 运行时数据的统一存放位置。

以前这些路径散落在各个模块里，而且大多是 `Path(__file__).parents[N] / "某个目录"`
这种"假设自己正在源码仓库里跑"的写法——一旦 pip 装到 site-packages 下，
这些相对路径全部指向不存在的地方。现在统一收敛到这里，全部是"跟安装位置
无关的绝对路径"：

- 数据库、模型权重、输出报告，都放在 macOS 规范的用户数据目录下
  （~/Library/Application Support/Steward/），跟 index/tag 一直在用的
  数据库路径保持一致，steward 所有运行时数据集中在一处。
- 模型权重体积大（几个 GB）、不随代码版本变，独立分发、放进 MODELS_DIR，
  不打进 wheel（PyPI 有单文件大小限制，而且每次改代码不该让用户重下几 GB）。
"""

from pathlib import Path

APP_DATA_DIR = Path.home() / "Library" / "Application Support" / "Steward"

DEFAULT_DB_PATH = APP_DATA_DIR / "steward.db"
MODELS_DIR = APP_DATA_DIR / "models"
OUTPUT_DIR = APP_DATA_DIR / "output"

# refresh 命令（数据库管理目录的自动增量刷新）用到的几个状态文件，理由见
# refresh.py 模块开头的说明：
# - REFRESH_LOCK_PATH：重叠保护用的 PID 锁文件，只在一次 refresh 运行期间存在。
# - REFRESH_LOG_PATH：每次 refresh 运行结果的追加日志——launchd 触发的任务
#   没有终端可看，这是唯一能事后查"跑没跑、跑成什么样"的地方。
# - REFRESH_LAST_RUN_PATH：记录上一次真正开始跑的时间，配合 WatchPaths
#   触发时的节流判断（避免用户高强度改文件时被连续拉起来跑好几次）。
REFRESH_LOCK_PATH = APP_DATA_DIR / "refresh.lock"
REFRESH_LOG_PATH = APP_DATA_DIR / "refresh.log"
REFRESH_LAST_RUN_PATH = APP_DATA_DIR / "refresh_last_run"

# CLI 执行 steward search 时追加写的查询日志（离线跑评测脚本时不写入，避免刷屏污染）。
SEARCH_LOG_PATH = APP_DATA_DIR / "search.log"

# 产品级全局忽略规则文件（类似 Spotlight 的隐私排除列表，对所有受管目录生效）。
# 一行一条规则，支持目录路径、目录名或通配符，# 开头为注释；可通过 `steward ignore` 命令维护。
IGNORE_FILE_PATH = APP_DATA_DIR / "ignore.txt"


def ensure_model_downloaded(local_dir, modelscope_id):
    """确保 local_dir 下有一份可加载的模型；没有就从 ModelScope 下载。

    为什么用 ModelScope 不用 HuggingFace：这个项目主要在国内网络环境下用，
    直连 HF Hub 经常慢/连不上；ModelScope（魔搭，阿里的模型社区）上
    bge-m3 / bge-reranker-v2-m3 都有官方镜像，国内下载快。

    "有没有"的判断标准是 local_dir 下有没有 config.json（模型目录的标志
    文件），不是"目录是不是非空"——避免一个下了一半、内容不完整的目录被
    当成"已经有了"。

    下载进度：snapshot_download 自带 tqdm 进度条，直接打在终端上，这里不用
    另外处理。下载是一次性的，下完缓存在 local_dir，之后不再下。
    """
    local_dir = Path(local_dir)
    if (local_dir / "config.json").exists():
        return

    print(
        f"本地没有 {local_dir.name} 模型，从 ModelScope 下载（一次性，"
        f"几个 GB，下完缓存在本地不再重复下）...",
        flush=True,
    )
    local_dir.mkdir(parents=True, exist_ok=True)
    from modelscope import snapshot_download

    snapshot_download(modelscope_id, local_dir=str(local_dir))
