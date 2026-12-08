"""遍历目录,产出待分类的文件列表,并识别代码项目根目录。"""

import fnmatch
import json
import os
from pathlib import Path

from steward.paths import IGNORE_FILE_PATH


# 只读这几个自描述文件，不递归进代码目录——cowork 分析代码项目时验证过，这是真正
# 有信息量的信号来源（项目名字/README 本身就是自然语言描述），比随机抽几个源码文件
# 有效得多（一个 utils/format.ts 单独拿出来看不出整个项目是干什么的）。
PROJECT_README_NAMES = ["README.md", "readme.md", "README.txt", "CLAUDE.md"]


def read_project_summary(project_root, max_len=3000):
    """读一个项目根目录下的自描述内容，拼成一段文字，供后续分类判断用。"""
    project_root = Path(project_root)
    parts = []

    for name in PROJECT_README_NAMES:
        p = project_root / name
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
                parts.append(f"[{name}]\n{text[:max_len]}")
            except OSError:
                pass

    package_json = project_root / "package.json"
    if package_json.is_file():
        try:
            data = json.loads(package_json.read_text(encoding="utf-8", errors="ignore"))
            info = {k: data.get(k) for k in ("name", "description") if data.get(k)}
            if info:
                parts.append(f"[package.json]\n{json.dumps(info, ensure_ascii=False)}")
        except (OSError, json.JSONDecodeError):
            pass

    pyproject = project_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            parts.append(f"[pyproject.toml]\n{pyproject.read_text(encoding='utf-8', errors='ignore')[:1000]}")
        except OSError:
            pass

    return "\n\n".join(parts)


# 出现任意一个,就判定这层目录是一个代码项目的根——这些是各语言/平台生态里近乎
# 通用的项目标记文件,不需要理解内容,是可计算、无歧义的信号，不是猜出来的。
PROJECT_MARKER_NAMES = {
    ".git", "package.json", "pyproject.toml", "setup.py", "requirements.txt",
    "Cargo.toml", "go.mod", "pom.xml", "build.gradle", "oh-package.json5",
}

# 依赖/构建产物/系统缓存目录（大小写不敏感匹配）：内部动辄成千上万个第三方或机器运行文件，
# 不是用户自己的文档内容，扫描时直接跳过不钻入（真实撞过的坑：Downloads 里的客户端导出 logs/
# 目录一口气贡献了 2 万多段运行日志碎片）。
DEPENDENCY_DIR_NAMES = {
    "node_modules", "venv", "dist", "build", "oh_modules",
    "__pycache__", "target", "Pods", "DerivedData",
    "__MACOSX", "Cache", "Caches", "Logs", "coverage",
    "vendor", "site-packages",
}
_IGNORED_DIR_NAMES_LOWER = {name.lower() for name in DEPENDENCY_DIR_NAMES}

# macOS 应用包/图库包/工程容器目录后缀：在文件系统底层它们是目录，内部塞满几千个 .plist/.json，
# 但对用户来说是单个整体包，绝不该钻进去逐文件建索引。
MACOS_BUNDLE_SUFFIXES = (
    ".app", ".framework", ".xcodeproj", ".xcworkspace",
    ".photoslibrary", ".musiclibrary", ".vmwarevm", ".bundle", ".pkg", ".kext",
)

# 跨生态通用的依赖锁文件与系统缩略图垃圾，不包含个人知识内容。
IGNORED_FILE_NAMES_LOWER = {
    "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb",
    "cargo.lock", "composer.lock", "poetry.lock", "gemfile.lock", "pipfile.lock",
    "thumbs.db", "desktop.ini",
}

# 压缩混淆后的前端构建产物与 sourcemap，不是人类可读文档。
IGNORED_FILE_SUFFIXES = (".min.js", ".min.css", ".map")


def _is_builtin_ignored_dir(dirname: str) -> bool:
    """判断单个目录名是否命中跨用户通用的内置忽略规则（隐藏目录/缓存依赖/macOS 包容器）。"""
    if dirname.startswith("."):
        return True
    low = dirname.lower()
    if low in _IGNORED_DIR_NAMES_LOWER:
        return True
    return low.endswith(MACOS_BUNDLE_SUFFIXES)


def _is_builtin_ignored_file(filename: str) -> bool:
    """判断单个文件名是否命中跨用户通用的内置忽略规则（隐藏文件/锁文件/压缩构建产物）。"""
    if filename.startswith("."):
        return True
    low = filename.lower()
    if low in IGNORED_FILE_NAMES_LOWER:
        return True
    return low.endswith(IGNORED_FILE_SUFFIXES)


def _parse_ignore_lines(lines):
    """把忽略文件里的非空、非注释行整理成规则列表。"""
    entries = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def list_ignore_entries(ignore_file=IGNORE_FILE_PATH):
    """读取产品级全局忽略配置里的有效规则列表（保持原顺序）。"""
    path = Path(ignore_file).expanduser()
    if not path.is_file():
        return []
    return _parse_ignore_lines(path.read_text(encoding="utf-8", errors="ignore").splitlines())


def _normalize_ignore_input(raw_pattern: str) -> str:
    """规范化用户通过 CLI 传入的忽略规则：
    - 如果像具体路径（~ 开头、/ 开头、或磁盘上确实存在的路径），统一解析为 ~/相对路径（在主目录内）
      或绝对路径，避免不同终端工作目录下写相对路径失效；
    - 否则视为名称或通配符模式（如 `Codex/`、`session-export-*`、`*-manifest.json`），原样保留。
    """
    text = raw_pattern.strip()
    if not text:
        raise ValueError("忽略规则不能为空")

    has_glob = any(ch in text for ch in ("*", "?", "["))
    if not has_glob and (text.startswith("~") or text.startswith("/") or Path(text).exists()):
        resolved = Path(text).expanduser().resolve()
        home = Path.home().resolve()
        try:
            rel_home = resolved.relative_to(home)
            return f"~/{rel_home.as_posix()}"
        except ValueError:
            return str(resolved)
    return text


def add_ignore_entry(pattern: str, ignore_file=IGNORE_FILE_PATH):
    """往全局忽略文件追加一条规则（去重），返回 (规范化后的规则, 是否新写入)。"""
    normalized = _normalize_ignore_input(pattern)
    path = Path(ignore_file).expanduser()
    existing = list_ignore_entries(path)
    if normalized in existing:
        return normalized, False

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        header = (
            "# Steward 全局忽略规则（一行一条，# 开头为注释）\n"
            "# 支持绝对/主目录路径（如 ~/Documents/Codex）、目录名（如 claude-suspended2/）或通配符（如 session-export-*）\n"
        )
        path.write_text(header + normalized + "\n", encoding="utf-8")
    else:
        content = path.read_text(encoding="utf-8", errors="ignore")
        prefix = "" if (not content or content.endswith("\n")) else "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(prefix + normalized + "\n")
    return normalized, True


def remove_ignore_entry(pattern: str, ignore_file=IGNORE_FILE_PATH):
    """从全局忽略文件移除匹配的规则（兼容传原串或规范化路径），返回移除条数。"""
    path = Path(ignore_file).expanduser()
    if not path.is_file():
        return 0

    candidates = {pattern.strip()}
    try:
        candidates.add(_normalize_ignore_input(pattern))
    except ValueError:
        pass

    original_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    kept_lines = []
    removed = 0
    for line in original_lines:
        if line.strip() in candidates:
            removed += 1
        else:
            kept_lines.append(line)

    if removed:
        text = "\n".join(kept_lines)
        if text:
            text += "\n"
        path.write_text(text, encoding="utf-8")
    return removed


def load_ignore_rules(root_dir=None, ignore_file=IGNORE_FILE_PATH):
    """加载生效的忽略规则：全局 ignore.txt + 可选的被扫描目录根下 .stewardignore。"""
    raw_entries = list(list_ignore_entries(ignore_file))
    if root_dir is not None:
        local_ignore = Path(root_dir).expanduser().resolve() / ".stewardignore"
        if local_ignore.is_file():
            raw_entries.extend(
                _parse_ignore_lines(local_ignore.read_text(encoding="utf-8", errors="ignore").splitlines())
            )

    compiled = []
    for entry in raw_entries:
        dir_only = entry.endswith("/")
        body = entry.rstrip("/")
        if not body:
            continue
        if body.startswith("~") or body.startswith("/"):
            abs_str = str(Path(body).expanduser().resolve())
            compiled.append(("abs", abs_str.lower(), dir_only))
        elif "/" in body:
            compiled.append(("rel", body.lower(), dir_only))
        else:
            compiled.append(("name", body.lower(), dir_only))
    return compiled


def is_path_ignored(path: Path, is_dir: bool, ignore_rules, root_resolved: Path = None) -> bool:
    """判断给定路径是否命中用户配置的忽略规则。"""
    if not ignore_rules:
        return False

    resolved = path.resolve()
    res_lower = resolved.as_posix().lower()
    name_lower = resolved.name.lower()

    rel_to_root = None
    if root_resolved is not None:
        try:
            rel_to_root = resolved.relative_to(root_resolved).as_posix().lower()
        except ValueError:
            rel_to_root = None

    rel_to_home = None
    try:
        rel_to_home = resolved.relative_to(Path.home().resolve()).as_posix().lower()
    except ValueError:
        rel_to_home = None

    for kind, pattern, dir_only in ignore_rules:
        if dir_only and not is_dir:
            continue
        if kind == "abs":
            if res_lower == pattern or res_lower.startswith(pattern + "/"):
                return True
        elif kind == "rel":
            for rel in (rel_to_root, rel_to_home):
                if rel and (
                    rel == pattern
                    or rel.startswith(pattern + "/")
                    or fnmatch.fnmatchcase(rel, pattern)
                ):
                    return True
        else:
            if fnmatch.fnmatchcase(name_lower, pattern):
                return True
    return False


def find_project_roots(root_dir, ignore_file=IGNORE_FILE_PATH):
    """从上往下找代码项目根目录：一层目录里出现了项目标记文件，就判定为项目根，
    不再往它内部递归找"更深一层的项目"（比如一个 git 仓库里的子模块，不单独当新项目）。
    没有标记的目录，继续往子目录找，直到找到标记或者走到依赖/忽略目录为止。
    """
    root = Path(root_dir).expanduser().resolve()
    ignore_rules = load_ignore_rules(root, ignore_file=ignore_file)
    project_roots = []

    def _walk(current: Path):
        try:
            entries = list(os.scandir(current))
        except (PermissionError, FileNotFoundError):
            return

        names = {e.name for e in entries}
        if names & PROJECT_MARKER_NAMES:
            project_roots.append(current)
            return  # 找到项目根就不再往下钻，项目内部不再被当成普通文件/更深的项目

        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if _is_builtin_ignored_dir(entry.name):
                continue
            child_path = Path(entry.path)
            if is_path_ignored(child_path, True, ignore_rules, root_resolved=root):
                continue
            _walk(child_path)

    _walk(root)
    return project_roots


def iter_files(root_dir, skip_dirs=None, ignore_file=IGNORE_FILE_PATH):
    """遍历 root_dir 下所有待处理文件，自动应用内置垃圾目录/文件过滤与全局忽略规则。

    skip_dirs：额外要跳过的目录（绝对路径的集合），用于把已经识别成"项目"的
    子树排除在外——项目内部文件不再走逐文件文档分类这条路，改成整体归为一个项目。
    """
    root = Path(root_dir).expanduser()
    root_resolved = root.resolve()
    skip_dirs = {Path(p).resolve() for p in (skip_dirs or [])}
    ignore_rules = load_ignore_rules(root_resolved, ignore_file=ignore_file)

    for dirpath, dirnames, filenames in os.walk(root):
        # 对 dirnames 做原地修改（dirnames[:] = ...），os.walk 就不会往被跳过的目录里钻。
        kept_dirs = []
        for d in dirnames:
            if _is_builtin_ignored_dir(d):
                continue
            child = Path(dirpath) / d
            if child.resolve() in skip_dirs:
                continue
            if is_path_ignored(child, True, ignore_rules, root_resolved=root_resolved):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for filename in filenames:
            if _is_builtin_ignored_file(filename):
                continue
            file_path = Path(dirpath) / filename
            if is_path_ignored(file_path, False, ignore_rules, root_resolved=root_resolved):
                continue
            yield file_path
