"""Publish a reviewed, tested source snapshot from the separate URP working folder."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
APP = "multiview-v2/"
DETECTORS = {"yolo_detect.py", "YOLO26s检测评估_20261227/run_yolo26s.py"}
PATTERNS = ("main.py", "ground_*.py", "app/*.py", "tests/test_*.py",
            "resources/styles/*.qss", "resources/reid/LICENSE",
            "requirements.txt", "camera_thresholds/profiles.json")
STATIC = {".gitignore", ".gitattributes", "README.md", "tools/sync_urp.py",
          "docs/UPDATING.md", "docs/EXPERIMENTS.md", "requirements-video.txt",
          APP+"config.yaml", APP+"datasets.yaml", APP+"video_only.py",
          APP+"resources/reid/README.md"}
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_)[\w-]{16,}"
    r"|(?:sk-|AKIA)[A-Za-z0-9_-]{16,}|https?://[^/\s]+:[^/\s]+@"
    r"""|(?:password|api_key|access_token|secret)\s*[:=]\s*["'][^"'\s]{8,}["']"""
    r"|(?<![A-Za-z])[a-z]:[/\\](?:users|anaconda\d?|小urp)[/\\]|/(?:home|Users)/[^/\s]+/",
    re.I)


def stop(reason):
    raise SystemExit(reason)


def git(*args, capture=True):
    result = subprocess.run(["git", *args], cwd=ROOT, check=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.decode("utf-8").strip() if capture else ""


def managed(path):
    if path in DETECTORS:
        return True
    if not path.startswith(APP):
        return False
    rel = Path(path[len(APP):])
    return any(len(rel.parts) == len(Path(p).parts) and rel.match(p) for p in PATTERNS)


def check_file(name, data):
    if not (managed(name) or name in STATIC):
        stop("未批准的发布路径 " + name)
    if not re.fullmatch(r"[\w./-]+", name) or ".." in Path(name).parts:
        stop("请检查文件名 " + name)
    if len(data) > 1024*1024 or b"\0" in data:
        stop("拒绝二进制或超过 1 MiB 的文件 " + name)
    for line, text in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if SECRET.search(text):
            stop(f"请先检查疑似本机路径或凭据 {name} 第 {line} 行")


def read_file(base, path):
    item = base / path
    if item.is_symlink() or not item.resolve().is_relative_to(base) or not item.is_file():
        stop("只接受项目内的普通文件 " + path)
    data = item.read_bytes().replace(b"\r\n", b"\n")
    if path.endswith(".py") and data.endswith(b"\n\n"):
        data = data.rstrip(b"\n") + b"\n"
    check_file(path, data)
    return data


def collect(source):
    if not source.is_dir() or source == ROOT:
        stop("需要指定独立的 URP 开发目录")
    files = set(DETECTORS)
    for pattern in PATTERNS:
        files.update(p.relative_to(source).as_posix() for p in (source / APP).glob(pattern))
    required = {"main.py", "app/main_window.py", "app/ground_dual.py",
                "requirements.txt", "tests/test_ground_dual.py"}
    if not all(APP + name in files for name in required):
        stop("开发目录不完整，已停止同步")
    return {p: read_file(source, p) for p in sorted(files)}


def write_files(folder, files):
    for name, data in files.items():
        path = folder / name
        if path.is_symlink() or not path.resolve().is_relative_to(folder):
            stop("目标路径越界 " + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def test_snapshot(files):
    with tempfile.TemporaryDirectory(prefix="urp-check-") as tmp:
        folder = Path(tmp).resolve()
        write_files(folder, files)
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest",
                        "discover", "-s", "tests"], cwd=folder / APP,
                       env={k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"},
                       check=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def verify_target():
    """Require a pinned target and an explicit local opt-in for a public repository."""
    expected = git("config", "--local", "--get", "urp.repositoryId")
    visibility = git("config", "--local", "--default", "private", "--get", "urp.visibility")
    if visibility not in ("private", "public"):
        stop("本机仓库可见性设置异常，已停止")
    fetch = git("remote", "get-url", "--all", "origin")
    push = git("remote", "get-url", "--push", "--all", "origin")
    repo = re.fullmatch(r"https://github\.com/([a-zA-Z0-9-]+)/([\w.-]+)\.git", push)
    if fetch != push or not repo or not expected.isdigit():
        stop("仓库地址或发布设置异常，已停止")
    owner, name = repo.groups()
    auth = subprocess.run(["git", "-c", "credential.interactive=false", "credential", "fill"],
                          input=f"protocol=https\nhost=github.com\nusername={owner}\n\n",
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=ROOT,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
                          timeout=25)
    fields = dict(line.split("=", 1) for line in auth.stdout.splitlines() if "=" in line)
    if auth.returncode or not fields.get("password"):
        stop("请先在 Git 凭据管理器登录 GitHub")
    req = urllib.request.Request("https://api.github.com/repos/"+owner+"/"+name,
             headers={"User-Agent": "URP-sync", "Authorization": "Bearer "+fields["password"]})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=20) as res:
            info = json.load(res)
    except (OSError, ValueError):
        stop("无法向 GitHub 核实仓库状态，未推送")
    if not (str(info.get("id")) == expected and info.get("private") is (visibility == "private")
            and info.get("visibility") == visibility and info.get("default_branch") == "main"
            and info.get("full_name", "").lower() == (owner + "/" + name).lower()):
        stop("仓库所有者、编号、可见性或默认分支与配置不符，未推送")
    print("已确认公开仓库" if visibility == "public" else "已确认私有仓库", info["full_name"])
    return visibility


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="开发目录，包含 multiview-v2 和 yolo_detect.py")
    ap.add_argument("--publish", action="store_true", help="预览并确认后提交和推送")
    args = ap.parse_args()
    source = args.source or Path(git("config", "--local", "--get", "urp.source"))
    if git("branch", "--show-current") != "main" or git("status", "--porcelain", "-uno"):
        stop("请先检查发布目录的分支及未提交更改，开发目录不受影响")
    tracked = set(git("ls-files", "-z").rstrip("\0").split("\0"))
    current = {p: read_file(ROOT, p) for p in sorted(tracked)}
    files = collect(source.resolve())
    removed = sorted(p for p in tracked if managed(p) and p not in files)
    if removed:
        stop("发现源码删除或重命名，请手动核对后再同步\n" + "\n".join(removed))
    updates = {p: data for p, data in files.items() if current.get(p) != data}
    for p in updates:
        if p not in current and (ROOT / p).exists():
            stop("发布目录已有未跟踪同名文件 " + p)
        print("修改" if p in current else "新增", p)
    print(f"将同步 {len(updates)} 个文件，开发目录保持原样")
    if not args.publish:
        print("预览完成，未改动仓库")
        return
    visibility = verify_target()
    git("fetch", "--no-tags", "origin", "main", capture=False)
    remote = git("rev-parse", "FETCH_HEAD")
    if git("merge-base", "HEAD", remote) != remote:
        stop("远端有未合并更新，请先检查 main，已停止")
    pending = git("log", "--oneline", remote+"..HEAD")
    if pending:
        print("待推送的本地提交\n"+pending)
    if not updates and not pending:
        print("本地与 GitHub 已一致，无需提交")
        return
    if visibility == "public":
        print("这些文件、提交记录和更新说明将公开，任何人都能查看和下载。")
    word = "PUBLIC" if visibility == "public" else "Y"
    if input(f"确认测试并上传？输入 {word} 继续，直接回车退出  ").strip().upper() != word:
        stop("已取消")
    message = input("本次更新说明  ").strip() if updates else ""
    if updates and not message:
        stop("未填写说明，已取消")
    test_snapshot({**current, **updates})
    if updates:
        write_files(ROOT, updates)
        git("add", "--", *updates)
        staged = set(git("diff", "--cached", "--name-only", "-z").rstrip("\0").split("\0"))
        if staged != set(updates):
            stop("暂存内容与预览不一致，请检查后重试")
        git("commit", "-m", message, capture=False)
    if verify_target() != visibility:
        stop("确认后仓库可见性发生变化，未推送")
    git("push", "origin", "main:main", capture=False)
    if git("ls-remote", "origin", "refs/heads/main").split()[0] != git("rev-parse", "HEAD"):
        stop("远端提交与本地不一致，请检查")
    print("已同步到 GitHub", git("rev-parse", "--short", "HEAD"))


if __name__ == "__main__":
    try:
        main()
    except (subprocess.SubprocessError, OSError, UnicodeError) as exc:
        stop("已停止，请检查网络、登录状态或文件。"+str(exc))
