"""UI tối giản: sửa configs/*.yaml, chạy từng giai đoạn (`python -m src.main --stage ...`), xem results/.

Chạy: streamlit run app.py. Logic pipeline nằm hết trong src/main.py; UI chỉ gọi nó (tiến trình tách rời, log ghi
results/logs/ui_run.log, khóa results/logs/ui_run.lock (JSON pid + create_time) để không chạy chồng và dừng được).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LOG, LOCK = RESULTS / "logs" / "ui_run.log", RESULTS / "logs" / "ui_run.lock"
STAGES = ["eda", "splits", "reduction", "classification"]  # = thứ tự STAGES trong src/main.py
MAX_ROWS = 5000


def owner() -> psutil.Process | None:
    """Tiến trình đang giữ khóa: pid còn sống, đúng create_time, cmdline chứa src.main, cwd = repo (khi đọc được)."""
    try:
        info = json.loads(LOCK.read_text())
        p = psutil.Process(info["pid"])
        if p.create_time() != info["create_time"] or "src.main" not in " ".join(p.cmdline()):
            return None
        try:
            if Path(p.cwd()).resolve() != ROOT:
                return None
        except psutil.AccessDenied:
            pass
        return p
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        return None


def busy() -> bool:
    """Có lần chạy đang sống (hoặc khóa vừa được giữ chỗ < 30 s, chưa kịp ghi pid); khóa mồ côi thì xóa."""
    if not LOCK.exists():
        return False
    if owner() or (LOCK.stat().st_size == 0 and time.time() - LOCK.stat().st_mtime < 30):
        return True
    LOCK.unlink(missing_ok=True)
    return False


def start(stages: list[str]) -> bool:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):  # giữ chỗ khóa nguyên tử TRƯỚC khi chạy; khóa mồ côi thì xóa và thử lại một lần
        try:
            os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if busy():
                return False
    else:
        return False
    cmd = [sys.executable, "-u", "-m", "src.main", *[a for s in stages for a in ("--stage", s)]]
    detach = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    try:
        with open(LOG, "w", encoding="utf-8") as log:
            log.write("$ python " + " ".join(cmd[1:]) + "\n")
            log.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **detach)
        LOCK.write_text(json.dumps({"pid": p.pid, "create_time": psutil.Process(p.pid).create_time(), "root": str(ROOT)}))
    except Exception:
        LOCK.unlink(missing_ok=True)
        raise
    st.session_state["proc"] = p  # để đọc mã thoát nếu vẫn cùng phiên trình duyệt
    return True


def stop() -> None:
    """Dừng cả cây tiến trình (terminate, chờ, kill phần còn lại); chỉ xóa khóa khi tiến trình cha đã thật sự kết thúc."""
    parent = owner()
    if parent is None:
        busy()  # dọn khóa mồ côi
        return
    try:
        procs = [*parent.children(recursive=True), parent]
    except psutil.Error:
        procs = [parent]
    for q in procs:
        try:
            q.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(procs, timeout=5)
    for q in alive:
        try:
            q.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.wait_procs(alive, timeout=3)
    try:
        gone = not parent.is_running() or parent.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        gone = True
    if gone:
        LOCK.unlink(missing_ok=True)


def save_yaml(f: Path, text: str) -> str | None:
    """Ghi nguyên tử (tệp tạm cùng thư mục + os.replace, giữ .bak); trả lỗi nếu YAML sai hoặc khác khóa cấp cao nhất."""
    try:
        new, old = yaml.safe_load(text), yaml.safe_load(f.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return f"YAML không hợp lệ: {e}"
    if old is not None and (not isinstance(new, dict) or set(new) != set(old)):
        return f"Phải là mapping với đúng các khóa cấp cao nhất: {sorted(old)}"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=f.parent, prefix=f.name + ".", suffix=".tmp", delete=False) as t:
        t.write(text)
    shutil.copy2(f, f.with_name(f.name + ".bak"))
    os.replace(t.name, f)
    return None


st.set_page_config(page_title="Bone marrow ML", layout="wide")
cfg_tab, run_tab, res_tab = st.tabs(["Cấu hình", "Chạy", "Kết quả"])

with cfg_tab:
    f = st.selectbox("Tệp cấu hình", sorted((ROOT / "configs").glob("*.y*ml")), format_func=lambda p: p.name)
    text = st.text_area(f.name, f.read_text(encoding="utf-8"), height=500, key=f"cfg_{f.name}")
    if busy():
        st.info("Đang có lần chạy: không lưu cấu hình để run.yaml ghi đúng tham số đã dùng.")
    if st.button("Lưu", disabled=busy()):
        err = save_yaml(f, text)
        if err:
            st.error(f"Chưa lưu. {err}")
        else:
            st.success(f"Đã lưu {f.name} (bản cũ: {f.name}.bak). Bước phụ thuộc tham số đổi sẽ chạy lại ở lần chạy tới.")

with run_tab:
    chosen = st.multiselect("Giai đoạn (chạy theo thứ tự pipeline)", STAGES, default=STAGES)
    running = busy()
    c1, c2 = st.columns(2)
    if c1.button("Chạy", disabled=running or not chosen):
        if start(chosen):
            st.rerun()
        st.warning("Đang có một lần chạy khác.")
    if c2.button("Dừng", disabled=not running):
        stop()
        st.rerun()

    @st.fragment(run_every=2)
    def show_log():
        alive = busy()
        p = st.session_state.get("proc")
        if alive:
            st.session_state["was_running"] = True
            st.info("Đang chạy; log tự cập nhật mỗi 2 giây.")
        elif st.session_state.pop("was_running", False):
            st.rerun(scope="app")  # chạy xong: làm mới cả trang (bật lại nút Chạy, cập nhật kết quả)
        elif p is not None and p.poll() is not None:
            (st.success if p.returncode == 0 else st.error)(
                f"Kết thúc, mã thoát {p.returncode} (1 = có kiểm chứng KHÔNG ĐẠT hoặc lỗi; xem log).")
        if LOG.exists():
            st.code("\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]))

    show_log()

with res_tab:
    steps = sorted((p.parent.relative_to(RESULTS).as_posix() for p in RESULTS.rglob("report.md")),
                   key=lambda s: (STAGES.index(s.split("/")[0]) if s.split("/")[0] in STAGES else len(STAGES), s))
    if not steps:
        st.warning("Chưa có kết quả trong results/: chạy pipeline ở tab Chạy.")
        st.stop()
    step = st.selectbox("Giai đoạn / bước", steps)
    d = RESULTS / step
    report = (d / "report.md").read_text(encoding="utf-8")
    captions = dict(re.findall(r"!\[[^\]]*\]\(figures/([^)]+)\)\n\n(.+)", report))  # caption ngay dưới ảnh (save_result)
    for png in sorted(d.glob("figures/*.png")):
        st.subheader(png.stem)
        st.image(str(png), caption=captions.get(png.name))
    tables = sorted(d.glob("tables/*.csv"))
    if tables:
        t = st.selectbox("Bảng", tables, format_func=lambda p: p.name)
        df = pd.read_csv(t, nrows=MAX_ROWS + 1)
        if len(df) > MAX_ROWS:
            st.caption(f"Chỉ hiển thị {MAX_ROWS:,} dòng đầu; mở tệp {t.relative_to(ROOT).as_posix()} để xem đủ.")
        st.dataframe(df.head(MAX_ROWS))
    with st.expander("report.md"):
        st.markdown(report)
