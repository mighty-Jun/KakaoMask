"""KakaoMask 클라이언트: 카톡 창 선택 -> 미러링 + 실시간 키워드 마스킹.

  python src/client.py

구조
  캡처 스레드 : 대상 창을 fps 주기로 캡처 (WGC 우선, PrintWindow 예비). 최신 프레임 하나만 보관.
  출력(GUI)   : 최신 프레임에서 글자 모양 매칭(glyph_engine)으로 키워드를 찾아 마스킹하고,
                목록 위/아래 경계에 잘린 말풍선 줄은 블러해서 출력 창에 표시. 지연 없음.
출력 창("KakaoMask 출력")을 OBS 창 캡처로 잡아 방송에 쓴다.
"""
import collections
import json
import logging
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import fonts
from cursor_overlay import CursorOverlay
import wincap
from glyph_engine import GlyphMatcher, edge_boxes, normalize
from masking import MASK_STYLES, apply_mask

if getattr(sys, "frozen", False):
    # exe(PyInstaller onefile): 설정/로그는 exe 옆에, 묶어 넣은 파일(아이콘)은 임시 압축 해제 폴더에
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
    RES_DIR = getattr(sys, "_MEIPASS", APP_DIR)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    RES_DIR = APP_DIR
CONFIG_PATH = os.path.join(APP_DIR, "kakaomask_config.json")
ICON_PATH = os.path.join(RES_DIR, "assets", "kakaomask.ico")

DEFAULT_CFG = {
    "keywords": "비밀번호, 계좌번호",
    "fps": 10,
    "mask_style": "모자이크",
    "debug_boxes": False,
    "show_cursor": True,         # 출력 화면에 마우스 포인터 다시 그리기
    "fit_output": True,
    "font": fonts.DEFAULT_FONT,  # 카톡 말풍선 글꼴 (카톡 설정과 같게 사용자가 지정)
    "last_title": "",
}
# 제거한 옵션 (2026-11-12): 출력 배율=1, 글자 크기=자동, OCR 보조/유사 매칭/녹화/지연 모드 없음
REMOVED_CFG = ("glyph_scale", "use_ocr", "fuzzy", "record", "out_scale", "live", "delay", "detected_font")
SCALES = (100, 125, 150)        # 카톡 글자 크기 (자동 판별)

logging.basicConfig(
    filename=os.path.join(APP_DIR, "kakaomask.log"), level=logging.INFO, encoding="utf-8",
    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("kakaomask")


# ---------------------------------------------------------------- 파이프라인

class LivePipeline:
    """캡처 스레드가 최신 프레임을 갱신하고, GUI가 pop_output()으로 마스킹된 프레임을 가져간다."""

    def __init__(self, hwnd, fps, get_keywords, scales=SCALES, face=fonts.DEFAULT_FONT):
        self.hwnd = hwnd
        self.face = face                      # 카톡 말풍선 글꼴 (바뀌면 글자 사전을 새로 만듦)
        self.period = 1.0 / fps
        self.get_keywords = get_keywords      # () -> [키워드]
        self.scales = tuple(scales)
        self.cap = None                       # 캡처 스레드에서 생성 (WGC 시작 대기로 GUI가 멈추지 않게)
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.error = None
        self.target_closed = False            # 대상 창이 닫혀서 멈춘 경우 -> 출력 창도 닫음
        self.status = ""
        self.stats = collections.Counter()
        self.cap_times = collections.deque(maxlen=50)
        self.glyph_ms = collections.deque(maxlen=50)
        self.plan_ms = collections.deque(maxlen=50)
        self.latest = None                    # (fid, t, img, 매칭용 img) 최신 캡처
        self.chat_rect = None                 # 메시지 목록 영역 (잘린 줄 블러용)
        self._chat_rect_t = 0.0
        self._matcher = None
        self._matcher_key = None
        self._out_key = None
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self.stop_ev.set()
        self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

    # --- 캡처
    def _capture_loop(self):
        try:
            self._capture_loop_inner()
        except Exception as e:  # noqa: BLE001  스레드가 조용히 죽지 않도록 GUI에 알림
            log.exception("capture thread")
            self.error = f"캡처 스레드 오류: {e}"
            self.stop_ev.set()

    def _capture_loop_inner(self):
        if self.cap is None:
            self.status = "캡처 시작 중..."
            self.cap = wincap.WindowCapture(self.hwnd)
            log.info("캡처 방식: %s %s", self.cap.mode, self.cap.error or "")
        fid = 0
        errors = 0
        next_t = time.perf_counter()
        while not self.stop_ev.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(next_t - now, 0.05))
                continue
            next_t = max(next_t + self.period, now)   # 밀리면 따라잡지 않음
            if not wincap.is_alive(self.hwnd):
                self.target_closed = True
                self.error = "대상 창이 닫혔습니다."
                self.stop_ev.set()
                break
            try:
                img = self.cap.grab()
                if img is not None and img.size == 0:
                    img = None
                errors = 0
            except Exception as e:  # noqa: BLE001  일시적 오류는 건너뛰고, 계속되면 정지
                errors += 1
                log.exception("capture")
                if errors >= 30:
                    self.error = f"캡처 오류가 계속됩니다: {e}"
                    self.stop_ev.set()
                    break
                continue
            if img is None:
                if wincap.is_minimized(self.hwnd):
                    self.status = "대상 창 최소화됨 (캡처 일시정지)"
                elif not wincap.is_visible(self.hwnd):
                    self.status = "대상 창이 숨겨짐 (캡처 일시정지)"
                else:
                    self.status = "캡처 실패 (창 이동/크기 변경 중?)"
                continue
            self.status = ("캡처: 창 캡처(WGC)" if self.cap.mode == "wgc"
                           else f"캡처: PrintWindow ({self.cap.error or '예비 방식'})")
            self.cap_times.append(now)
            # 입력창 캐럿이 글자 획에 겹치면 매칭이 깨져 마스크가 깜박임 -> 매칭용 이미지에서만 캐럿을 되돌림
            # (출력에는 캐럿이 그대로 보이게 원본 사용)
            try:
                match_img = wincap.undo_caret(img, wincap.caret_rect(self.hwnd))
            except Exception:  # noqa: BLE001
                match_img = None
            if match_img is not None:
                self.stats["caret_frames"] += 1
            self._frame_arrived(fid, now, img, img if match_img is None else match_img)
            fid += 1

    def _frame_arrived(self, fid, now, img, match_img):
        # 메시지 목록 영역: 1초마다, 그리고 프레임 크기가 바뀌면(창 크기 변경) 즉시 갱신
        # (옛 영역으로 경계 블러를 하면 잘린 줄 위치가 어긋나 노출될 수 있음)
        resized = self.latest is not None and self.latest[2].shape != img.shape
        if resized or now - self._chat_rect_t > 1.0:
            self._chat_rect_t = now
            try:
                self.chat_rect = wincap.kakao_chat_rect(self.hwnd)
            except Exception:  # noqa: BLE001
                self.chat_rect = None
        with self.lock:
            self.latest = (fid, now, img, match_img)
            self.stats["captured"] += 1

    # --- 출력
    def _get_matcher(self, kws):
        key = (tuple(kws), self.scales, self.face)
        if key != self._matcher_key:
            self._matcher = GlyphMatcher(kws, scales=self.scales, face=self.face)
            self._matcher_key = key
            log.info("글자 사전 생성: 키워드 %d개 배율 %s 글꼴 %s -> 템플릿 %d개", len(kws), self.scales, self.face,
                     len(self._matcher.tpl))
        return self._matcher

    def pop_output(self, style, outline):
        """최신 프레임을 마스킹해서 반환. 이미 내보낸 프레임/설정이면 None."""
        with self.lock:
            latest = self.latest
        if latest is None:
            return None
        fid, _, img, match_img = latest
        kws = self.get_keywords()
        key = (fid, tuple(kws), style, outline, self.face)
        if key == self._out_key:
            return None
        self._out_key = key
        s = time.perf_counter()
        # 1) 글자 모양 매칭: 말풍선 글자를 픽셀 완전 일치로 즉시 찾음
        #    (드래그 선택된 부분은 find 안에서 원래 말풍선색으로 되돌린 뒤 찾음)
        matcher = self._get_matcher(kws)
        rects = matcher.find(match_img)
        self.glyph_ms.append((time.perf_counter() - s) * 1000)
        # 2) 목록 위/아래 경계에 잘린 말풍선 줄은 모양 매칭이 불가능 -> 블러 (선택 강조도 말풍선으로 보고 판단)
        boxes = edge_boxes(normalize(match_img), self.chat_rect, max(matcher.pxs), matcher.face)
        out = apply_mask(img.copy(), rects, style, outline)
        for x0, y0, x1, y1 in boxes:
            out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (0, 0), 6)
            if outline:
                cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 128, 0), 1)
        self.plan_ms.append((time.perf_counter() - s) * 1000)
        if rects:
            self.stats["masked_frames"] += 1
        if boxes:
            self.stats["blur_frames"] += 1
        return out

    def summary(self):
        fps = 0.0
        if len(self.cap_times) > 1:
            fps = (len(self.cap_times) - 1) / max(1e-6, self.cap_times[-1] - self.cap_times[0])
        gl = np.mean(self.glyph_ms) if self.glyph_ms else 0
        pl = np.mean(self.plan_ms) if self.plan_ms else 0
        s = self.stats
        text = (f"캡처 {fps:4.1f}fps | 글자매칭 {gl:4.1f}ms | 프레임 처리 {pl:4.1f}ms | "
                f"마스킹 프레임 {s['masked_frames']} | 블러 프레임 {s['blur_frames']} | "
                f"캐럿 보정 {s['caret_frames']}")
        return text + f"\n글꼴: {self.face}" + (f" | {self.status}" if self.status else "")


# ---------------------------------------------------------------- GUI

class App:
    def __init__(self, root):
        self.root = root
        self.cfg = self._load_cfg()
        self.pipe = None
        self.windows = []
        self.out_win = None
        self.out_label = None
        self._fit_key = None          # 출력 창을 마지막으로 맞춘 (프레임 폭, 높이, 배율)
        self._photo = None
        self._last_frame = None       # 마지막 마스킹 화면 (포인터 없음)
        self._cursor = CursorOverlay()
        self._cursor_last = None      # 마지막으로 그린 (포인터, x, y)
        self._cursor_t = 0.0
        self._keywords = []

        root.title("KakaoMask")
        _set_icon(root)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build_ui()
        self.refresh_windows()
        self._apply_keywords()
        self.root.after(15, self._tick)
        self.root.after(500, self._update_status)

    # --- 설정
    def _load_cfg(self):
        cfg = dict(DEFAULT_CFG)
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except (OSError, ValueError):
            pass
        return cfg

    def _save_cfg(self):
        self.cfg.update(
            keywords=self.v_kw.get(), fps=int(float(self.v_fps.get())),
            mask_style=self.v_style.get(), debug_boxes=self.v_dbg.get(), show_cursor=self.v_cursor.get(),
            fit_output=self.v_fit.get(), font=self.v_font.get())
        for k in REMOVED_CFG:                            # 제거된 옵션은 설정 파일에서도 정리
            self.cfg.pop(k, None)
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    # --- UI
    def _build_ui(self):
        f = ttk.Frame(self.root, padding=10)
        f.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        f.columnconfigure(1, weight=1)
        r = 0
        ttk.Label(f, text="대상 창").grid(row=r, column=0, sticky="w")
        self.v_win = tk.StringVar()
        self.cb_win = ttk.Combobox(f, textvariable=self.v_win, state="readonly", width=60)
        self.cb_win.grid(row=r, column=1, sticky="ew", padx=4)
        ttk.Button(f, text="새로고침", command=self.refresh_windows).grid(row=r, column=2)
        r += 1
        ttk.Label(f, text="키워드 (쉼표 구분)").grid(row=r, column=0, sticky="w", pady=(6, 0))
        self.v_kw = tk.StringVar(value=self.cfg["keywords"])
        e = ttk.Entry(f, textvariable=self.v_kw)
        e.grid(row=r, column=1, sticky="ew", padx=4, pady=(6, 0))
        e.bind("<Return>", lambda _: self._apply_keywords())
        e.bind("<FocusOut>", lambda _: self._apply_keywords())
        ttk.Button(f, text="적용", command=self._apply_keywords).grid(row=r, column=2, pady=(6, 0))
        r += 1

        opt = ttk.Frame(f)
        opt.grid(row=r, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(opt, text="FPS").pack(side="left")
        self.v_fps = tk.StringVar(value=str(self.cfg["fps"]))
        ttk.Spinbox(opt, from_=5, to=30, increment=1, width=4,
                    textvariable=self.v_fps).pack(side="left", padx=(2, 12))
        ttk.Label(opt, text="마스크").pack(side="left")
        self.v_style = tk.StringVar(value=self.cfg["mask_style"])
        ttk.Combobox(opt, textvariable=self.v_style, values=MASK_STYLES, state="readonly",
                     width=9).pack(side="left", padx=(2, 12))
        ttk.Label(opt, text="카톡 글꼴").pack(side="left")
        font_list = fonts.hangul_fonts()
        cur = self.cfg.get("font") or fonts.DEFAULT_FONT
        if cur not in font_list:                       # 이전 설정("자동 감지")이나 지워진 글꼴 -> 기본값
            cur = fonts.DEFAULT_FONT
        self.v_font = tk.StringVar(value=cur)
        cb = ttk.Combobox(opt, textvariable=self.v_font, values=font_list, state="readonly", width=20)
        cb.pack(side="left", padx=(2, 0))
        cb.bind("<<ComboboxSelected>>", lambda _: self._apply_font())
        r += 1

        chk = ttk.Frame(f)
        chk.grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.v_fit = tk.BooleanVar(value=self.cfg.get("fit_output", True))
        ttk.Checkbutton(chk, variable=self.v_fit, text="출력 창 크기 따라가기",
                        command=lambda: setattr(self, "_fit_key", None)).pack(side="left", padx=(0, 12))
        self.v_cursor = tk.BooleanVar(value=self.cfg.get("show_cursor", True))
        ttk.Checkbutton(chk, variable=self.v_cursor, text="마우스 포인터 표시").pack(side="left", padx=(0, 12))
        self.v_dbg = tk.BooleanVar(value=self.cfg["debug_boxes"])
        ttk.Checkbutton(chk, text="마스크 테두리 표시(확인용)", variable=self.v_dbg).pack(side="left")
        r += 1

        btns = ttk.Frame(f)
        btns.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.btn_start = ttk.Button(btns, text="시작", command=self.toggle)
        self.btn_start.pack(side="left")
        r += 1
        self.v_status = tk.StringVar(value="창을 선택하고 시작하세요.")
        ttk.Label(f, textvariable=self.v_status, justify="left", foreground="#444").grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def refresh_windows(self):
        self.windows = wincap.list_windows(exclude_pid=os.getpid())
        labels = [f"[{exe}] {title}  ({w}x{h})" for _, title, exe, (w, h) in self.windows]
        self.cb_win["values"] = labels
        if not labels:
            self.v_win.set("")
            return
        # 지난번 창 제목 > 카톡 창 > 첫 번째
        idx = next((i for i, w in enumerate(self.windows) if w[1] == self.cfg.get("last_title")), None)
        if idx is None:
            idx = next((i for i, w in enumerate(self.windows) if w[2].lower() == "kakaotalk.exe"), 0)
        cur = self.cb_win.current()
        self.cb_win.current(cur if 0 <= cur < len(labels) and self.v_win.get() in labels else idx)

    def _apply_keywords(self):
        self._keywords = [k.strip() for k in self.v_kw.get().split(",") if k.strip()]

    def _get_keywords(self):
        return self._keywords

    def _apply_font(self):
        """글꼴을 바꾸면 실행 중인 파이프라인이 다음 프레임에서 그 글꼴로 글자 사전을 새로 만든다."""
        if self.pipe:
            self.pipe.face = self.v_font.get()
        self._save_cfg()

    # --- 시작/정지
    def toggle(self):
        if self.pipe:
            self.stop()
        else:
            self.start()

    def start(self):
        i = self.cb_win.current()
        if i < 0 or i >= len(self.windows):
            messagebox.showwarning("KakaoMask", "대상 창을 선택하세요.")
            return
        hwnd, title, exe, _ = self.windows[i]
        if not wincap.is_alive(hwnd):
            messagebox.showwarning("KakaoMask", "창이 닫혔습니다. 새로고침 하세요.")
            self.refresh_windows()
            return
        try:
            fps = max(1, min(60, int(float(self.v_fps.get()))))
        except ValueError:
            messagebox.showwarning("KakaoMask", "FPS 값이 올바르지 않습니다.")
            return
        self._apply_keywords()
        self.cfg["last_title"] = title
        self._save_cfg()
        face = self.v_font.get()
        self.pipe = LivePipeline(hwnd, fps, self._get_keywords, face=face)
        self.pipe.start()
        self._open_output(hwnd)
        self.btn_start.configure(text="정지")
        self.cb_win.configure(state="disabled")
        log.info("시작: %s fps=%d 키워드 %d개 글꼴=%s", exe, fps, len(self._keywords), face)

    def stop(self, reason=None):
        if self.pipe:
            p, self.pipe = self.pipe, None
            p.stop()
            log.info("정지: %s | %s", reason or "사용자", p.summary().replace("\n", " "))
        self.btn_start.configure(text="시작")
        self.cb_win.configure(state="readonly")
        if reason:
            self.v_status.set(reason)

    # --- 출력 창
    def _open_output(self, hwnd):
        if self.out_win is None or not self.out_win.winfo_exists():
            self.out_win = tk.Toplevel(self.root)
            self.out_win.title("KakaoMask 출력")
            _set_icon(self.out_win)
            self.out_win.configure(bg="black")
            self.out_win.protocol("WM_DELETE_WINDOW", lambda: self.out_win.withdraw())
            self.out_label = tk.Label(self.out_win, bg="black", bd=0, highlightthickness=0)
            self.out_label.pack(fill="both", expand=True)
        self.out_win.deiconify()
        # 첫 크기 = 대상 창 크기 (1:1)
        l, t, r, b = wincap.visible_rect(hwnd)
        self.out_win.geometry(f"{r - l}x{b - t}")
        self._fit_key = None                          # 첫 프레임에서 실제 프레임 크기로 다시 맞춤

    def _fit_output(self, w, h):
        """대상 창(프레임) 크기가 바뀌면 출력 창을 프레임 크기(1:1)로 맞춘다.
        그 사이 사용자가 출력 창 크기를 직접 바꿨다면 다음 변경 때까지 그대로 둔다."""
        if (w, h) == self._fit_key:
            return
        self._fit_key = (w, h)
        if self.out_win.state() == "zoomed":         # 최대화 상태는 건드리지 않음
            return
        self.out_win.geometry(f"{w}x{h}")

    def _close_output(self):
        """대상 창이 닫히면 출력 창도 닫는다. 마지막 화면이 OBS에 남지 않게 먼저 검게 비운 뒤 숨김."""
        if self.out_win is None or not self.out_win.winfo_exists():
            return
        self._photo = None
        self.out_label.configure(image="")             # 배경(검정)만 남김
        self._last_frame = None
        self.out_win.update_idletasks()
        self.out_win.after(300, self.out_win.withdraw)
        log.info("대상 창이 닫혀 출력 창을 닫음")

    def _show(self, frame):
        if self.out_label is None or not self.out_win.winfo_viewable():
            return
        h, w = frame.shape[:2]
        if self.v_fit.get():
            self._fit_output(w, h)
        W, H = self.out_label.winfo_width(), self.out_label.winfo_height()
        if W > 2 and H > 2:
            s = min(W / w, H / h)
            nw, nh = max(1, int(w * s)), max(1, int(h * s))
            if (nw, nh) != (w, h):
                frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.out_label.configure(image=self._photo)

    # --- 루프
    def _tick(self):
        try:
            p = self.pipe
            if p is not None:
                if p.error:
                    self.stop(p.error)
                    if p.target_closed:
                        self._close_output()
                        self.refresh_windows()
                else:
                    out = p.pop_output(self.v_style.get(), self.v_dbg.get())
                    if out is not None:
                        self._last_frame = out
                    self._refresh_output(new_frame=out is not None)
        except Exception:  # noqa: BLE001
            log.exception("tick")
        self.root.after(10, self._tick)

    def _refresh_output(self, new_frame):
        """마지막 마스킹 화면 + 마우스 포인터를 출력 창에 표시.
        포인터는 캡처하지 않고(글자 매칭 방해) 여기서 현재 위치/모양으로 다시 그린다.
        캡처 주기와 별개로 포인터가 움직이면 최대 60Hz로 다시 그려 부드럽게 보이게 한다."""
        frame = self._last_frame
        if frame is None or self.pipe is None:
            return
        cur = None
        if self.v_cursor.get():
            try:
                origin = wincap.visible_rect(self.pipe.hwnd)[:2]     # 캡처 이미지 (0,0)의 화면 좌표
                cur = self._cursor.position(self.pipe.hwnd, origin)
            except Exception:  # noqa: BLE001
                cur = None
        now = time.perf_counter()
        if not new_frame:
            if cur == self._cursor_last or now - self._cursor_t < 1 / 60:
                return
        self._cursor_last, self._cursor_t = cur, now
        if cur is not None:
            frame = self._cursor.draw(frame, *cur)
        self._show(frame)

    def _update_status(self):
        p = self.pipe
        if p is not None:
            self.v_status.set(p.summary())
        self.root.after(500, self._update_status)

    def on_close(self):
        self.stop()
        try:
            self._save_cfg()
        except (ValueError, tk.TclError):
            pass
        self.root.destroy()


def _set_icon(win):
    """창 제목줄 아이콘 (Tango Desktop Project 채팅 아이콘, 퍼블릭 도메인)."""
    try:
        win.iconbitmap(ICON_PATH)
    except (tk.TclError, OSError):
        pass


def selftest(title, secs=3.0):
    """점검 모드 (KakaoMask.exe --selftest "창 제목"): 화면 없이 지정한 창을 secs초 캡처/마스킹하고
    결과를 kakaomask.log에 남긴 뒤 종료. 키워드/글꼴은 설정 파일 값을 쓴다. 반환: 성공 여부."""
    cfg = dict(DEFAULT_CFG)
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    kws = [k.strip() for k in cfg["keywords"].split(",") if k.strip()]
    hwnd = next((h for h, t, _, _ in wincap.list_windows(exclude_pid=os.getpid()) if t == title), None)
    if hwnd is None:
        log.info("selftest: 지정한 창 없음")
        return False
    pipe = LivePipeline(hwnd, 10, lambda: kws, face=cfg.get("font") or fonts.DEFAULT_FONT)
    pipe.start()
    n_out = n_rects = 0
    t_end = time.perf_counter() + secs
    while time.perf_counter() < t_end and not pipe.error:
        out = pipe.pop_output("검은 박스", False)
        if out is not None:
            n_out += 1
        time.sleep(0.02)
    n_rects = pipe.stats["masked_frames"]
    pipe.stop()
    ok = n_out > 0 and not pipe.error
    log.info("selftest: %s | 캡처 방식 %s | 출력 프레임 %d, 키워드 마스킹 프레임 %d | %s",
             "성공" if ok else "실패", pipe.cap.mode if pipe.cap else None, n_out, n_rects,
             pipe.summary().replace("\n", " "))
    return ok


def main():
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        title = sys.argv[i + 1] if len(sys.argv) > i + 1 else ""
        sys.exit(0 if selftest(title) else 1)
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
