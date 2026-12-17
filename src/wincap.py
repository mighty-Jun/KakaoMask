"""Win32 창 목록 + 창 캡처 (Windows Graphics Capture 우선, PrintWindow 예비).

화면 영역을 잘라내는 방식이 아니라 대상 창 자체를 캡처하므로 다른 창에 가려져도 영향이 없다.
최소화/숨겨진 창은 캡처할 수 없다 (None 반환).
"""
import ctypes
import ctypes.wintypes as wt
import os
import threading
import time

import cv2
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32
dwmapi = ctypes.windll.dwmapi

# 물리 픽셀 좌표 사용 (Tk 생성 전에 호출되도록 import 시점에 설정)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

PW_RENDERFULLCONTENT = 0x2
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x80

user32.GetWindowDC.restype = wt.HDC
user32.GetWindowDC.argtypes = [wt.HWND]
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT,
                                   ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.RedrawWindow.argtypes = [wt.HWND, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
user32.IsChild.argtypes = [wt.HWND, wt.HWND]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.c_void_p]
user32.GetGUIThreadInfo.argtypes = [wt.DWORD, ctypes.c_void_p]
RDW_INVALIDATE, RDW_ALLCHILDREN, RDW_UPDATENOW = 0x0001, 0x0080, 0x0100


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def proc_name(pid):
    h = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    buf = ctypes.create_unicode_buffer(260)
    n = wt.DWORD(260)
    kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n))
    kernel32.CloseHandle(h)
    return os.path.basename(buf.value)


def window_rect(hwnd):
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def visible_rect(hwnd):
    """그림자/투명 테두리를 제외한 실제로 보이는 창 영역."""
    r = wt.RECT()
    if dwmapi.DwmGetWindowAttribute(wt.HWND(hwnd), DWMWA_EXTENDED_FRAME_BOUNDS,
                                    ctypes.byref(r), ctypes.sizeof(r)) == 0:
        return r.left, r.top, r.right, r.bottom
    return window_rect(hwnd)


def _is_cloaked(hwnd):
    v = ctypes.c_int(0)
    dwmapi.DwmGetWindowAttribute(wt.HWND(hwnd), DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v))
    return v.value != 0


def list_windows(exclude_pid=None):
    """보이는 최상위 창 [(hwnd, title, exe, (w, h))]. 카톡 창이 앞에 오도록 정렬."""
    out = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or _is_cloaked(hwnd):
            return True
        if user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
            return True
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if exclude_pid is not None and pid.value == exclude_pid:
            return True
        l, t, r, b = visible_rect(hwnd)
        if r - l < 100 or b - t < 100:
            return True
        title = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title, 512)
        if not title.value:
            return True
        out.append((hwnd, title.value, proc_name(pid.value), (r - l, b - t)))
        return True

    user32.EnumWindows(cb, 0)
    out.sort(key=lambda w: w[2].lower() != "kakaotalk.exe")
    return out


def is_alive(hwnd):
    return bool(user32.IsWindow(hwnd))


def is_minimized(hwnd):
    return bool(user32.IsIconic(hwnd))


def child_rect(hwnd, cls_prefix):
    """cls_prefix로 시작하는 클래스의 자식 창 영역을 '보이는 창 영역' 기준 좌표로 (없으면 None)."""
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(h, _):
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(h, cls, 128)
        if cls.value.startswith(cls_prefix) and user32.IsWindowVisible(h):
            found.append(h)
        return True

    user32.EnumChildWindows(hwnd, cb, 0)
    if not found:
        return None
    r = wt.RECT()
    user32.GetWindowRect(found[0], ctypes.byref(r))
    vl, vt, _, _ = visible_rect(hwnd)
    return r.left - vl, r.top - vt, r.right - vl, r.bottom - vt


def kakao_chat_rect(hwnd):
    """카톡 채팅방의 메시지 목록 영역 (헤더/입력창 제외)."""
    return child_rect(hwnd, "EVA_VH_ListControl")


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("flags", wt.DWORD), ("hwndActive", wt.HWND),
                ("hwndFocus", wt.HWND), ("hwndCapture", wt.HWND), ("hwndMenuOwner", wt.HWND),
                ("hwndMoveSize", wt.HWND), ("hwndCaret", wt.HWND), ("rcCaret", wt.RECT)]


def caret_rect(hwnd):
    """대상 창 안의 시스템 캐럿(입력창의 깜박이는 커서) 사각형 -> 캡처 이미지 좌표 (l, t, r, b) 또는 None.
    카톡 입력창(RICHEDIT)은 시스템 캐럿을 쓰므로 Windows가 정확한 위치를 알려 준다 (창이 앞에 있을 때만 존재)."""
    tid = user32.GetWindowThreadProcessId(hwnd, None)
    gi = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
    if not user32.GetGUIThreadInfo(tid, ctypes.byref(gi)) or not gi.hwndCaret:
        return None
    if gi.hwndCaret != hwnd and not user32.IsChild(hwnd, gi.hwndCaret):
        return None                      # 같은 스레드의 다른 카톡 창 캐럿
    pt = wt.POINT(gi.rcCaret.left, gi.rcCaret.top)
    user32.ClientToScreen(gi.hwndCaret, ctypes.byref(pt))
    vl, vt, _, _ = visible_rect(hwnd)
    w, h = gi.rcCaret.right - gi.rcCaret.left, gi.rcCaret.bottom - gi.rcCaret.top
    if w <= 0 or h <= 0:
        return None
    return pt.x - vl, pt.y - vt, pt.x - vl + w, pt.y - vt + h


def undo_caret(img, rect, tol=8):
    """캐럿이 보이는 프레임이면 캐럿 자리를 반전해 원래 픽셀로 되돌린 사본, 아니면 None.

    시스템 캐럿은 아래 픽셀을 반전(255 - 값)해서 그린다 (2026-11-12 카톡 입력창에서 오차 0으로 확인).
    캐럿이 글자 획에 겹치면 모양 매칭이 깨져 마스크가 깜박이므로 매칭 전에 되돌린다.
    보이는지 판정: 캐럿 맨 위/아래 행은 줄 간격 여백이라 항상 배경 -> 바로 옆 배경 픽셀의 반전이면 '보임'.
    (깜박임 꺼진 순간이거나 캐럿이 이미 다른 곳으로 옮겨 간 프레임이면 반전하지 않는다)"""
    if rect is None:
        return None
    H, W = img.shape[:2]
    l, t, r, b = rect
    if l < 1 or t < 0 or r >= W or b > H or r <= l or b - t < 3:
        return None
    for y in (t, b - 1):
        cur = img[y, l:r].astype(np.int16)
        for nx in (l - 1, r):                       # 캐럿 바로 왼쪽/오른쪽 배경
            nb = img[y, nx].astype(np.int16)
            if np.abs(nb - 128).max() < 40:         # 중간 회색이면 반전해도 구분 불가
                return None
            if np.abs(cur - (255 - nb)).max() > tol:
                return None
    out = img.copy()
    out[t:b, l:r] = 255 - out[t:b, l:r]
    return out


def is_visible(hwnd):
    """보이는 상태인지 (카톡은 X를 누르면 종료가 아니라 트레이로 숨김)."""
    return bool(user32.IsWindowVisible(hwnd)) and not is_minimized(hwnd)


class PrintCapture:
    """PrintWindow(PW_RENDERFULLCONTENT) 방식. 창이 다른 창에 가려져도 그 창 내용만 그린다.
    WGC를 쓸 수 없을 때의 예비 경로. (화면 영역을 잘라내는 방식은 쓰지 않는다)"""

    mode = "print"

    def __init__(self, hwnd):
        self.hwnd = hwnd
        self._size = None
        self._hdc_win = self._memdc = self._bmp = None
        self._bits = None

    def _alloc(self, w, h):
        self.release()
        self._hdc_win = user32.GetWindowDC(self.hwnd)
        self._memdc = gdi32.CreateCompatibleDC(self._hdc_win)
        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth, bmi.biHeight = w, -h  # top-down
        bmi.biPlanes, bmi.biBitCount = 1, 32
        bits = ctypes.c_void_p()
        self._bmp = gdi32.CreateDIBSection(self._memdc, ctypes.byref(bmi), 0,
                                           ctypes.byref(bits), None, 0)
        if not self._bmp:
            raise OSError("CreateDIBSection 실패")
        gdi32.SelectObject(self._memdc, self._bmp)
        self._bits = np.ctypeslib.as_array(
            ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), shape=(h, w, 4))
        self._size = (w, h)

    def grab(self):
        wl, wt_, wr, wb = window_rect(self.hwnd)
        w, h = wr - wl, wb - wt_
        if w <= 0 or h <= 0:
            return None
        if self._size != (w, h):
            self._alloc(w, h)
        if not user32.PrintWindow(self.hwnd, self._memdc, PW_RENDERFULLCONTENT):
            return None
        img = _crop_visible(self.hwnd, self._bits[:, :, :3])
        if img is None or (img.size and img.max() < 8):   # 검은 화면 = 실패
            return None
        return np.ascontiguousarray(img)

    def release(self):
        if self._bmp:
            gdi32.DeleteObject(self._bmp)
        if self._memdc:
            gdi32.DeleteDC(self._memdc)
        if self._hdc_win:
            user32.ReleaseDC(self.hwnd, self._hdc_win)
        self._hdc_win = self._memdc = self._bmp = None
        self._bits = None
        self._size = None


def _crop_visible(hwnd, img):
    """창 전체(투명 리사이즈 테두리 포함) 이미지 -> 실제로 보이는 영역만.
    이미지 크기가 창 전체 크기와 다르면(이미 보이는 영역만 담긴 경우) 그대로 둔다."""
    wl, wt_, wr, wb = window_rect(hwnd)
    vl, vt, vr, vb = visible_rect(hwnd)
    h, w = img.shape[:2]
    if (w, h) != (wr - wl, wb - wt_) or (w, h) == (vr - vl, vb - vt):
        return img
    x0, y0 = max(0, vl - wl), max(0, vt - wt_)
    x1, y1 = min(w, vr - wl), min(h, vb - wt_)
    if x1 - x0 < 2 or y1 - y0 < 2:      # 좌표 비정상 (이동/숨김 전환 중)
        return None
    return img[y0:y1, x0:x1]


class WgcCapture:
    """Windows Graphics Capture 창 캡처 (OBS 'Windows 10 캡처'와 같은 방식).

    GPU로 그리는 창도 잡히고 다른 창에 가려져도 영향이 없다. 프레임은 창 내용이 바뀔 때
    백그라운드 스레드로 들어오며, grab()은 가장 최근 프레임을 돌려준다.
    """

    mode = "wgc"

    def __init__(self, hwnd, min_interval_ms=30):
        from windows_capture import WindowsCapture
        self.hwnd = hwnd
        self._lock = threading.Lock()
        self._frame = None
        self._closed = False
        self._control = None
        self._pw = None             # 크기 변경 직후 예비 캡처 (PrintWindow)
        self._redraw_t = 0.0
        cap = WindowsCapture(cursor_capture=False, draw_border=False,
                             minimum_update_interval=min_interval_ms, window_hwnd=int(hwnd))

        @cap.event
        def on_frame_arrived(frame, control):
            # 버퍼는 콜백 안에서만 유효 -> 복사
            img = cv2.cvtColor(frame.frame_buffer, cv2.COLOR_BGRA2BGR)
            with self._lock:
                self._frame = img
            if self._closed:
                control.stop()

        @cap.event
        def on_closed():
            self._closed = True

        self._control = cap.start_free_threaded()

    def wait_first(self, timeout=2.0):
        t = time.perf_counter() + timeout
        while time.perf_counter() < t:
            with self._lock:
                if self._frame is not None:
                    return True
            if self._closed:
                return False
            time.sleep(0.02)
        return False

    def grab(self):
        if self._closed:
            return None
        with self._lock:
            f = self._frame
        if f is None:
            return None
        if self._stale(f):
            # 창 크기가 바뀐 직후: windows-capture는 크기 변경 직후 프레임을 버리고, 창 내용이 다시 바뀔
            # 때까지 새 프레임을 주지 않는다 (가만히 있는 카톡 창 = 옛 크기 화면에서 멈춤).
            # -> 다시 그리기를 요청해 새 크기 프레임을 받고(~40ms), 그 사이는 PrintWindow로 잡는다.
            now = time.perf_counter()
            if now - self._redraw_t > 0.1:
                self._redraw_t = now
                user32.RedrawWindow(self.hwnd, None, None, RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW)
            if self._pw is None:
                self._pw = PrintCapture(self.hwnd)
            return self._pw.grab()
        img = _crop_visible(self.hwnd, f)
        return None if img is None else img.copy()

    def _stale(self, f):
        """프레임 크기가 현재 창 크기(전체/보이는 영역 어느 쪽과도)와 다르면 True."""
        h, w = f.shape[:2]
        wl, wt_, wr, wb = window_rect(self.hwnd)
        vl, vt, vr, vb = visible_rect(self.hwnd)
        return (w, h) != (wr - wl, wb - wt_) and (w, h) != (vr - vl, vb - vt)

    def release(self):
        if self._pw is not None:
            self._pw.release()
            self._pw = None
        self._closed = True
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:  # noqa: BLE001
                pass
            self._control = None


class WindowCapture:
    """창 캡처. WGC를 우선 쓰고, 시작에 실패하면 PrintWindow로 대체한다.
    grab()은 BGR ndarray 또는 None (창이 숨겨짐/최소화/닫힘 등)."""

    def __init__(self, hwnd, prefer_wgc=True):
        self.hwnd = hwnd
        self.error = None
        self._want_wgc = prefer_wgc     # 창이 보일 때 한 번 WGC 시도
        self._impl = PrintCapture(hwnd)
        self._try_wgc()

    def _try_wgc(self):
        if not self._want_wgc or not is_visible(self.hwnd):
            return                      # 숨겨진 창이면 보일 때 다시 시도
        self._want_wgc = False
        try:
            impl = WgcCapture(self.hwnd)
            if impl.wait_first():
                self._impl.release()
                self._impl = impl
                self.error = None
            else:
                impl.release()
                self.error = "WGC 첫 프레임 없음 -> PrintWindow 사용"
        except Exception as e:  # noqa: BLE001
            self.error = f"WGC 시작 실패 ({e}) -> PrintWindow 사용"

    @property
    def mode(self):
        return self._impl.mode

    def grab(self):
        if not is_alive(self.hwnd) or not is_visible(self.hwnd):
            return None
        self._try_wgc()
        img = self._impl.grab()
        if img is None or img.size == 0 or img.shape[0] < 2 or img.shape[1] < 2:
            return None
        return img

    def release(self):
        if self._impl is not None:
            self._impl.release()

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    import sys

    wins = list_windows()
    for i, (hwnd, title, exe, size) in enumerate(wins):
        print(f"[{i}] {exe:20s} {size[0]}x{size[1]}  {title}")
    if len(sys.argv) > 1:
        hwnd = wins[int(sys.argv[1])][0]
        cap = WindowCapture(hwnd)
        print("mode", cap.mode, cap.error or "")
        ts = []
        for _ in range(20):
            s = time.perf_counter()
            f = cap.grab()
            ts.append((time.perf_counter() - s) * 1000)
            time.sleep(0.05)
        print("shape", None if f is None else f.shape, f"grab 평균 {np.mean(ts):.2f}ms",
              "visible", visible_rect(hwnd), "window", window_rect(hwnd))
        if f is not None:
            cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "wincap_test.png", f)
        cap.release()
