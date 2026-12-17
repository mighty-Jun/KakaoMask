"""마우스 포인터를 출력 화면에 다시 그리기.

캡처에는 포인터를 넣지 않는다 (글자 위에 겹치면 모양 매칭이 깨짐). 대신 마스킹이 끝난 화면 위에
현재 포인터 모양(화살표/손가락/I자 등)을 현재 위치에 그린다.

포인터 그림은 Windows가 그려 주는 그대로 재현한다: 검은 바탕과 흰 바탕에 각각 DrawIconEx로 그려
  - 보통 픽셀: 투명도 a = 1 - (흰바탕 - 검은바탕)/255, 색 = 검은바탕 / a
  - 반전 픽셀(I자 포인터 등, 아래 색을 뒤집는 픽셀): 검은 바탕에서 밝고 흰 바탕에서 어두움 -> 255 - 아래색
"""
import ctypes
import ctypes.wintypes as wt

import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

CURSOR_SHOWING = 0x1
DI_NORMAL = 0x3
GA_ROOT = 2


class CURSORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("flags", wt.DWORD), ("hCursor", wt.HANDLE), ("ptScreenPos", wt.POINT)]


class ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD), ("yHotspot", wt.DWORD),
                ("hbmMask", wt.HBITMAP), ("hbmColor", wt.HBITMAP)]


class BITMAP(ctypes.Structure):
    _fields_ = [("bmType", wt.LONG), ("bmWidth", wt.LONG), ("bmHeight", wt.LONG),
                ("bmWidthBytes", wt.LONG), ("bmPlanes", wt.WORD), ("bmBitsPixel", wt.WORD),
                ("bmBits", ctypes.c_void_p)]


class _BMI(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


user32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
user32.GetIconInfo.argtypes = [wt.HANDLE, ctypes.POINTER(ICONINFO)]
user32.DrawIconEx.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, wt.HANDLE, ctypes.c_int, ctypes.c_int,
                              wt.UINT, wt.HBRUSH, wt.UINT]
user32.WindowFromPoint.argtypes = [wt.POINT]
user32.WindowFromPoint.restype = wt.HWND
user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
user32.GetAncestor.restype = wt.HWND
gdi32.GetObjectW.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                   wt.HANDLE, wt.DWORD]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]


def cursor_state():
    """(포인터 핸들, 화면 x, 화면 y) 또는 None (숨겨짐)."""
    ci = CURSORINFO(cbSize=ctypes.sizeof(CURSORINFO))
    if not user32.GetCursorInfo(ctypes.byref(ci)) or not (ci.flags & CURSOR_SHOWING) or not ci.hCursor:
        return None
    return int(ci.hCursor), ci.ptScreenPos.x, ci.ptScreenPos.y


def _draw_on(hcur, w, h, fill):
    dc = gdi32.CreateCompatibleDC(None)
    bmi = _BMI(biSize=ctypes.sizeof(_BMI), biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
    bits = ctypes.c_void_p()
    bmp = gdi32.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old = gdi32.SelectObject(dc, bmp)
    arr = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), shape=(h, w, 4))
    arr[:] = fill
    user32.DrawIconEx(dc, 0, 0, hcur, w, h, 0, None, DI_NORMAL)
    out = arr[:, :, :3].astype(np.float32).copy()
    gdi32.SelectObject(dc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(dc)
    return out


def render_cursor(hcur):
    """포인터 핸들 -> (색 float32 HxWx3, 투명도 HxWx1, 반전 마스크 HxW bool, 핫스팟 x, y) 또는 None."""
    ii = ICONINFO()
    if not user32.GetIconInfo(hcur, ctypes.byref(ii)):
        return None
    try:
        bm = BITMAP()
        src = ii.hbmColor or ii.hbmMask
        if not src or not gdi32.GetObjectW(src, ctypes.sizeof(BITMAP), ctypes.byref(bm)):
            return None
        w, h = bm.bmWidth, bm.bmHeight
        if not ii.hbmColor:
            h //= 2                         # 흑백 포인터: 마스크 비트맵 = AND 마스크 + XOR 마스크 (세로 2배)
        hx, hy = ii.xHotspot, ii.yHotspot
    finally:
        if ii.hbmMask:
            gdi32.DeleteObject(ii.hbmMask)
        if ii.hbmColor:
            gdi32.DeleteObject(ii.hbmColor)
    if w <= 0 or h <= 0:
        return None
    blk = _draw_on(hcur, w, h, 0)
    wht = _draw_on(hcur, w, h, 255)
    diff = (wht - blk).mean(axis=2)                  # 255 = 완전 투명, 0 = 불투명, 음수 = 반전
    inv = diff < -128
    a = np.clip(1.0 - diff / 255.0, 0.0, 1.0)
    a[inv] = 0.0
    color = np.where(a[..., None] > 1e-3, blk / np.maximum(a[..., None], 1e-3), 0.0)
    return np.clip(color, 0, 255), a[..., None], inv, hx, hy


class CursorOverlay:
    """출력 화면(대상 창의 보이는 영역 기준 좌표)에 현재 마우스 포인터를 그린다."""

    def __init__(self):
        self._cache = {}

    def _shape(self, hcur):
        if hcur not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[hcur] = render_cursor(hcur)
        return self._cache[hcur]

    def position(self, hwnd, origin):
        """(포인터 핸들, 이미지 x, 이미지 y) - 포인터가 대상 창 위에 있을 때만, 아니면 None.
        origin = 캡처 이미지 (0,0)의 화면 좌표 (보이는 영역 좌상단)."""
        st = cursor_state()
        if st is None:
            return None
        hcur, sx, sy = st
        under = user32.WindowFromPoint(wt.POINT(sx, sy))
        if not under or user32.GetAncestor(under, GA_ROOT) != hwnd:
            return None                      # 다른 창 위 (대상 창이 가려진 곳 포함)
        return hcur, sx - origin[0], sy - origin[1]

    def draw(self, img, hcur, x, y):
        """img(BGR uint8) 사본에 포인터를 그려 반환 (포인터 모양을 못 얻으면 원본)."""
        shp = self._shape(hcur)
        if shp is None:
            return img
        color, a, inv, hx, hy = shp
        h, w = a.shape[:2]
        x0, y0 = x - hx, y - hy
        H, W = img.shape[:2]
        ax0, ay0 = max(0, x0), max(0, y0)
        ax1, ay1 = min(W, x0 + w), min(H, y0 + h)
        if ax1 <= ax0 or ay1 <= ay0:
            return img
        out = img.copy()
        sl = (slice(ay0 - y0, ay1 - y0), slice(ax0 - x0, ax1 - x0))
        roi = out[ay0:ay1, ax0:ax1].astype(np.float32)
        aa = a[sl]
        roi = roi * (1.0 - aa) + color[sl] * aa
        m = inv[sl]
        roi[m] = 255.0 - roi[m]
        out[ay0:ay1, ax0:ax1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
        return out
