"""Windows GDI로 글자를 직접 그리기 (카톡 렌더링 재현 시험용).

render(text, face, px, quality, fg, bg) -> BGR ndarray (글자 주변 여백 포함)
"""
import ctypes
import ctypes.wintypes as wt

import numpy as np

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32

gdi32.CreateFontW.restype = wt.HFONT
gdi32.CreateFontW.argtypes = [ctypes.c_int] * 5 + [wt.DWORD] * 8 + [wt.LPCWSTR]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT,
                                   ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.SetTextColor.argtypes = [wt.HDC, wt.DWORD]
gdi32.SetBkColor.argtypes = [wt.HDC, wt.DWORD]
gdi32.SetBkMode.argtypes = [wt.HDC, ctypes.c_int]
gdi32.ExtTextOutW.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, wt.UINT, ctypes.c_void_p,
                              wt.LPCWSTR, wt.UINT, ctypes.c_void_p]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]

ANTIALIASED_QUALITY, CLEARTYPE_QUALITY, CLEARTYPE_NATURAL_QUALITY = 4, 5, 6
ETO_OPAQUE = 2


class _BMI(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def _rgb(bgr):
    b, g, r = bgr
    return r | (g << 8) | (b << 16)


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wt.LONG), ("cy", wt.LONG)]


gdi32.GetTextExtentPoint32W.argtypes = [wt.HDC, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(_SIZE)]


def extent(text, face="Malgun Gothic", px=12, quality=CLEARTYPE_QUALITY, weight=400):
    """GDI가 text를 그릴 때의 가로 이동량(advance 합)과 셀 높이 (픽셀)."""
    dc = gdi32.CreateCompatibleDC(None)
    font = gdi32.CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, quality, 0, face)
    old = gdi32.SelectObject(dc, font)
    sz = _SIZE()
    gdi32.GetTextExtentPoint32W(dc, text, len(text), ctypes.byref(sz))
    gdi32.SelectObject(dc, old)
    gdi32.DeleteObject(font)
    gdi32.DeleteDC(dc)
    return sz.cx, sz.cy


def render(text, face="Malgun Gothic", px=12, quality=CLEARTYPE_QUALITY, weight=400,
           fg=(0, 0, 0), bg=(0, 229, 254), size=(None, None)):
    W = size[0] or px * (len(text) + 2)
    H = size[1] or px * 3
    dc = gdi32.CreateCompatibleDC(None)
    bmi = _BMI()
    bmi.biSize = ctypes.sizeof(_BMI)
    bmi.biWidth, bmi.biHeight, bmi.biPlanes, bmi.biBitCount = W, -H, 1, 32
    bits = ctypes.c_void_p()
    bmp = gdi32.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old_bmp = gdi32.SelectObject(dc, bmp)
    font = gdi32.CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, quality, 0, face)
    old_font = gdi32.SelectObject(dc, font)
    gdi32.SetTextColor(dc, _rgb(fg))
    gdi32.SetBkColor(dc, _rgb(bg))
    rc = wt.RECT(0, 0, W, H)
    gdi32.ExtTextOutW(dc, px, px, ETO_OPAQUE, ctypes.byref(rc), text, len(text), None)
    arr = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), shape=(H, W, 4))
    out = arr[:, :, :3].copy()
    gdi32.SelectObject(dc, old_font)
    gdi32.SelectObject(dc, old_bmp)
    gdi32.DeleteObject(font)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(dc)
    return out


def render_many(texts, face="Malgun Gothic", px=12, quality=CLEARTYPE_QUALITY, weight=400,
                fg=(0, 0, 0), bg=(0, 229, 254)):
    """render()를 여러 문자열에 대해 한 번에 (글꼴/DC를 한 번만 만들어서 빠름).
    각 결과는 render(t, ...)와 픽셀이 같다 (크기 = px*(len+2) x px*3, 펜 원점 (px, px)).
    반환: (그림 목록, 가로 이동량 목록, 셀 높이)"""
    texts = list(texts)
    W = px * (max((len(t) for t in texts), default=1) + 2)
    H = px * 3
    dc = gdi32.CreateCompatibleDC(None)
    bmi = _BMI()
    bmi.biSize = ctypes.sizeof(_BMI)
    bmi.biWidth, bmi.biHeight, bmi.biPlanes, bmi.biBitCount = W, -H, 1, 32
    bits = ctypes.c_void_p()
    bmp = gdi32.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old_bmp = gdi32.SelectObject(dc, bmp)
    font = gdi32.CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, quality, 0, face)
    old_font = gdi32.SelectObject(dc, font)
    gdi32.SetTextColor(dc, _rgb(fg))
    gdi32.SetBkColor(dc, _rgb(bg))
    arr = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), shape=(H, W, 4))
    imgs, advs, cell_h = [], [], 0
    sz = _SIZE()
    for t in texts:
        w = px * (len(t) + 2)
        rc = wt.RECT(0, 0, W, H)
        gdi32.ExtTextOutW(dc, px, px, ETO_OPAQUE, ctypes.byref(rc), t, len(t), None)
        imgs.append(arr[:, :w, :3].copy())
        gdi32.GetTextExtentPoint32W(dc, t, len(t), ctypes.byref(sz))
        advs.append(sz.cx)
        cell_h = sz.cy
    gdi32.SelectObject(dc, old_font)
    gdi32.SelectObject(dc, old_bmp)
    gdi32.DeleteObject(font)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(dc)
    return imgs, advs, cell_h
