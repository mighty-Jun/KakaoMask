"""설치된 한글 글꼴 목록 (카톡 말풍선 글꼴 선택용).

카톡 PC의 말풍선 글꼴 기본값은 시스템 기본 글꼴(맑은 고딕). 카톡에서 다른 글꼴로 바꾸면 카톡을
다시 시작해야 적용되므로, 사용자가 KakaoMask에서도 같은 글꼴을 골라 주면 그 글꼴로 글자 사전을 만든다.
"""
import ctypes
import ctypes.wintypes as wt

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32

HANGUL_CHARSET = 129
DEFAULT_FONT = "맑은 고딕"          # = "Malgun Gothic"


class LOGFONTW(ctypes.Structure):
    _fields_ = [("lfHeight", wt.LONG), ("lfWidth", wt.LONG), ("lfEscapement", wt.LONG),
                ("lfOrientation", wt.LONG), ("lfWeight", wt.LONG), ("lfItalic", wt.BYTE),
                ("lfUnderline", wt.BYTE), ("lfStrikeOut", wt.BYTE), ("lfCharSet", wt.BYTE),
                ("lfOutPrecision", wt.BYTE), ("lfClipPrecision", wt.BYTE), ("lfQuality", wt.BYTE),
                ("lfPitchAndFamily", wt.BYTE), ("lfFaceName", wt.WCHAR * 32)]


_ENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(LOGFONTW), ctypes.c_void_p, wt.DWORD, wt.LPARAM)


def hangul_fonts():
    """설치된 한글 글꼴 이름 목록 (세로쓰기용 '@' 글꼴 제외, 맑은 고딕 먼저)."""
    names = set()

    def cb(lf, _tm, _type, _lp):
        n = lf.contents.lfFaceName
        if n and not n.startswith("@"):
            names.add(n)
        return 1

    lf = LOGFONTW()
    lf.lfCharSet = HANGUL_CHARSET
    hdc = user32.GetDC(None)
    try:
        gdi32.EnumFontFamiliesExW(hdc, ctypes.byref(lf), _ENUMPROC(cb), 0, 0)
    finally:
        user32.ReleaseDC(None, hdc)
    return sorted(names, key=lambda n: (n != DEFAULT_FONT, n.lower()))
