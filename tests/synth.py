"""합성 채팅 화면 만들기. 실제 대화 캡처 없이 테스트/속도 측정/예시 이미지에 쓴다.

카카오톡이 말풍선 글자를 그리는 방식(Windows GDI, 맑은 고딕, ClearType)으로 글자를 직접 그린다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gdi_render  # noqa: E402
from glyph_engine import BUBBLE_BG, FACE  # noqa: E402

CHAT_BG = (224, 206, 186)      # 채팅방 배경 (BGR)


def draw_text(img, x, y, text, px, bg):
    """펜 원점 (x, y)에 글자를 그린다. 배경색 픽셀은 덮어쓰지 않는다."""
    r = gdi_render.render(text, FACE, px, gdi_render.CLEARTYPE_QUALITY, bg=bg)
    ink = np.any(r != np.array(bg, np.uint8), axis=2)
    ys, xs = np.nonzero(ink)
    img[y - px + ys, x - px + xs] = r[ys, xs]


def chat(messages, width=380, px=15, height=None):
    """messages: [(말풍선 "yellow"/"white", [줄, ...])] -> (이미지, [(글, x, y)] 줄별 펜 원점)"""
    cell = gdi_render.extent(" ", FACE, px)[1]
    line_h = int(px * 1.5)
    pad, gap = px, px
    need = gap + sum(line_h * (len(ls) - 1) + cell + 2 * pad + gap for _, ls in messages)
    img = np.full((height or need, width, 3), CHAT_BG, np.uint8)
    y, lines = gap, []
    for color, texts in messages:
        bg = BUBBLE_BG[color]
        w = max(gdi_render.extent(t, FACE, px)[0] for t in texts) + 2 * pad
        h = line_h * (len(texts) - 1) + cell + 2 * pad
        x = width - w - gap if color == "yellow" else gap
        assert x >= 0 and y + h <= img.shape[0], "글이 화면보다 큼"
        img[y:y + h, x:x + w] = bg
        for i, t in enumerate(texts):
            pos = (x + pad, y + pad + i * line_h)
            draw_text(img, *pos, t, px, bg)
            lines.append((t, *pos))
        y += h + gap
    return img, lines
