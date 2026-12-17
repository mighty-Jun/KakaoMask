"""잘린 줄 검증: 채팅 목록의 위/아래 경계를 1px씩 옮기며, 경계에 걸려 잘린 줄이 전부 가려지는지 확인.

줄 간격은 가장 빽빽한 경우(셀 높이)로 두고, 받침과 영문 내림(g y j p q) 글자를 섞는다.
"""
import random
import unittest

import numpy as np

from synth import BUBBLE_BG, CHAT_BG, FACE, gdi_render
from glyph_engine import edge_boxes


def make(px, color, nlines=4):
    """-> (이미지, 줄마다 글자 픽셀의 절대 좌표 [y, x])"""
    bg = BUBBLE_BG[color]
    pad = px
    cell = gdi_render.extent(" ", FACE, px)[1]
    img = np.full((100 + nlines * cell + 2 * pad, 380, 3), CHAT_BG, np.uint8)
    bx, by, bw = 80, 40, 14 * px + 2 * pad
    img[by:by + nlines * cell + 2 * pad, bx:bx + bw] = bg
    lines = []
    for i in range(nlines):
        pool = [chr(random.randint(0xAC00, 0xD7A3)) for _ in range(5)] + list("gyjpq|[]")
        r = gdi_render.render("".join(random.choice(pool) for _ in range(12)), FACE, px, bg=bg)
        ink = np.any(r != np.array(bg, np.uint8), axis=2)
        ty, tx = by + pad + i * cell - px, bx + pad - px       # render()의 펜 원점은 (px, px)
        w = min(r.shape[1], bw - 2 * pad + px)
        sub = img[ty:ty + r.shape[0], tx:tx + w]
        m = ink[:sub.shape[0], :w]
        sub[m] = r[:sub.shape[0], :w][m]
        lines.append(np.argwhere(m) + [ty, tx])
    return img, lines


class CutLines(unittest.TestCase):
    def test_no_visible_pixel_of_a_cut_line(self):
        random.seed(1)
        tested = 0
        for px in (12, 15, 18):
            for color in BUBBLE_BG:
                img, lines = make(px, color)
                H = img.shape[0]
                for cut in range(30, H - 30):
                    for side in ("top", "bottom"):
                        rect = (0, cut, 380, H) if side == "top" else (0, 0, 380, cut)
                        boxes = edge_boxes(img, rect, 18)
                        for pts in lines:
                            ys = pts[:, 0]
                            if not ys.min() < cut <= ys.max():
                                continue                       # 경계에 걸치지 않은 줄
                            tested += 1
                            vis = pts[ys >= cut] if side == "top" else pts[ys < cut]
                            cov = np.zeros(len(vis), bool)
                            for a, b, c, d in boxes:
                                cov |= (vis[:, 1] >= a) & (vis[:, 1] < c) & (vis[:, 0] >= b) & (vis[:, 0] < d)
                            self.assertTrue(cov.all(), (px, color, side, cut))
        print(f"잘린 줄 {tested}개 검사")
        self.assertGreater(tested, 500)


if __name__ == "__main__":
    unittest.main()
