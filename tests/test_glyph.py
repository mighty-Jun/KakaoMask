"""글자 모양 매칭 검증: 합성 채팅 화면에서 키워드를 정확한 위치에서, 정확한 횟수만큼 찾는지."""
import unittest

import numpy as np

from synth import BUBBLE_BG, FACE, chat, gdi_render
from glyph_engine import SELECTION_BG, GlyphMatcher
from masking import MASK_STYLES, apply_mask


def find(messages, keywords, px=15):
    img, lines = chat(messages, px=px)
    return img, lines, GlyphMatcher(keywords).find(img)


class GlyphMatching(unittest.TestCase):
    def test_every_size_and_bubble(self):
        for px in (12, 15, 18):
            for color in BUBBLE_BG:
                with self.subTest(px=px, color=color):
                    _, lines, rects = find([(color, ["새 비밀번호 알려줘"])], ["비밀번호"], px)
                    self.assertEqual(len(rects), 1)
                    # 상자가 키워드 글자를 덮고, 옆 글자까지 크게 번지지 않는다
                    x = lines[0][1] + gdi_render.extent("새 ", FACE, px)[0]
                    w = gdi_render.extent("비밀번호", FACE, px)[0]
                    self.assertAlmostEqual(rects[0][0], x, delta=3)
                    self.assertAlmostEqual(rects[0][2], x + w, delta=3)

    def test_similar_words_are_not_matched(self):
        _, _, rects = find([("white", ["비밀변호 비밀 번호판 비밀번"])], ["비밀번호"])
        self.assertEqual(rects, [])

    def test_spacing_is_exact(self):
        msgs = [("white", ["계좌번호"]), ("yellow", ["계좌 번호"])]
        for kw in ("계좌번호", "계좌 번호"):
            with self.subTest(kw=kw):
                self.assertEqual(len(find(msgs, [kw])[2]), 1)

    def test_keyword_split_by_line_break(self):
        _, _, rects = find([("yellow", ["내일까지 새 비밀", "번호 보내 줘"])], ["비밀번호"])
        self.assertEqual(len(rects), 2)              # 줄마다 상자 하나

    def test_many_occurrences(self):
        msgs = [("white", ["비밀번호 비밀번호"]), ("yellow", ["계좌번호와 비밀번호"])]
        rects = find(msgs, ["비밀번호", "계좌번호"])[2]
        self.assertEqual(sorted(r[4] for r in rects), ["계좌번호"] + ["비밀번호"] * 3)

    def test_drag_selected_text(self):
        """드래그로 선택해 배경색이 바뀐 글자도 찾는다."""
        for sel, base in list(SELECTION_BG.items())[:2]:
            with self.subTest(sel=sel):
                color = next(k for k, v in BUBBLE_BG.items() if v == base)
                img, lines = chat([(color, ["비밀번호"])])
                _, x, y = lines[0]
                w, h = gdi_render.extent("비밀번호", FACE, 15)
                r = gdi_render.render("비밀번호", FACE, 15, bg=sel)
                img[y:y + h, x:x + w] = r[15:15 + h, 15:15 + w]
                self.assertEqual(len(GlyphMatcher(["비밀번호"]).find(img)), 1)

    def test_masked_output_has_no_keyword_left(self):
        for style in MASK_STYLES:
            with self.subTest(style=style):
                img, _, rects = find([("white", ["비밀번호는 1234"])], ["비밀번호"])
                out = apply_mask(img.copy(), rects, style)
                self.assertFalse(np.array_equal(out, img))
                self.assertEqual(GlyphMatcher(["비밀번호"]).find(out), [])


if __name__ == "__main__":
    unittest.main()
