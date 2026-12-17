"""글자 모양 매칭 엔진: 카톡 말풍선 글자를 OCR 없이 픽셀 완전 일치로 찾는다.

근거 (0단계 검증, 2026-11-12):
  카톡 PC 말풍선 한글 = Windows GDI '맑은 고딕' + ClearType.
  글자 배율 100% = 12px, 125% = 15px, 150% = 18px. 같은 글자는 위치/앞뒤 글자와 무관하게 항상 같은 픽셀.
  노란 말풍선(254,229,0)·흰 말풍선(255,255,255) 모두 배경색만 바꿔 그리면 픽셀 완전 일치.

동작
  1) 사전: 키워드의 각 음절을 GDI로 직접 그려 템플릿 생성 (배율 x 배경색별)
  2) 검색: 화면의 6픽셀 구간을 64비트 해시로 바꿔 정렬하고, 템플릿의 해시를 이진 탐색 -> 후보만 전체 비교
  3) 연결: 음절 원점(펜 위치)이 정확히 advance(+공백 0~2칸)만큼 떨어지면 같은 줄로 연결,
           줄 끝 음절 -> 다음 줄 첫 음절은 줄바꿈으로 연결
  4) 결과: 키워드를 이루는 음절들의 정확한 글자 상자
"""
from dataclasses import dataclass

import cv2
import numpy as np

import gdi_render

FACE = "Malgun Gothic"
BUBBLE_BG = {"yellow": (0, 229, 254), "white": (255, 255, 255)}     # BGR, 말풍선 배경
# 드래그 선택 강조색 -> 원래 말풍선색 (흰 말풍선 선택 = 하늘색, 노란 말풍선 선택 = 연두색.
# 카톡 창 활성/비활성과 무관하게 같은 색, 2026-11-12 확인). 선택된 글자는 같은 GDI 글자를 이 배경에 그린 것.
SELECTION_BG = {(241, 199, 157): BUBBLE_BG["white"], (88, 183, 156): BUBBLE_BG["yellow"],
                (239, 202, 155): BUBBLE_BG["white"]}     # 마지막 = 입력창(RICHEDIT) 선택색
SCALE_PX = {80: 10, 90: 11, 100: 12, 110: 13, 125: 15, 150: 18, 175: 21, 200: 24}
# 답장 말풍선 머리글('○○에게 답장') = 본문 9pt보다 작은 8pt 검정 글씨. 150%=16px 실측, 100/125%는 8pt 환산값.
HEADER_PX = {100: 11, 125: 13, 150: 16}
DARK = 128      # 글자(검정) 픽셀 판정용 밝기


@dataclass
class Template:
    ch: str
    px: int
    bg: str
    img: np.ndarray        # (h, w, 3) 글자 상자 (배경 포함)
    cmp: np.ndarray        # (h, w) 비교할 픽셀 (테두리 열의 배경 픽셀은 이웃 글자 번짐 가능성 때문에 제외)
    ox: int                # 펜 원점 -> 글자 상자 좌상단 오프셋
    oy: int
    anchor_row: int
    anchor_x0: int
    anchor: bytes          # 특징 행의 픽셀 바이트열 (검색 키)
    adv: int               # 가로 이동량
    key: object = None     # 검색 키: 가장 특징적인 KEY_PX 픽셀 구간의 64비트 해시 (_pixel_keys). 없으면 None
    key_x: int = 0         # 그 구간의 글자 상자 내 위치
    key_y: int = 0


KEY_PX = 6                  # 검색 키 = 가로로 연속한 픽셀 수
_KEY_MUL = [np.uint64(m) for m in (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                                   0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)]


def _packed(img):
    """(h, w, 3) uint8 -> (h, w) uint64 (B | G<<8 | R<<16)."""
    a = img.astype(np.uint64)
    return a[..., 0] | (a[..., 1] << np.uint64(8)) | (a[..., 2] << np.uint64(16))


def _pixel_keys(p):
    """(h, w) packed -> (h, w-KEY_PX+1) 각 위치에서 오른쪽으로 KEY_PX 픽셀의 64비트 해시.
    (해시 충돌은 이후 픽셀 완전 비교로 걸러지므로 정확도와 무관)"""
    w = p.shape[1] - KEY_PX + 1
    k = p[:, 0:w] * _KEY_MUL[0]
    for i in range(1, KEY_PX):
        k ^= p[:, i:i + w] * _KEY_MUL[i]
    return k


def _make_template(ch, px, bg_name, face=FACE, img=None, adv=None):
    """img/adv: 미리 그린 그림과 가로 이동량 (gdi_render.render_many). 없으면 여기서 그린다."""
    bg = BUBBLE_BG[bg_name]
    if img is None:
        img = gdi_render.render(ch, face, px, gdi_render.CLEARTYPE_QUALITY, bg=bg)
    ink = np.any(img != np.array(bg, np.uint8), axis=2)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    t = img[y0:y1, x0:x1].copy()
    tink = ink[y0:y1, x0:x1]
    h, w = tink.shape
    cmp = tink.copy()
    cmp[:, 1:w - 1] = True                  # 안쪽 열은 배경까지 전부 비교
    # 특징 행(검색 키): 테두리 열을 뺀 구간에서 '색이 바뀌는 횟수'가 가장 많은 행.
    # (검정만 이어진 가로획 행은 화면의 모든 가로획과 일치해 후보가 폭증하므로 피한다)
    ax0, ax1 = (1, w - 1) if w > 2 else (0, w)
    pk = _packed(t).astype(np.int64)                     # (h, w) 픽셀 하나 = 정수 하나
    seg = pk[:, ax0:ax1]
    changes = (np.diff(seg, axis=1) != 0).sum(axis=1)
    distinct = 1 + (np.diff(np.sort(seg, axis=1), axis=1) != 0).sum(axis=1)
    r = int(np.argmax(changes * 1000 + distinct))       # (changes, distinct) 최대인 첫 행
    # 검색 키는 글자 픽셀로 시작하고 끝나게 자른다. 배경 픽셀(흰색 FF...)로 시작/끝나면 말풍선 안의
    # 같은 배경 위에서 bytes.find가 거의 모든 위치를 길게 비교해 템플릿당 ~1ms로 느려진다.
    inkc = np.nonzero(tink[r, ax0:ax1])[0]
    if len(inkc):
        ax0, ax1 = ax0 + int(inkc[0]), ax0 + int(inkc[-1]) + 1
    if adv is None:
        adv, _ = gdi_render.extent(ch, face, px)
    # 검색 키 구간: 안쪽 열(전부 비교되는 열)에서 글자 픽셀로 시작하는 KEY_PX 픽셀 중
    # 서로 다른 색이 가장 많은 구간 (흔한 '획 가장자리' 패턴이면 후보가 수천 개로 늘어 느려짐)
    key, key_x, key_y = None, 0, 0
    ns = w - 1 - KEY_PX                                  # 시작 열 s = 1 .. ns
    if ns >= 1:
        win = np.lib.stride_tricks.sliding_window_view(pk[:, 1:ns + KEY_PX], KEY_PX, axis=1)  # (h, ns, K)
        dist = 1 + (np.diff(np.sort(win, axis=2), axis=2) != 0).sum(axis=2)
        chg = (np.diff(win, axis=2) != 0).sum(axis=2)
        score = np.where(tink[:, 1:ns + 1], dist * 100 + chg, -1)   # 글자 픽셀에서 시작하는 구간만
        i = int(np.argmax(score))                         # (서로 다른 색 수, 바뀜 수) 최대인 첫 구간
        if score.flat[i] >= 0:
            key_y, key_x = divmod(i, ns)
            key_x += 1
            key = _pixel_keys(_packed(t[key_y:key_y + 1, key_x:key_x + KEY_PX]))[0, 0]
    # render()는 펜 원점을 (px, px)에 둔다
    return Template(ch, px, bg_name, t, cmp, int(x0 - px), int(y0 - px), r, ax0,
                    t[r, ax0:ax1].tobytes(), adv, key, key_x, key_y)


def _parse_keyword(k):
    """키워드 -> (표시용 문자열, 공백 뺀 글자들, 글자 사이 공백 수 tuple).
    띄어쓰기는 정확히 지킨다: '교수'는 '교 수'와 일치하지 않고, '예비 신랑'은 '예비 신랑'과만 일치.
    (여러 칸 공백은 한 칸으로 취급)"""
    words = k.split()
    if not words:
        return None
    chars = "".join(words)
    gaps = [0] * len(chars)
    i = 0
    for w in words[:-1]:
        i += len(w)
        gaps[i] = 1                       # 이 글자 앞에 공백 한 칸
    return " ".join(words), chars, tuple(gaps)


class GlyphMatcher:
    def __init__(self, keywords, scales=(100, 125, 150), bgs=("yellow", "white"), face=FACE, header=True):
        self.face = face                   # 카톡 말풍선 글꼴 (기본 = 시스템 기본 글꼴 = 맑은 고딕)
        self.specs = [s for s in map(_parse_keyword, keywords) if s]
        self.keywords = [s[0] for s in self.specs]
        self.pxs = sorted({SCALE_PX[s] for s in scales} |
                          ({HEADER_PX[s] for s in scales if s in HEADER_PX} if header else set()))
        self.bgs = list(bgs)
        self.tpl = {}                      # (ch, px, bg) -> Template
        self.space = {}                    # px -> 공백 advance
        chars = sorted({c for s in self.specs for c in s[1]})
        for px in self.pxs:
            self.space[px] = gdi_render.extent(" ", face, px)[0]
            # 흰 배경에만 그리고, 다른 배경은 단계 값 변환으로 만든다 (GDI 직접 그림과 픽셀 완전 일치 확인,
            # 다른 글꼴은 첫 그리기가 글자당 ~0.65ms라 그리기 횟수가 곧 속도)
            wimgs, advs, _ = gdi_render.render_many(chars, face, px, gdi_render.CLEARTYPE_QUALITY,
                                                    bg=BUBBLE_BG["white"])
            for bg in self.bgs:
                for ch, im, adv in zip(chars, wimgs, advs):
                    im = _from_white(im, BUBBLE_BG[bg])
                    if im is None:                        # 변환 불가 픽셀(예외) -> 직접 그림
                        im = gdi_render.render(ch, face, px, gdi_render.CLEARTYPE_QUALITY, bg=BUBBLE_BG[bg])
                    t = _make_template(ch, px, bg, face, im, adv)
                    if t is not None:
                        self.tpl[(ch, px, bg)] = t

    # ---------------------------------------------------------- 검색
    @staticmethod
    def _verify(img, x, y, t, relax, bg):
        """글자 상자 좌상단 (x, y)에서 템플릿 t와 픽셀 완전 일치인지.
        relax: 선택 경계 완화 마스크 (unselect_ex). 그 안에서는 글자 자리에 배경만 있는 픽셀을 허용."""
        H, W = img.shape[:2]
        h, w = t.cmp.shape
        if not (0 <= x and x + w <= W and 0 <= y and y + h <= H):
            return False
        win = img[y:y + h, x:x + w]
        bad = ~(win == t.img).all(axis=2) & t.cmp
        if not bad.any():
            return True
        if relax is None:
            return False
        # 선택 경계에서 잘려 안 그려진 가장자리 픽셀(= 배경)만 틀렸으면 일치로 본다
        ok = relax[y:y + h, x:x + w] & (win == bg).all(axis=2)
        return not (bad & ~ok).any()

    def _find_bytes(self, buf, img, t, relax, bg):
        """(예비) 특징 행이 짧은 템플릿: 바이트열 검색."""
        row_bytes = img.shape[1] * 3
        out = []
        pos = buf.find(t.anchor)
        while pos != -1:
            if pos % 3 == 0:
                y, xb = divmod(pos, row_bytes)
                x, y = xb // 3 - t.anchor_x0, y - t.anchor_row
                if self._verify(img, x, y, t, relax, bg):
                    out.append((x - t.ox, y - t.oy))
            pos = buf.find(t.anchor, pos + 1)
        return out

    def find_glyphs(self, img, relax=None):
        """{(ch, px, bg): [펜 원점]} 키워드 음절이 화면에 나타난 위치.

        속도 (화면 해시는 프레임당 한 번만 계산. 탐색 횟수는 템플릿 수에 비례):
          1) 그 배경색(말풍선) 덩어리 영역만 본다
          2) 영역 안 '글자 픽셀로 시작하는 모든 위치'의 6픽셀 키를 한 번 계산해 정렬
          3) 템플릿마다 자기 특징 행 키를 이진 탐색 -> 후보만 픽셀 완전 비교"""
        img = np.ascontiguousarray(img)
        out = {k: [] for k in self.tpl}
        for bg in self.bgs:
            tpls = [(k, t) for k, t in self.tpl.items() if k[2] == bg]
            if not tpls:
                continue
            bgc = np.array(BUBBLE_BG[bg], np.uint8)
            bgp = _packed(bgc.reshape(1, 1, 3))[0, 0]
            for x0, y0, x1, y1 in _bg_regions(img, BUBBLE_BG[bg], min(self.pxs)):
                sub = snap_levels(img[y0:y1, x0:x1], bgc)
                rsub = None if relax is None else relax[y0:y1, x0:x1]
                if sub.shape[1] < KEY_PX:
                    continue
                p = _packed(sub)
                keys = _pixel_keys(p)
                valid = p[:, :keys.shape[1]] != bgp            # 글자 픽셀에서 시작하는 위치만
                ys, xs = np.nonzero(valid)
                kv = keys[ys, xs]
                order = np.argsort(kv)
                kv, ys, xs = kv[order], ys[order], xs[order]
                buf = None
                for k, t in tpls:
                    if t.key is None:
                        if buf is None:
                            buf = np.ascontiguousarray(sub).tobytes()
                        found = self._find_bytes(buf, sub, t, rsub, bgc)
                    else:
                        lo = np.searchsorted(kv, t.key, "left")
                        hi = np.searchsorted(kv, t.key, "right")
                        found = []
                        for i in range(lo, hi):
                            x, y = int(xs[i]) - t.key_x, int(ys[i]) - t.key_y
                            if self._verify(sub, x, y, t, rsub, bgc):
                                found.append((x - t.ox, y - t.oy))
                    out[k] += [(x + x0, y + y0) for x, y in found]
        return out

    # ---------------------------------------------------------- 연결
    def _is_line_edge(self, img, x, y, px, side):
        """펜 원점 (x, y) 글자의 왼쪽(side=-1)/오른쪽(+1)에 같은 줄 글자가 없는지 (줄 시작/끝)."""
        H, W = img.shape[:2]
        ya, yb = max(0, y), min(H, y + int(px * 1.4))
        if side < 0:
            xa, xb = max(0, x - px), max(0, x - 1)
        else:
            xa, xb = min(W, x + px + 1), min(W, x + 2 * px)
        if xb <= xa or yb <= ya:
            return True
        # 검정 글자 = 세 채널이 모두 어두움 (노랑은 B=0이라 min으로 보면 글자로 오판)
        return not (img[ya:yb, xa:xb].max(axis=2) < DARK).any()

    def find(self, img):
        """키워드 위치 -> [(x0, y0, x1, y1, keyword)] 글자 상자 단위 마스크 (줄별로 묶음).
        드래그 선택된 부분은 먼저 원래 말풍선색으로 되돌린다 (unselect). 음절마다 배경이 달라도 된다."""
        img, relax = unselect_ex(undim(img))
        hits = self.find_glyphs(img, relax)
        rects = []
        for kw, chars, gaps in self.specs:
            for px in self.pxs:
                keys, sets = [], []
                for c in chars:
                    ks = [(c, px, bg) for bg in self.bgs if (c, px, bg) in self.tpl]
                    pts = set()
                    for k in ks:
                        pts.update(hits[k])
                    if not pts:
                        break
                    keys.append(ks[0])      # 크기/advance는 배경과 무관 -> 대표 템플릿
                    sets.append(pts)
                else:
                    for start in sets[0]:
                        chain = self._chain(gaps, keys, sets, start, px, img)
                        if chain:
                            rects += self._chain_rects(kw, keys, chain)
        return _dedup(rects)

    def _chain(self, gaps, keys, sets, start, px, img):
        """음절 연결. 같은 줄: 키워드의 띄어쓰기와 정확히 같은 간격일 때만 (붙여 쓴 키워드는 '교 수' 불일치).
        줄바꿈: 띄어쓰기와 무관하게 연결 (줄 끝 공백은 화면에 안 보여 구분 불가 -> 안전하게 가림)."""
        pts = [start]
        for i in range(1, len(keys)):
            x, y = pts[-1]
            adv = self.tpl[keys[i - 1]].adv
            nxt = None
            cand = (x + adv + gaps[i] * self.space[px], y)
            if cand in sets[i]:
                nxt = cand
            if nxt is None and self._is_line_edge(img, x, y, px, +1):
                # 줄바꿈: 다음 줄(줄 간격 1.2~1.9em)에서 줄 시작 위치인 같은 글자
                for (cx, cy) in sets[i]:
                    if 1.2 * px <= cy - y <= 1.9 * px and cx < x and \
                            self._is_line_edge(img, cx, cy, px, -1):
                        nxt = (cx, cy)
                        break
            if nxt is None:
                return None
            pts.append(nxt)
        return pts

    def _chain_rects(self, kw, keys, pts):
        """연결된 음절들 -> 줄별 상자 (+1px 여유)."""
        boxes = []
        for k, (x, y) in zip(keys, pts):
            t = self.tpl[k]
            h, w = t.cmp.shape
            boxes.append((x + t.ox - 1, y + t.oy - 1, x + t.ox + w + 1, y + t.oy + h + 1, y))
        out = []
        for line_y in sorted({b[4] for b in boxes}):
            bs = [b for b in boxes if b[4] == line_y]
            out.append((min(b[0] for b in bs), min(b[1] for b in bs),
                        max(b[2] for b in bs), max(b[3] for b in bs), kw))
        return out


def _bg_regions(img, color, px, margin=2):
    """색이 정확히 color인 덩어리(말풍선, 입력창 등)의 사각형 [(x0, y0, x1, y1)].
    글자 한 줄도 못 들어갈 만큼 작은 덩어리(이미지 속 흰 점 등)는 제외."""
    H, W = img.shape[:2]
    col = np.array(color, np.uint8)
    mask = cv2.inRange(img, col, col)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for x, y, w, h, area in stats[1:]:
        if w < px or h < px or area < px * px:
            continue
        out.append((max(0, x - margin), max(0, y - margin), min(W, x + w + margin), min(H, y + h + margin)))
    return out


# 말풍선 안의 검정 외 글자색 (BGR): 답장 말풍선의 인용문 (본문과 같은 크기, 회색).
# 노란 말풍선 위 (19,133,146), 흰 말풍선 위 (118,118,118) (2026-11-12 둘 다 실측, 18px로 픽셀 완전 일치)
ALT_FG = {BUBBLE_BG["yellow"]: [(19, 133, 146)], BUBBLE_BG["white"]: [(118, 118, 118)]}

_LEVELS = {}


def _gdi_ladder(bg, fg):
    """배경 bg 위 글자색 fg ClearType 픽셀의 채널별 값 7단계 (GDI 실측).
    인덱스 j = 배경 비율 (0 = 글자색 그대로, 6 = 배경): 값 = fg + (bg - fg) x j/6.
    반올림 방식이 렌더러마다 1씩 다를 수 있어(예: 43/128 vs 42/127) 템플릿과 같은 GDI 값을 기준으로 삼는다."""
    bg, fg = tuple(int(v) for v in bg), tuple(int(v) for v in fg)
    if (bg, fg) not in _LEVELS:
        txt = "".join(chr(c) for c in range(0xAC00, 0xD7A4, 97)) + "abcgjpqy0123456789?!ㅋㅎ"
        rs = [gdi_render.render(txt, FACE, px, gdi_render.CLEARTYPE_QUALITY, fg=fg, bg=bg) for px in (12, 18)]
        lv = []
        for c in range(3):
            d = bg[c] - fg[c]
            if d == 0:
                lv.append([bg[c]] * 7)
                continue
            row = [round(fg[c] + d * j / 6) for j in range(7)]     # 이론값, 실측으로 덮어씀
            for v in {v for r in rs for v in r[..., c].ravel().tolist()}:
                row[min(6, max(0, round((v - fg[c]) * 6 / d)))] = v
            lv.append(row)
        _LEVELS[(bg, fg)] = lv
    return _LEVELS[(bg, fg)]


def _gdi_levels(bg):
    """배경 bg 위 검정 글자 픽셀의 채널별 값 7단계 (값 = 배경 x j/6)."""
    return _gdi_ladder(bg, (0, 0, 0))


def _snap_lut(src_bg, dst_bg, tol=None):
    """채널별 LUT[256]: src_bg 위 글자 픽셀 값 -> 가장 가까운 단계 k -> dst_bg 위 GDI 단계 값.
    tol이 주어지면 단계값에서 tol보다 먼 값은 -1 (글자 픽셀이 아님 = 변환하지 않음)."""
    dl = _gdi_levels(dst_bg)
    lut = np.full((3, 256), -1, np.int16)
    v = np.arange(256)
    for c in range(3):
        s = src_bg[c]
        if s == 0:
            k = np.zeros(256, int)
            ok = v <= 1 if tol is not None else np.ones(256, bool)
        else:
            k = np.clip(np.rint(v * 6 / s), 0, 6).astype(int)
            ok = np.abs(v - s * k / 6) <= tol if tol is not None else np.ones(256, bool)
        lut[c, ok] = np.array(dl[c])[k[ok]]
    return lut


_SNAP = {}


def _level_snap_lut(bg):
    """채널별 LUT[256]: 값 -> 가장 가까운 '글자 단계 값'(검정 또는 ALT_FG 글자색)의 단계 j -> 검정 글자 단계 값.
    검정 사다리와 다른 글자색 사다리는 배경값 외에는 겹치지 않으므로(최소 간격 수 단계) 값만 보고 구분된다."""
    black = _gdi_levels(bg)
    alts = [_gdi_ladder(bg, fg) for fg in ALT_FG.get(bg, [])]
    lut = np.zeros((3, 256), np.uint8)
    v = np.arange(256)
    for c in range(3):
        pts = [(black[c][j], j) for j in range(7)]
        for lad in alts:
            pts += [(lad[c][j], j) for j in range(7)]
        pv = np.array([p for p, _ in pts])
        pj = np.array([j for _, j in pts])
        nearest = pj[np.abs(v[:, None] - pv[None, :]).argmin(axis=1)]
        lut[c] = np.array(black[c])[nearest]
    return lut


def snap_levels(sub, bg):
    """bg 영역(말풍선/입력창)의 픽셀을 그 배경의 'GDI 검정 글자' 단계 값으로 맞춤.
      - 카톡 입력창은 상황(공백 선택, 여러 줄 등)에 따라 반올림이 1 다른 렌더링을 쓴다 (43/128 vs 42/127)
      - 답장 인용문 같은 회색 글자(ALT_FG)도 같은 단계의 검정 글자 값으로 바뀌어 검정 템플릿으로 찾힌다"""
    bg = tuple(int(v) for v in bg)
    if bg not in _SNAP:
        _SNAP[bg] = np.ascontiguousarray(_level_snap_lut(bg).T.reshape(1, 256, 3))
    return cv2.LUT(sub, _SNAP[bg])


def _selection_luts():
    """선택색 -> 채널별 LUT[256] (선택색 위 글자 픽셀 -> 말풍선색 위 GDI 값, -1 = 글자 픽셀 아님).
    ClearType 검정 글자 픽셀 = 배경 x (k/6) 이므로 단계 k만 알면 다른 배경 위 값으로 정확히 옮길 수 있다."""
    return {sel: _snap_lut(sel, base, tol=1.5) for sel, base in SELECTION_BG.items()}


_SEL_LUTS = None
_WHITE_TO = {}


def _from_white(img, bg):
    """흰 배경 위 검정 글자 그림 -> 배경 bg 위 그림 (채널별 단계 값 변환). 변환 불가 값이 있으면 None."""
    bg = tuple(int(v) for v in bg)
    if bg == BUBBLE_BG["white"]:
        return img
    if bg not in _WHITE_TO:
        _WHITE_TO[bg] = _snap_lut(BUBBLE_BG["white"], bg, tol=0.5)
    lut = _WHITE_TO[bg]
    conv = np.stack([lut[c][img[..., c]] for c in range(3)], axis=2)
    if (conv < 0).any():
        return None
    return conv.astype(np.uint8)


def _dim(v):
    """여러 메시지를 걸쳐 드래그했을 때 줄 전체에 씌워지는 어두운 반투명 막 (2026-11-12 실측):
    모든 채널 값 v -> floor(v x 169/255 + 4.5). (흰 255->173, 노랑 (0,229,254)->(4,156,172),
    채팅 배경 (224,206,186)->(152,141,127), 검정/회색 글자 단계 값도 전부 이 식과 일치)"""
    return np.floor(np.asarray(v) * 169 / 255 + 4.5).astype(int)


_UNDIM = {}


def _undim_lut(base):
    """막 씌운 값 -> 원래 값 LUT (말풍선 base 전용). 한 값에 원래 값이 여럿이면
    그 말풍선에서 나올 수 있는 글자 단계 값(검정/회색 인용문)이나 배경값을 고른다."""
    base = tuple(int(v) for v in base)
    if base not in _UNDIM:
        lut = np.zeros((3, 256), np.uint8)
        v = np.arange(256)
        dv = _dim(v)
        for c in range(3):
            pref = set(_gdi_levels(base)[c]) | {base[c]}
            for fg in ALT_FG.get(base, []):
                pref |= set(_gdi_ladder(base, fg)[c])
            for d in range(256):
                cands = v[dv == d]
                if len(cands) == 0:
                    lut[c, d] = int(np.clip(round((d - 4) * 255 / 169), 0, 255))
                    continue
                good = [x for x in cands if x in pref]
                lut[c, d] = good[0] if good else cands[len(cands) // 2]
        _UNDIM[base] = np.ascontiguousarray(lut.T.reshape(1, 256, 3))
    return _UNDIM[base]


DIM_BG = {tuple(int(x) for x in _dim(b)): b for b in BUBBLE_BG.values()}   # 막 씌운 말풍선색 -> 원래색


def undim(img):
    """여러 메시지 선택(어두운 막)이 씌워진 말풍선을 원래 말풍선 픽셀로 되돌린 이미지.
    막이 없으면 입력 그대로 (복사 없음)."""
    out = None
    for dcol, base in DIM_BG.items():
        regs = _bg_regions(img, dcol, 10)
        if not regs:
            continue
        if out is None:
            out = img.copy()
        lut = _undim_lut(base)
        for x0, y0, x1, y1 in regs:
            out[y0:y1, x0:x1] = cv2.LUT(img[y0:y1, x0:x1], lut)
    return img if out is None else out


def normalize(img):
    """매칭/경계 블러용 정규화: 여러 메시지 선택 막 제거 + 글자 드래그 선택 제거."""
    return unselect(undim(img))


def unselect(img):
    """드래그 선택(파란/연두 강조) 부분을 원래 말풍선색 위 글자 픽셀로 되돌린 이미지.
    선택이 없으면 입력 그대로 (복사 없음)."""
    return unselect_ex(img)[0]


def unselect_ex(img, edge=2):
    """unselect + 선택 경계 완화 마스크.

    카톡은 선택 부분과 아닌 부분을 각자 영역으로 잘라(clip) 따로 그린다. 그래서 선택 경계를 넘어
    삐져나온 글자 가장자리 픽셀(1px 정도)은 아예 안 그려지고 배경만 남는다 -> 복원 불가.
    완화 마스크 = 선택 영역 좌/우 경계 양쪽 edge열. 이 안에서는 '글자 픽셀 자리에 배경만 있음'을 허용한다.
    반환: (이미지, 완화 마스크 bool[H, W] 또는 None)"""
    global _SEL_LUTS
    out = None
    relax = None
    for sel in SELECTION_BG:
        col = np.array(sel, np.uint8)
        mask = cv2.inRange(img, col, col)
        if not cv2.countNonZero(mask):
            continue
        if _SEL_LUTS is None:
            _SEL_LUTS = _selection_luts()
        luts = _SEL_LUTS[sel]
        if out is None:
            out = img.copy()
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            if area < 4:
                continue
            sub = out[y:y + h, x:x + w]          # 선택 영역 (한 줄 단위 사각형)
            conv = np.stack([luts[c][sub[..., c]] for c in range(3)], axis=2)
            ok = (conv >= 0).all(axis=2)
            sub[ok] = conv[ok].astype(np.uint8)
            if relax is None:
                relax = np.zeros(img.shape[:2], bool)
            for bx in (x, x + w):
                relax[y:y + h, max(0, bx - edge):bx + edge] = True
    return (img, None) if out is None else (out, relax)


def _runs(cols, max_gap):
    """정렬된 열 번호 -> [(시작, 끝)] (간격 max_gap 이하는 하나로 합침)."""
    if len(cols) == 0:
        return []
    cuts = np.nonzero(np.diff(cols) > max_gap + 1)[0]
    starts = np.r_[cols[0], cols[cuts + 1]]
    ends = np.r_[cols[cuts], cols[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def edge_boxes(img, chat_rect, px, face=FACE):
    """채팅 목록 영역의 위/아래 경계에 걸려 잘린 말풍선 줄 -> 블러 상자.

    잘린 줄은 글자가 일부만 보여 모양 매칭으로 찾을 수 없으므로 가린다. 단 과잉 블러를 피하려고
      - 말풍선마다 따로 (흰/노랑 각각, 글자에 끊긴 구간은 합침, 폭 px 미만은 말풍선 아님)
      - 경계에서 안쪽으로 한 행씩: 말풍선 안에 글자 픽셀(말풍선색이 아닌 픽셀)이 있는지 본다
      - 글자가 보이기 전에 말풍선이 끝나거나(모서리 조각), 경계 직후 빈 행이 글자 내부 최대
        빈틈(12/15/18px에서 3/4/5행)보다 길면 경계에 걸친 글자가 없으므로 블러 안 함
      - 블러는 경계부터 최대 한 줄 높이까지, 마지막 글자 행까지만, 말풍선 끝을 넘지 않음
    px: 가능한 글자 크기 중 최대 (자동 배율이면 가장 큰 값 -> 보수적으로 더 길게 가림)."""
    if chat_rect is None:
        return []
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, chat_rect[0]), max(0, chat_rect[1]), min(W, chat_rect[2]), min(H, chat_rect[3])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return []
    line_h = gdi_render.extent(" ", face, px)[1]          # 셀 높이 (맑은 고딕 15/20/25)
    safe_gap = int(np.ceil(0.3 * px))                      # 이만큼 빈 행이면 경계에 걸친 글자 없음
    max_k = min(y1 - y0, safe_gap + line_h + 2)
    out = []
    for ey, step in ((y0, 1), (y1 - 1, -1)):
        edge = img[min(ey, ey + step):max(ey, ey + step) + 1, x0:x1]      # 경계 2행
        for bg in BUBBLE_BG.values():
            col = np.array(bg, np.uint8)
            cols = np.nonzero(np.all(edge == col, axis=2).any(axis=0))[0]
            for ra, rb in _runs(cols, 2 * px):
                if rb - ra + 1 < px:
                    continue
                box = _cut_line(img, ey, step, x0 + ra, x0 + rb, col, max_k, safe_gap, line_h, px,
                                (x0, x1))
                if box:
                    out.append(box)
    return out


def _cut_line(img, ey, step, ra, rb, col, max_k, safe_gap, line_h, px, xlim):
    """경계 행 ey에서 step 방향으로 말풍선(열 ra~rb 부근)을 훑어 잘린 줄의 블러 상자를 구한다."""
    wa, wb = max(xlim[0], ra - px), min(xlim[1], rb + px + 1)   # 아래쪽 행은 둥근 모서리만큼 더 넓을 수 있음
    ink, ext = [], []
    for k in range(max_k):
        isb = np.all(img[ey + step * k, wa:wb] == col, axis=1)
        nz = np.nonzero(isb)[0]
        if len(nz) == 0:
            break                                            # 말풍선 끝
        l, r = int(nz[0]), int(nz[-1])
        ink.append(not isb[l:r + 1].all())
        ext.append((wa + l, wa + r))
    first = next((k for k, v in enumerate(ink) if v), None)
    if first is None or first >= safe_gap:
        return None
    end = min(len(ink), first + line_h)
    last = max(k for k in range(end) if ink[k])
    n = last + 2                                             # 마지막 글자 행 +1행 여유
    xa = min(e[0] for e in ext[:last + 1]) - 2
    xb = max(e[1] for e in ext[:last + 1]) + 3
    if step > 0:
        return (xa, ey, xb, ey + n)
    return (xa, ey - n + 1, xb, ey + 1)


def _dedup(rects):
    seen, out = set(), []
    for r in rects:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out
