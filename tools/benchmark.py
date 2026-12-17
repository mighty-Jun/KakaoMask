"""글자 매칭 속도 측정. 합성 채팅 화면을 쓰므로 누구나 다시 돌려 볼 수 있다.

  python tools/benchmark.py
"""
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from synth import chat  # noqa: E402
from glyph_engine import GlyphMatcher  # noqa: E402

WORDS = "오늘 내일 회의 자료 점심 저녁 사진 확인 부탁 공지 일정 방송 시작 준비 완료 링크 주소 이름 전화 메일".split()


def main(repeat=100):
    random.seed(1)
    keywords = ["비밀번호", "계좌번호"] + [
        "".join(chr(random.randint(0xAC00, 0xD7A3)) for _ in range(3)) for _ in range(98)]
    for size, n in (((380, 640), 9), ((800, 1000), 14)):
        msgs = []
        for i in range(n):
            words = random.sample(WORDS, 5 if size[0] < 500 else 12)
            if i % 4 == 0:
                words[2] = keywords[i // 4 % 2]
            msgs.append(("white" if i % 2 else "yellow", [" ".join(words)]))
        img, _ = chat(msgs, width=size[0], height=size[1])
        for k in (2, 10, 100):
            m = GlyphMatcher(keywords[:k])
            found = len(m.find(img))
            ts = []
            for _ in range(repeat):
                t = time.perf_counter()
                m.find(img)
                ts.append((time.perf_counter() - t) * 1000)
            print(f"{size[0]}x{size[1]} | 키워드 {k:3d}개 | 찾은 곳 {found} | "
                  f"중앙값 {np.median(ts):5.1f}ms | p95 {np.percentile(ts, 95):5.1f}ms")


if __name__ == "__main__":
    main()
