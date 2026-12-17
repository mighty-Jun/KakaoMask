"""README 예시 이미지(docs/demo.png) 만들기: 왼쪽 원본, 오른쪽 마스킹 결과. 대화 내용은 모두 지어낸 것이다."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synth import chat  # noqa: E402
from glyph_engine import GlyphMatcher  # noqa: E402
from masking import apply_mask  # noqa: E402

img, _ = chat([
    ("white", ["내일 방송 몇 시에 시작해?"]),
    ("yellow", ["8시! 화면 공유 테스트도 할게"]),
    ("white", ["공용 계정 비밀번호 바꿨어?"]),
    ("yellow", ["응 바꿨어. 그리고 새 비밀", "번호는 따로 알려 줄게"]),
    ("white", ["계좌번호도 같이 보내 줘"]),
    ("yellow", ["계좌 번호판은 괜찮고 이건 안 가려짐"]),
], px=15)
out = apply_mask(img.copy(), GlyphMatcher(["비밀번호", "계좌번호"]).find(img), "모자이크")
gap = np.full((img.shape[0], 16, 3), 255, np.uint8)
demo = cv2.resize(np.hstack([img, gap, out]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
(ROOT / "docs").mkdir(exist_ok=True)
cv2.imencode(".png", demo)[1].tofile(ROOT / "docs" / "demo.png")
