"""찾은 키워드 상자를 모자이크/블러/검은 박스로 가린다."""
import cv2

MASK_STYLES = ["모자이크", "블러", "검은 박스"]


def apply_mask(img, rects, style, outline=False):
    H, W = img.shape[:2]
    for x0, y0, x1, y1, _ in rects:
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = img[y0:y1, x0:x1]
        if style == "검은 박스":
            roi[:] = 0
        elif style == "블러":
            k = max(3, (y1 - y0) // 2 * 2 + 1)
            roi[:] = cv2.GaussianBlur(roi, (k, k), (y1 - y0) / 2.5)
        else:  # 모자이크
            bs = max(5, int((y1 - y0) / 2.5))
            small = cv2.resize(roi, (max(1, (x1 - x0) // bs), max(1, (y1 - y0) // bs)),
                               interpolation=cv2.INTER_AREA)
            roi[:] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        if outline:
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 1)
    return img
