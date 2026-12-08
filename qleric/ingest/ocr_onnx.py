"""Optional zero-mandatory-dependency CPU ONNX OcrEngine plugin (RapidOCR / PP-OCRv4).

Strictly stdlib + qleric.ingest.ocr at module import time: numpy, fitz, and
rapidocr / onnxruntime are imported lazily inside runtime methods only so core
import closures remain minimal.
"""
from __future__ import annotations

import importlib.util
import logging
import math
import re
from statistics import median
import time
from typing import Any, Sequence

from .ocr import _OCR_DPI, OcrPageResult, OcrWord, finalize_ocr_result

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\S+")
_FULLWIDTH_TRANS = str.maketrans({
    "：": ":",
    "，": ",",
    "（": "(",
    "）": ")",
    "；": ";",
    "％": "%",
})
_ONNX_MIN_WORD_CONF = 0.35
_ONNX_MIN_MEAN_CONF = 0.55
_ONNX_MAX_GARBLED_RATIO = 0.45


def poly_to_bbox_and_angle(poly: Any) -> tuple[tuple[float, float, float, float], float]:
    """Convert a 4-point quad or 4-float box into axis-aligned `(x0, y0, x1, y1)` + top-edge angle (rad)."""
    if isinstance(poly, (list, tuple)) and len(poly) == 4 and isinstance(poly[0], (int, float)):
        x0, y0, x1, y1 = float(poly[0]), float(poly[1]), float(poly[2]), float(poly[3])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), 0.0
    pts = [(float(p[0]), float(p[1])) for p in poly]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    angle = 0.0
    if len(pts) >= 4:
        # Longest adjacent perimeter edge gives the true text-line baseline regardless of box aspect ratio
        best_len2 = -1.0
        best_dx, best_dy = 0.0, 0.0
        for i in range(4):
            p_a = pts[i]
            p_b = pts[(i + 1) % 4]
            dx = p_b[0] - p_a[0]
            dy = p_b[1] - p_a[1]
            l2 = dx * dx + dy * dy
            if l2 > best_len2:
                best_len2 = l2
                best_dx, best_dy = dx, dy
        if best_dx < 0.0:
            best_dx, best_dy = -best_dx, -best_dy
        if best_dx > 4.0:
            angle = math.atan2(best_dy, best_dx)
    return bbox, angle


def estimate_skew_angle(boxes_and_angles: Sequence[tuple[tuple[float, float, float, float], float]]) -> float:
    """Return median text baseline skew (radians) when in 1..12 deg; otherwise 0.0."""
    angles: list[float] = []
    for (x0, y0, x1, y1), ang in boxes_and_angles:
        w = x1 - x0
        h = max(1.0, y1 - y0)
        if w >= 2.2 * h and w >= 20.0:
            angles.append(ang)
    if len(angles) < 3:
        return 0.0
    med = float(median(angles))
    deg = abs(math.degrees(med))
    if deg < 1.0 or deg > 12.0:
        return 0.0
    return med


def deskew_words(
    words: Sequence[OcrWord],
    angle_rad: float,
    cx: float,
    cy: float,
) -> list[OcrWord]:
    """Rotate word centers around `(cx, cy)` by `-angle_rad` to level tilted scans."""
    if not words or abs(angle_rad) < 1e-4:
        return list(words)
    cos_a = math.cos(-angle_rad)
    sin_a = math.sin(-angle_rad)
    out: list[OcrWord] = []
    for w in words:
        x0, y0, x1, y1 = w.bbox
        wx = (x0 + x1) * 0.5 - cx
        wy = (y0 + y1) * 0.5 - cy
        nx = wx * cos_a - wy * sin_a + cx
        ny = wx * sin_a + wy * cos_a + cy
        hw = (x1 - x0) * 0.5
        hh = (y1 - y0) * 0.5
        out.append(
            OcrWord(
                text=w.text,
                bbox=(round(nx - hw, 2), round(ny - hh, 2), round(nx + hw, 2), round(ny + hh, 2)),
                conf=w.conf,
                block_num=w.block_num,
                par_num=w.par_num,
                line_num=w.line_num,
            )
        )
    return out


def split_line_box_to_words(
    bbox: tuple[float, float, float, float],
    text: str,
    conf: float,
    *,
    line_num: int,
    sx: float = 1.0,
    sy: float = 1.0,
    angle_rad: float = 0.0,
    min_word_conf: float = _ONNX_MIN_WORD_CONF,
) -> list[OcrWord]:
    """Split a line-level OCR box proportionally by character offsets into synthetic OcrWords."""
    raw = text or ""
    if not raw.strip() or conf < min_word_conf:
        return []
    bx0, by0, bx1, by1 = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
    bw = max(1.0, bx1 - bx0)
    l_cx = (bx0 + bx1) * 0.5
    sin_a = math.sin(angle_rad) if abs(angle_rad) >= 1e-4 else 0.0
    l_cy = (by0 + by1) * 0.5
    half_h = max(0.5, (by1 - by0 - abs(bw * sin_a)) * 0.5) if sin_a else max(0.5, (by1 - by0) * 0.5)
    total_len = max(len(raw), 1)
    conf_clamped = max(0.0, min(1.0, float(conf)))

    words: list[OcrWord] = []
    for m in _WORD_RE.finditer(raw):
        tok = m.group(0)
        wx0 = bx0 + (m.start() / total_len) * bw
        wx1 = bx0 + (m.end() / total_len) * bw
        w_cx = (wx0 + wx1) * 0.5
        w_cy = l_cy + (w_cx - l_cx) * sin_a
        words.append(
            OcrWord(
                text=tok,
                bbox=(
                    round(wx0, 2),
                    round(w_cy - half_h, 2),
                    round(max(wx0 + 0.5, wx1), 2),
                    round(w_cy + half_h, 2),
                ),
                conf=conf_clamped,
                block_num=line_num,
                par_num=1,
                line_num=line_num,
            )
        )
    return words


def assign_visual_lines(words: Sequence[OcrWord]) -> list[OcrWord]:
    """Group horizontally aligned OcrWords into visual lines (preserving column splits as separate blocks)."""
    if not words:
        return []
    heights = [max(1.0, w.bbox[3] - w.bbox[1]) for w in words]
    med_h = float(median(heights)) if heights else 10.0
    y_tol = max(3.0, 0.45 * med_h)
    col_gap = max(20.0, 2.5 * med_h)

    ordered = sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) * 0.5, w.bbox[0]))
    rows: list[list[OcrWord]] = []
    cur: list[OcrWord] = []
    cur_y_sum = 0.0
    for w in ordered:
        cy = (w.bbox[1] + w.bbox[3]) * 0.5
        if not cur or abs(cy - (cur_y_sum / len(cur))) <= y_tol:
            cur.append(w)
            cur_y_sum += cy
        else:
            rows.append(sorted(cur, key=lambda item: item.bbox[0]))
            cur = [w]
            cur_y_sum = cy
    if cur:
        rows.append(sorted(cur, key=lambda item: item.bbox[0]))

    retagged: list[OcrWord] = []
    line_id = 0
    for row in rows:
        seg_id = 0
        prev_x1: float | None = None
        for w in row:
            if prev_x1 is not None and (w.bbox[0] - prev_x1) > col_gap:
                seg_id += 1
            retagged.append(
                OcrWord(
                    text=w.text,
                    bbox=w.bbox,
                    conf=w.conf,
                    block_num=line_id * 100 + seg_id,
                    par_num=1,
                    line_num=line_id,
                )
            )
            prev_x1 = max(prev_x1, w.bbox[2]) if prev_x1 is not None else w.bbox[2]
        line_id += 1
    return retagged


def raw_ocr_lines_to_result(
    lines: Sequence[tuple[Any, str, float]],
    *,
    page_width: float = 612.0,
    page_height: float = 792.0,
    img_width: int = 0,
    img_height: int = 0,
    ms: float = 0.0,
    engine_name: str = "rapidocr-onnx",
    min_word_conf: float = _ONNX_MIN_WORD_CONF,
    min_mean_conf: float = _ONNX_MIN_MEAN_CONF,
    max_garbled_ratio: float = _ONNX_MAX_GARBLED_RATIO,
) -> OcrPageResult:
    """Convert raw `(poly, text, conf)` neural OCR detections into a calibrated `OcrPageResult`."""
    sx = (page_width / img_width) if (img_width > 0 and page_width > 0) else (72.0 / _OCR_DPI)
    sy = (page_height / img_height) if (img_height > 0 and page_height > 0) else (72.0 / _OCR_DPI)

    parsed_boxes: list[tuple[tuple[float, float, float, float], float, str, float]] = []
    all_confs: list[float] = []
    raw_token_count = 0
    for poly, txt, conf_val in lines or ():
        s_txt = (txt or "").translate(_FULLWIDTH_TRANS).strip()
        if not s_txt:
            continue
        toks = _WORD_RE.findall(s_txt)
        raw_token_count += len(toks)
        conf_f = max(0.0, min(1.0, float(conf_val)))
        all_confs.extend([conf_f] * len(toks))
        bb_px, ang = poly_to_bbox_and_angle(poly)
        parsed_boxes.append((bb_px, ang, s_txt, conf_f))

    skew_rad = estimate_skew_angle([(bb, ang) for bb, ang, _, _ in parsed_boxes])
    words: list[OcrWord] = []
    for line_idx, (bb_px, ang, s_txt, conf_f) in enumerate(parsed_boxes, start=1):
        words.extend(
            split_line_box_to_words(
                bb_px,
                s_txt,
                conf_f,
                line_num=line_idx,
                sx=sx,
                sy=sy,
                angle_rad=(ang if abs(skew_rad) >= 1e-4 else 0.0),
                min_word_conf=min_word_conf,
            )
        )
    if abs(skew_rad) >= 1e-4 and words:
        words = deskew_words(words, skew_rad, page_width * 0.5, page_height * 0.5)
    words = assign_visual_lines(words)
    mean_conf = (sum(all_confs) / len(all_confs)) if all_confs else 0.0
    return finalize_ocr_result(
        words,
        mean_conf=mean_conf,
        raw_count=raw_token_count,
        ms=ms,
        engine=engine_name,
        page_width=page_width,
        page_height=page_height,
        min_mean_conf=min_mean_conf,
        max_garbled_ratio=max_garbled_ratio,
    )


def _normalize_rapidocr_output(raw_out: Any) -> list[tuple[Any, str, float]]:
    """Normalize outputs across `rapidocr_onnxruntime` (tuple) and `rapidocr` v2/v3 (object)."""
    if raw_out is None:
        return []
    # RapidOCR v2/v3 RapidOCROutput exposes .boxes / .txts / .scores
    if hasattr(raw_out, "boxes") and hasattr(raw_out, "txts") and hasattr(raw_out, "scores"):
        boxes = raw_out.boxes if raw_out.boxes is not None else ()
        txts = raw_out.txts if raw_out.txts is not None else ()
        scores = raw_out.scores if raw_out.scores is not None else ()
        return [(b, str(t), float(s)) for b, t, s in zip(boxes, txts, scores)]
    # rapidocr_onnxruntime returns (list[[poly, txt, score]], elapse)
    items = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    if not items:
        return []
    out: list[tuple[Any, str, float]] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        poly, txt, score = item[0], item[1], item[2]
        out.append((poly, str(txt), float(score)))
    return out


class RapidOcrEngine:
    """Optional fast CPU ONNX `OcrEngine` wrapping RapidOCR (English/multilingual PP-OCRv4)."""

    def __init__(
        self,
        *,
        lang: str = "en",
        rec_ocr_version: str = "PP-OCRv4",
        det_model_path: str | None = None,
        rec_model_path: str | None = None,
        rec_keys_path: str | None = None,
        min_mean_conf: float = _ONNX_MIN_MEAN_CONF,
        max_garbled_ratio: float = _ONNX_MAX_GARBLED_RATIO,
        det_limit_side_len: int = 960,
        use_angle_cls: bool = False,
        auto_rotate_90: bool = True,
        strict: bool = False,
    ) -> None:
        self._lang = (lang or "en").lower()
        self._rec_ocr_version = rec_ocr_version or "PP-OCRv4"
        self._det_model_path = det_model_path
        self._rec_model_path = rec_model_path
        self._rec_keys_path = rec_keys_path
        self._min_mean_conf = min_mean_conf
        self._max_garbled_ratio = max_garbled_ratio
        self._det_limit_side_len = det_limit_side_len
        self._use_angle_cls = use_angle_cls
        self._auto_rotate_90 = auto_rotate_90
        self._backend: Any = None
        self._backend_name = "rapidocr-onnx"
        if strict:
            self._ensure_backend()

    def _package_order(self) -> tuple[str, ...]:
        if self._lang in ("en", "eng") and not self._rec_model_path:
            return ("rapidocr", "rapidocr_onnxruntime")
        return ("rapidocr_onnxruntime", "rapidocr")

    def _has_package(self) -> str | None:
        for mod in self._package_order():
            try:
                if importlib.util.find_spec(mod) is not None:
                    return mod
            except Exception:
                continue
        return None

    def _build_rapidocr_params(self, pkg: Any) -> dict[str, Any]:
        params: dict[str, Any] = {
            "Global.use_cls": bool(self._use_angle_cls),
            "Det.limit_side_len": int(self._det_limit_side_len),
        }
        model_type = getattr(pkg, "ModelType", None)
        lang_det = getattr(pkg, "LangDet", None)
        lang_rec = getattr(pkg, "LangRec", None)
        ocr_ver = getattr(pkg, "OCRVersion", None)

        if self._det_model_path:
            params["Det.model_path"] = self._det_model_path
        elif self._lang in ("en", "eng"):
            if lang_det is not None and hasattr(lang_det, "EN"):
                params["Det.lang_type"] = lang_det.EN
            if ocr_ver is not None and hasattr(ocr_ver, "PPOCRV4"):
                params["Det.ocr_version"] = ocr_ver.PPOCRV4
            if model_type is not None and hasattr(model_type, "MOBILE"):
                params["Det.model_type"] = model_type.MOBILE

        if self._rec_model_path:
            params["Rec.model_path"] = self._rec_model_path
        if self._rec_keys_path:
            params["Rec.rec_keys_path"] = self._rec_keys_path
        if self._lang in ("en", "eng") and not self._rec_model_path:
            if lang_rec is not None and hasattr(lang_rec, "EN"):
                params["Rec.lang_type"] = lang_rec.EN
            if ocr_ver is not None:
                ver_attr = "PPOCRV4" if "v4" in self._rec_ocr_version.lower() else "PPOCRV5"
                if hasattr(ocr_ver, ver_attr):
                    params["Rec.ocr_version"] = getattr(ocr_ver, ver_attr)
            if model_type is not None and hasattr(model_type, "MOBILE"):
                params["Rec.model_type"] = model_type.MOBILE
        return params

    def _ensure_backend(self):
        if self._backend is not None:
            return self._backend
        last_err: Exception | None = None
        for mod in self._package_order():
            try:
                pkg = __import__(mod, fromlist=["RapidOCR", "LangDet", "LangRec", "ModelType", "OCRVersion"])
                cls = getattr(pkg, "RapidOCR")
                if mod == "rapidocr":
                    params = self._build_rapidocr_params(pkg)
                    try:
                        self._backend = cls(params=params)
                    except TypeError:
                        self._backend = cls()
                else:
                    kw: dict[str, Any] = {
                        "det_limit_side_len": int(self._det_limit_side_len),
                        "use_angle_cls": bool(self._use_angle_cls),
                    }
                    if self._det_model_path:
                        kw["det_model_path"] = self._det_model_path
                    if self._rec_model_path:
                        kw["rec_model_path"] = self._rec_model_path
                    if self._rec_keys_path:
                        kw["rec_keys_path"] = self._rec_keys_path
                    try:
                        self._backend = cls(**kw)
                    except TypeError:
                        self._backend = cls()
                tag = "custom" if self._rec_model_path else f"{self._lang}-{self._rec_ocr_version}"
                self._backend_name = f"rapidocr-onnx({mod}:{tag})"
                return self._backend
            except Exception as exc:
                last_err = exc
        raise ImportError(
            "RapidOcrEngine requires optional 'rapidocr' or 'rapidocr-onnxruntime'."
        ) from last_err

    @property
    def name(self) -> str:
        if self._backend is not None:
            return self._backend_name
        pkg = self._has_package()
        if not pkg:
            return "rapidocr-onnx-unavailable"
        tag = "custom" if self._rec_model_path else f"{self._lang}-{self._rec_ocr_version}"
        return f"rapidocr-onnx({pkg}:{tag})"

    def is_available(self) -> bool:
        return self._has_package() is not None

    def ocr_image(
        self,
        png_bytes: bytes,
        *,
        lang: str = "eng",
        page_width: float = 612.0,
        page_height: float = 792.0,
        img_width: int = 0,
        img_height: int = 0,
    ) -> OcrPageResult:
        if not self.is_available():
            return OcrPageResult(text="", status="unavailable", engine="none")
        try:
            backend = self._ensure_backend()
            import fitz
            import numpy as np
        except Exception as exc:
            logger.debug("rapidocr backend init failed: %s", exc)
            return OcrPageResult(text="", status="unavailable", engine="none")

        t0 = time.perf_counter()
        pix = None
        try:
            pix = fitz.Pixmap(png_bytes)
            if pix.n != 3 or pix.alpha:
                rgb = fitz.Pixmap(fitz.csRGB, pix)
                pix = rgb
            h, w = pix.height, pix.width
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 3)
            raw_lines = _normalize_rapidocr_output(backend(arr))
            best_lines = raw_lines
            best_w, best_h = w, h

            if self._auto_rotate_90:
                tall_cnt = 0
                confs: list[float] = []
                for poly, _txt, sc in raw_lines:
                    (x0, y0, x1, y1), _ = poly_to_bbox_and_angle(poly)
                    if (y1 - y0) > 1.8 * max(1.0, (x1 - x0)):
                        tall_cnt += 1
                    confs.append(float(sc))
                mean0 = (sum(confs) / len(confs)) if confs else 0.0
                if len(raw_lines) < 5 or (len(raw_lines) >= 4 and tall_cnt * 2 >= len(raw_lines)):
                    best_score = (min(len(raw_lines), 40), mean0)
                    for k_rot in (1, 3):
                        rot_arr = np.ascontiguousarray(np.rot90(arr, k=k_rot))
                        cand_lines = _normalize_rapidocr_output(backend(rot_arr))
                        if not cand_lines:
                            continue
                        mc = sum(c[2] for c in cand_lines) / len(cand_lines)
                        cand_score = (min(len(cand_lines), 40), mc)
                        if cand_score > best_score:
                            best_score = cand_score
                            best_lines = cand_lines
                            best_h, best_w = rot_arr.shape[0], rot_arr.shape[1]
        except Exception as exc:
            logger.debug("rapidocr inference failed: %s", exc)
            return OcrPageResult(text="", status="failed", ms=(time.perf_counter() - t0) * 1000.0, engine=self.name)
        finally:
            if pix is not None:
                del pix

        ms = (time.perf_counter() - t0) * 1000.0
        rotated_90 = best_w != w
        eff_pw = (page_height if rotated_90 else page_width) or 612.0
        eff_ph = (page_width if rotated_90 else page_height) or 792.0
        return raw_ocr_lines_to_result(
            best_lines,
            page_width=eff_pw,
            page_height=eff_ph,
            img_width=best_w,
            img_height=best_h,
            ms=ms,
            engine_name=self.name,
            min_mean_conf=self._min_mean_conf,
            max_garbled_ratio=self._max_garbled_ratio,
        )
