"""OWLv2 open-vocabulary detector for the `Detector` interface (perception/detector.py).

`make_owl_detector(vocabulary, ...)` -> object with `detect(rgb) -> [{label, box (u0, v0, u1, v1 normalized), score}]`:
one box per kept query, labelled with the best-scoring prompt (score = that prompt's probability), class-wise NMS.
Used by the seat alignment (navigation/align.py) on a still robot, not every control tick (one call is tens of ms on
a GPU). The weights come from the Hugging Face Hub on first use (`google/owlv2-base-patch16-ensemble`, ~600 MB).
"""

from __future__ import annotations

from typing import Any

import numpy as np

OWL_MODEL = "google/owlv2-base-patch16-ensemble"


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order, keep = list(np.argsort(-scores)), []
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = []
        for j in order:
            x0, y0 = np.maximum(boxes[i, :2], boxes[j, :2])
            x1, y1 = np.minimum(boxes[i, 2:], boxes[j, 2:])
            inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            a = np.prod(boxes[i, 2:] - boxes[i, :2]) + np.prod(boxes[j, 2:] - boxes[j, :2]) - inter
            if inter / max(a, 1e-9) < iou:
                rest.append(j)
        order = rest
    return keep


class OwlDetector:
    def __init__(self, vocabulary: list[str], model: str = OWL_MODEL, device: str = "cuda", min_score: float = 0.08,
                 nms_iou: float = 0.5, max_boxes: int = 30) -> None:
        import torch  # noqa: PLC0415
        from transformers import Owlv2ForObjectDetection, Owlv2Processor  # noqa: PLC0415

        self.torch, self.device = torch, device
        self.min_score, self.nms_iou, self.max_boxes = min_score, nms_iou, max_boxes
        self.proc = Owlv2Processor.from_pretrained(model)
        self.model = Owlv2ForObjectDetection.from_pretrained(model).to(device).eval()
        self._text: dict[tuple[str, ...], Any] = {}
        self.vocabulary = list(vocabulary)

    def _tokens(self, prompts: tuple[str, ...]) -> Any:
        if prompts not in self._text:
            self._text[prompts] = self.proc(text=[list(prompts)], return_tensors="pt").to(self.device)
        return self._text[prompts]

    def detect(self, image: Any, prompts: list[str] | None = None) -> list[dict[str, Any]]:
        from PIL import Image  # noqa: PLC0415

        prompts_t = tuple(prompts or self.vocabulary)
        rgb = np.asarray(image)
        h, w = rgb.shape[:2]
        s = max(h, w)  # OWLv2 pads to a square at the bottom right
        text = self._tokens(prompts_t)
        pix = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(input_ids=text["input_ids"], attention_mask=text["attention_mask"],
                             pixel_values=pix["pixel_values"])
        sc = out.logits[0].sigmoid().float().cpu().numpy()          # (Q, P)
        bx = out.pred_boxes[0].float().cpu().numpy() * s              # cx cy w h, px of the padded square
        best, lab = sc.max(1), sc.argmax(1)
        idx = np.nonzero(best >= self.min_score)[0]
        if not len(idx):
            return []
        b = bx[idx]
        boxes = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        boxes = np.clip(boxes, 0, [w, h, w, h])
        res = []
        for p in set(lab[idx].tolist()):
            m = np.nonzero(lab[idx] == p)[0]
            for k in _nms(boxes[m], best[idx][m], self.nms_iou):
                j = m[k]
                res.append({"label": prompts_t[p], "score": float(best[idx][j]),
                            "box": (float(boxes[j, 0] / w), float(boxes[j, 1] / h), float(boxes[j, 2] / w),
                                    float(boxes[j, 3] / h))})
        res.sort(key=lambda d: -d["score"])
        return res[: self.max_boxes]


def make_owl_detector(vocabulary: list[str], **kwargs: Any) -> OwlDetector:
    """Factory for `load_detector("lekiwi_control.perception.owl_detector:make_owl_detector", vocabulary=...)`."""
    return OwlDetector(vocabulary, **kwargs)
