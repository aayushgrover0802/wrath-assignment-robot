"""Module 1, deep-learning detector: YOLO11n (COCO-pretrained) on ONNX Runtime, CPU only.

Why YOLO11n: smallest current YOLO; COCO already has a 'chair' class (id 56),
so no training is needed if it detects our chairs (measured in Stage 3).
Input size 320 vs 416 is chosen from measured CPU time (eval/offline_eval.py).
Rejected alternative: RT-DETR (several times slower on CPU, no gain needed here).
Switch to fine-tuning on the auto-labelled sim frames if chair recall < ~85 %.

Confidence threshold: kept LOW (default 0.25). A missed detection only costs
time (the next frame comes 0.1-0.2 s later), but the colour check and the
tracker's multi-frame confirmation are what protect against approaching a
decoy, so the detector should hand them as many chair candidates as possible.
"""
import time

import cv2
import numpy as np
import onnxruntime as ort

COCO_CHAIR = 56


class YoloOnnxDetector:
    def __init__(self, model_path, conf=0.25, iou=0.5, threads=4, classes=None):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        self.conf, self.iou = conf, iou
        self.classes = classes          # None -> decided from the model: COCO -> [chair], 1-class -> [0]
        self.last_ms = 0.0

    def _letterbox(self, rgb):
        h, w = rgb.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = img
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0   # RGB, NCHW, 0..1
        return blob, r, left, top

    def __call__(self, rgb):
        """rgb: HxWx3 uint8 RGB. Returns [dict(box=[x1,y1,x2,y2], conf=float)] in image pixels."""
        t0 = time.perf_counter()
        blob, r, left, top = self._letterbox(rgb)
        out = self.sess.run(None, {self.input_name: blob})[0][0]      # (4 + nc, N)
        nc = out.shape[0] - 4
        cls = self.classes if self.classes is not None else ([COCO_CHAIR] if nc == 80 else [0])
        scores = out[4:][cls].max(axis=0)
        keep = scores >= self.conf
        dets = []
        if keep.any():
            cx, cy, bw, bh = out[0][keep], out[1][keep], out[2][keep], out[3][keep]
            sc = scores[keep]
            x1 = (cx - bw / 2 - left) / r
            y1 = (cy - bh / 2 - top) / r
            ww, hh = bw / r, bh / r
            H, W = rgb.shape[:2]
            boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, ww, hh)]
            idx = cv2.dnn.NMSBoxes(boxes, sc.astype(float).tolist(), self.conf, self.iou)
            for i in np.array(idx).reshape(-1):
                bx, by, bw_, bh_ = boxes[i]
                dets.append(dict(box=[max(0.0, bx), max(0.0, by), min(W, bx + bw_), min(H, by + bh_)],
                                 conf=float(sc[i])))
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return dets
