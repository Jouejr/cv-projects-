"""Foreground vehicle detection: MOG2 background subtraction + morphological cleanup."""
import cv2
import numpy as np


class MOG2Detector:
    def __init__(self, cfg, frame_shape=None):
        m = cfg["mog2"]
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=m["history"], varThreshold=m["var_threshold"],
            detectShadows=m["detect_shadows"])
        mk = cfg["morph"]
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk["open_kernel"],) * 2)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk["close_kernel"],) * 2)
        self.dilate_iter = mk["dilate_iter"]
        self.min_area, self.max_area = cfg["min_area"], cfg["max_area"]
        self.lr = cfg["learning_rate"]
        self.roi = cfg.get("roi")
        self.roi_mask = None

    def _roi_mask(self, shape):
        if self.roi_mask is None and self.roi:
            self.roi_mask = np.zeros(shape[:2], np.uint8)
            cv2.fillPoly(self.roi_mask, [np.array(self.roi, np.int32)], 255)
        return self.roi_mask

    def foreground(self, frame):
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        fg = self.bg.apply(blur, learningRate=self.lr)
        # shadows are 127 -> drop them, keep definite foreground (255)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)    # remove speckle
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)  # fill holes / join parts
        fg = cv2.dilate(fg, None, iterations=self.dilate_iter)
        roi = self._roi_mask(frame.shape)
        if roi is not None:
            fg = cv2.bitwise_and(fg, roi)
        return fg

    def detect(self, frame):
        """Returns (boxes [(x,y,w,h)], foreground mask)."""
        fg = self.foreground(frame)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            a = cv2.contourArea(c)
            if self.min_area <= a <= self.max_area:
                boxes.append(cv2.boundingRect(c))
        return boxes, fg
