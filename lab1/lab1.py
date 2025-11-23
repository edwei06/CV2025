import sys
from typing import List, Tuple

import cv2
import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

def cvimg_to_qpixmap(img: np.ndarray) -> QPixmap:
    """Convert a cv2 image (BGR or Gray) to QPixmap for display in PyQt5."""
    if img is None:
        return QPixmap()
    if img.ndim == 2:
        h, w = img.shape
        qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(qimg)
    elif img.ndim == 3:
        if img.shape[2] == 3:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)
        elif img.shape[2] == 4:
            # BGRA -> RGBA
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            h, w, ch = rgba.shape
            qimg = QImage(rgba.data, w, h, ch * w, QImage.Format_RGBA8888)
            return QPixmap.fromImage(qimg)
    raise ValueError("Unsupported image format for display.")


def show_images_dialog(parent, title: str, images: List[np.ndarray], captions: List[str], columns: int = 2, target_width: int = 420):
    """Show multiple images in a single dialog arranged in a grid with captions."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    layout = QVBoxLayout(dlg)

    scroll = QScrollArea(dlg)
    scroll.setWidgetResizable(True)
    container = QWidget()
    grid = QGridLayout(container)

    for idx, (img, cap) in enumerate(zip(images, captions)):
        pix = cvimg_to_qpixmap(img)
        if not pix.isNull():
            pix = pix.scaledToWidth(target_width, Qt.SmoothTransformation)
        lbl_img = QLabel()
        lbl_img.setPixmap(pix)
        lbl_img.setAlignment(Qt.AlignCenter)
        lbl_cap = QLabel(cap)
        lbl_cap.setAlignment(Qt.AlignCenter)
        row = idx // columns
        col = idx % columns
        grid.addWidget(lbl_img, row * 2, col)
        grid.addWidget(lbl_cap, row * 2 + 1, col)

    scroll.setWidget(container)
    layout.addWidget(scroll)

    dlg.resize(2 * (target_width + 80), 700)
    dlg.exec_()


def open_image_via_dialog(parent, title: str = "選擇影像") -> Tuple[str, np.ndarray]:
    fname, _ = QFileDialog.getOpenFileName(parent, title, "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
    if not fname:
        return "", None
    img = cv2.imread(fname, cv2.IMREAD_COLOR)
    if img is None:
        QMessageBox.warning(parent, "讀檔失敗", "無法讀取該影像，請換一張檔案。")
        return "", None
    return fname, img


# Custom 3×3 Convolution (NO cv2.Sobel / NO cv2.filter2D)

def conv3x3(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Manual 3×3 convolution with replicate padding; returns float32."""
    assert gray.ndim == 2, "conv3x3 expects a grayscale image"
    assert kernel.shape == (3, 3), "kernel must be 3×3"
    gray_f = gray.astype(np.float32)
    pad = cv2.copyMakeBorder(gray_f, 1, 1, 1, 1, borderType=cv2.BORDER_REPLICATE)
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float32)

    # Vectorized way using strides is possible, but here keep it explicit and clear
    for i in range(h):
        for j in range(w):
            region = pad[i:i+3, j:j+3]
            out[i, j] = float(np.sum(region * kernel))
    return out


# ----------------------------
# Tabs Implementation
# ----------------------------

class Tab1_ImageProcessing(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.img_rgb = None
        self.path_rgb = ""
        self._build_ui()

    def _build_ui(self):
        vbox = QVBoxLayout(self)
        grp_load = QGroupBox("載入影像（1. Image Processing：rgb.jpg）")
        hb = QHBoxLayout(grp_load)
        btn_load = QPushButton("選擇影像（rgb.jpg）")
        btn_load.clicked.connect(self.on_load_rgb)
        hb.addWidget(btn_load)

        grp_ops = QGroupBox("操作")
        hb2 = QHBoxLayout(grp_ops)
        btn_11 = QPushButton("1.1 Color Separation")
        btn_12 = QPushButton("1.2 Color Transformation")
        btn_11.clicked.connect(self.on_color_separation)
        btn_12.clicked.connect(self.on_color_transform)
        hb2.addWidget(btn_11)
        hb2.addWidget(btn_12)

        vbox.addWidget(grp_load)
        vbox.addWidget(grp_ops)
        vbox.addStretch(1)

    def ensure_rgb(self) -> bool:
        if self.img_rgb is None:
            self.on_load_rgb()
        return self.img_rgb is not None

    def on_load_rgb(self):
        p, img = open_image_via_dialog(self, "選擇 rgb.jpg")
        if img is not None:
            self.img_rgb = img
            self.path_rgb = p
            QMessageBox.information(self, "已載入", f"已讀取：{p}")

    def on_color_separation(self):
        if not self.ensure_rgb():
            return
        b, g, r = cv2.split(self.img_rgb)
        zeros = np.zeros_like(b)
        b_img = cv2.merge([b, zeros, zeros])
        g_img = cv2.merge([zeros, g, zeros])
        r_img = cv2.merge([zeros, zeros, r])
        show_images_dialog(self, "1.1 Color Separation", [b_img, g_img, r_img], ["B-only", "G-only", "R-only"], columns=3)

    def on_color_transform(self):
        if not self.ensure_rgb():
            return
        # Q1: cv2 weighted gray
        cv_gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_BGR2GRAY)
        # Q2: average gray from channels
        b, g, r = cv2.split(self.img_rgb)
        avg_gray = ((b.astype(np.float32) + g.astype(np.float32) + r.astype(np.float32)) / 3.0).clip(0, 255).astype(np.uint8)
        show_images_dialog(self, "1.2 Color Transformation", [cv_gray, avg_gray], ["cv2.cvtColor → Gray", "Average Gray (B+G+R)/3"], columns=2)


class Tab2_Smoothing(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.img1 = None  # For 2.1 / 2.2 (image1.jpg)
        self.img2 = None  # For 2.3 (image2.jpg)
        self._build_ui()

    def _build_ui(self):
        vbox = QVBoxLayout(self)

        grp_load = QGroupBox("載入影像（2.1/2.2 用 image1.jpg；2.3 用 image2.jpg）")
        hb = QHBoxLayout(grp_load)
        btn_l1 = QPushButton("選擇 image1.jpg (for 2.1/2.2)")
        btn_l2 = QPushButton("選擇 image2.jpg (for 2.3)")
        btn_l1.clicked.connect(self.on_load_img1)
        btn_l2.clicked.connect(self.on_load_img2)
        hb.addWidget(btn_l1)
        hb.addWidget(btn_l2)

        grp_ops = QGroupBox("操作")
        hb2 = QHBoxLayout(grp_ops)

        btn_21 = QPushButton("2.1 Gaussian k=11")
        btn_22 = QPushButton("2.2 Bilateral d=11, σc=90, σs=90")
        btn_23 = QPushButton("2.3 Median k=11 (image2)")
        btn_21.clicked.connect(self.on_gaussian)
        btn_22.clicked.connect(self.on_bilateral)
        btn_23.clicked.connect(self.on_median)
        hb2.addWidget(btn_21)
        hb2.addWidget(btn_22)
        hb2.addWidget(btn_23)

        vbox.addWidget(grp_load)
        vbox.addWidget(grp_ops)
        vbox.addStretch(1)

    def on_load_img1(self):
        p, img = open_image_via_dialog(self, "選擇 image1.jpg")
        if img is not None:
            self.img1 = img
            QMessageBox.information(self, "已載入", f"已讀取：{p}")

    def on_load_img2(self):
        p, img = open_image_via_dialog(self, "選擇 image2.jpg")
        if img is not None:
            self.img2 = img
            QMessageBox.information(self, "已載入", f"已讀取：{p}")

    def on_gaussian(self):
        if self.img1 is None:
            self.on_load_img1()
            if self.img1 is None:
                return
        out = cv2.GaussianBlur(self.img1, (11, 11), sigmaX=0, sigmaY=0)
        show_images_dialog(self, "2.1 Gaussian Filter (k=11)", [self.img1, out], ["Original", "GaussianBlur"], columns=2)

    def on_bilateral(self):
        if self.img1 is None:
            self.on_load_img1()
            if self.img1 is None:
                return
        # d=11, sigmaColor=90, sigmaSpace=90
        out = cv2.bilateralFilter(self.img1, d=11, sigmaColor=90, sigmaSpace=90)
        show_images_dialog(self, "2.2 Bilateral Filter", [self.img1, out], ["Original", "Bilateral (d=11, σc=90, σs=90)"], columns=2)

    def on_median(self):
        if self.img2 is None:
            self.on_load_img2()
            if self.img2 is None:
                return
        out = cv2.medianBlur(self.img2, ksize=11)
        show_images_dialog(self, "2.3 Median Filter (k=11)", [self.img2, out], ["Original (image2)", "MedianBlur"], columns=2)


class Tab3_EdgeDetection(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.img_color = None
        self.gray_blur = None
        self.gx = None
        self.gy = None
        self.combination = None  # normalized 0-255 uint8
        self._build_ui()

    def _build_ui(self):
        vbox = QVBoxLayout(self)
        grp_load = QGroupBox("載入影像（3. Edge Detection：building.jpg）")
        hb = QHBoxLayout(grp_load)
        btn_load = QPushButton("選擇 building.jpg")
        btn_load.clicked.connect(self.on_load)
        hb.addWidget(btn_load)

        grp_ops = QGroupBox("操作：先轉灰階 + Gaussian(3×3) 平滑，再進行邊緣")
        hb2 = QHBoxLayout(grp_ops)
        btn_31 = QPushButton("3.1 Sobel X")
        btn_32 = QPushButton("3.2 Sobel Y")
        btn_33 = QPushButton("3.3 Combine + Threshold")
        btn_34 = QPushButton("3.4 Gradient Angle Masks")
        btn_31.clicked.connect(self.on_sobel_x)
        btn_32.clicked.connect(self.on_sobel_y)
        btn_33.clicked.connect(self.on_combine_threshold)
        btn_34.clicked.connect(self.on_angle_masks)
        hb2.addWidget(btn_31)
        hb2.addWidget(btn_32)
        hb2.addWidget(btn_33)
        hb2.addWidget(btn_34)

        vbox.addWidget(grp_load)
        vbox.addWidget(grp_ops)
        vbox.addStretch(1)

    def ensure_preproc(self) -> bool:
        if self.img_color is None:
            self.on_load()
            if self.img_color is None:
                return False
        if self.gray_blur is None:
            gray = cv2.cvtColor(self.img_color, cv2.COLOR_BGR2GRAY)
            self.gray_blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=0, sigmaY=0)
        return True

    def on_load(self):
        p, img = open_image_via_dialog(self, "選擇 building.jpg")
        if img is not None:
            self.img_color = img
            self.gray_blur = None
            self.gx = None
            self.gy = None
            self.combination = None
            QMessageBox.information(self, "已載入", f"已讀取：{p}")

    def _compute_sobel(self):
        if not self.ensure_preproc():
            return False
        if self.gx is None or self.gy is None:
            kx = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)
            ky = np.array([[-1, -2, -1],
                           [ 0,  0,  0],
                           [ 1,  2,  1]], dtype=np.float32)
            self.gx = conv3x3(self.gray_blur, kx)
            self.gy = conv3x3(self.gray_blur, ky)
        return True

    def on_sobel_x(self):
        if not self._compute_sobel():
            return
        # For display, map to 0-255 via abs + normalization
        gx_abs = np.abs(self.gx)
        gx_disp = (255 * (gx_abs / (gx_abs.max() + 1e-6))).astype(np.uint8)
        show_images_dialog(self, "3.1 Sobel X (垂直邊)", [gx_disp], ["Sobel X"] , columns=1)

    def on_sobel_y(self):
        if not self._compute_sobel():
            return
        gy_abs = np.abs(self.gy)
        gy_disp = (255 * (gy_abs / (gy_abs.max() + 1e-6))).astype(np.uint8)
        show_images_dialog(self, "3.2 Sobel Y（水平邊）", [gy_disp], ["Sobel Y"], columns=1)

    def on_combine_threshold(self):
        if not self._compute_sobel():
            return
        combo = (self.gx ** 2 + self.gy ** 2)
        # Normalize to 0–255
        cmin, cmax = float(combo.min()), float(combo.max())
        if cmax - cmin < 1e-6:
            norm = np.zeros_like(combo, dtype=np.uint8)
        else:
            norm = ((combo - cmin) * (255.0 / (cmax - cmin))).clip(0, 255).astype(np.uint8)
        self.combination = norm
        _, th128 = cv2.threshold(norm, 128, 255, cv2.THRESH_BINARY)
        _, th28  = cv2.threshold(norm, 28, 255, cv2.THRESH_BINARY)
        show_images_dialog(self, "3.3 Combination & Threshold", [norm, th128, th28], ["SobelX^2 + SobelY^2 (norm)", "Binary @128", "Binary @28"], columns=3)

    def on_angle_masks(self):
        if not self._compute_sobel():
            return
        # Ensure we have normalized combination from 3.3
        if self.combination is None:
            combo = (self.gx ** 2 + self.gy ** 2)
            cmin, cmax = float(combo.min()), float(combo.max())
            if cmax - cmin < 1e-6:
                self.combination = np.zeros_like(combo, dtype=np.uint8)
            else:
                self.combination = ((combo - cmin) * (255.0 / (cmax - cmin))).clip(0, 255).astype(np.uint8)

        angles = (np.degrees(np.arctan2(self.gy, self.gx)) + 360.0) % 360.0
        mask1 = ((angles >= 170.0) & (angles <= 190.0)).astype(np.uint8) * 255
        mask2 = ((angles >= 260.0) & (angles <= 280.0)).astype(np.uint8) * 255

        res1 = cv2.bitwise_and(self.combination, mask1)
        res2 = cv2.bitwise_and(self.combination, mask2)
        show_images_dialog(self, "3.4 Gradient Angle Masks", [mask1, res1, mask2, res2], ["Mask 170°–190°", "Masked result", "Mask 260°–280°", "Masked result"], columns=2)


class Tab4_Transforms(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self._build_ui()

    def _build_ui(self):
        vbox = QVBoxLayout(self)

        # Load
        grp_load = QGroupBox("載入影像（4. Transforms：burger.png）")
        hb = QHBoxLayout(grp_load)
        btn_load = QPushButton("選擇 burger.png")
        btn_load.clicked.connect(self.on_load)
        hb.addWidget(btn_load)

        # Controls (default 0 as requested, but provide a preset button for the assignment values)
        grp_ctrl = QGroupBox("參數（預設 0，可於 UI 調整）")
        form = QFormLayout(grp_ctrl)
        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-360.0, 360.0)
        self.spin_angle.setDecimals(1)
        self.spin_angle.setSingleStep(1.0)
        self.spin_angle.setValue(0.0)

        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.01, 10.0)
        self.spin_scale.setDecimals(3)
        self.spin_scale.setSingleStep(0.01)
        self.spin_scale.setValue(0.0)  # per spec default 0; we'll internally treat <=0 as 1.0

        self.spin_dx = QSpinBox()
        self.spin_dx.setRange(-5000, 5000)
        self.spin_dx.setValue(0)

        self.spin_dy = QSpinBox()
        self.spin_dy.setRange(-5000, 5000)
        self.spin_dy.setValue(0)

        form.addRow("旋轉角度 (°，CCW)", self.spin_angle)
        form.addRow("縮放比例 (s)", self.spin_scale)
        form.addRow("平移 Δx", self.spin_dx)
        form.addRow("平移 Δy", self.spin_dy)

        hb_apply = QHBoxLayout()
        btn_preset = QPushButton("套用題目參數 (+30°, s=0.9, dx=+535, dy=+335)")
        btn_apply  = QPushButton("執行仿射變換 (T×S×R)")
        btn_preset.clicked.connect(self.on_preset)
        btn_apply.clicked.connect(self.on_apply)
        hb_apply.addWidget(btn_preset)
        hb_apply.addWidget(btn_apply)

        vbox.addWidget(grp_load)
        vbox.addWidget(grp_ctrl)
        vbox.addLayout(hb_apply)
        vbox.addStretch(1)

    def on_load(self):
        p, img = open_image_via_dialog(self, "選擇 burger.png")
        if img is not None:
            self.img = img
            # Immediately show original (as spec suggests showing burger.png first)
            show_images_dialog(self, "4. Transforms – Original", [self.img], ["Original"], columns=1)

    def on_preset(self):
        self.spin_angle.setValue(30.0)
        self.spin_scale.setValue(0.9)
        self.spin_dx.setValue(535)
        self.spin_dy.setValue(335)

    @staticmethod
    def _affine_matrix_TSR(angle_deg: float, scale: float, dx: float, dy: float, center: Tuple[float, float]) -> np.ndarray:
        """Build 3×3 homogeneous M = T × S × R.
        Rotation & scaling are done around the given center.
        """
        cx, cy = center
        # Convert angle
        theta = np.deg2rad(angle_deg)

        # Rotation around center
        R = np.array([[ np.cos(theta), -np.sin(theta), 0.0],
                      [ np.sin(theta),  np.cos(theta), 0.0],
                      [ 0.0,            0.0,           1.0]], dtype=np.float32)
        T_c_to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float32)
        T_origin_to_c = np.array([[1, 0,  cx], [0, 1,  cy], [0, 0, 1]], dtype=np.float32)
        R_center = T_origin_to_c @ R @ T_c_to_origin

        # Scale around center
        s = float(scale) if scale and scale > 0 else 1.0
        S = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float32)
        S_center = T_origin_to_c @ S @ T_c_to_origin

        # Translation
        T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float32)

        M = T @ S_center @ R_center
        return M

    def on_apply(self):
        if self.img is None:
            self.on_load()
            if self.img is None:
                return
        h, w = self.img.shape[:2]
        angle = float(self.spin_angle.value())
        scale = float(self.spin_scale.value())
        dx = float(self.spin_dx.value())
        dy = float(self.spin_dy.value())

        # Default center = image center (for generality)
        center = (w / 2.0, h / 2.0)
        M3 = self._affine_matrix_TSR(angle, scale, dx, dy, center)
        M2x3 = M3[:2, :]
        result = cv2.warpAffine(self.img, M2x3, (w, h))
        show_images_dialog(self, "4. Transforms – Result", [self.img, result], ["Original", "T×S×R → warpAffine"], columns=2)


class Tab5_AdaptiveThreshold(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self._build_ui()

    def _build_ui(self):
        vbox = QVBoxLayout(self)

        grp_load = QGroupBox("載入影像（5. Adaptive Threshold：QR.png）")
        hb = QHBoxLayout(grp_load)
        btn_load = QPushButton("選擇 QR.png")
        btn_load.clicked.connect(self.on_load)
        hb.addWidget(btn_load)

        grp_ops = QGroupBox("操作")
        hb2 = QHBoxLayout(grp_ops)
        btn_51 = QPushButton("5.1 Global Threshold (80)")
        btn_52 = QPushButton("5.2 Adaptive (Mean, 19, -1)")
        btn_51.clicked.connect(self.on_global)
        btn_52.clicked.connect(self.on_adaptive)
        hb2.addWidget(btn_51)
        hb2.addWidget(btn_52)

        vbox.addWidget(grp_load)
        vbox.addWidget(grp_ops)
        vbox.addStretch(1)

    def on_load(self):
        p, img = open_image_via_dialog(self, "選擇 QR.png")
        if img is not None:
            self.img = img
            QMessageBox.information(self, "已載入", f"已讀取：{p}")

    def on_global(self):
        if self.img is None:
            self.on_load()
            if self.img is None:
                return
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
        show_images_dialog(self, "5.1 Global Threshold", [self.img, th], ["Original", "cv2.threshold @80"], columns=2)

    def on_adaptive(self):
        if self.img is None:
            self.on_load()
            if self.img is None:
                return
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        at = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 19, -1)
        show_images_dialog(self, "5.2 Adaptive Threshold (Mean, 19, -1)", [self.img, at], ["Original", "Adaptive Mean (19, -1)"], columns=2)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CV Homework – All Tasks in One UI")
        self.resize(1100, 700)

        tabs = QTabWidget()
        tabs.addTab(Tab1_ImageProcessing(self), "1. Image Processing")
        tabs.addTab(Tab2_Smoothing(self), "2. Image Smoothing")
        tabs.addTab(Tab3_EdgeDetection(self), "3. Edge Detection")
        tabs.addTab(Tab4_Transforms(self), "4. Transforms")
        tabs.addTab(Tab5_AdaptiveThreshold(self), "5. Adaptive Threshold")

        self.setCentralWidget(tabs)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
