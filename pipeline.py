import os
import cv2
import easyocr
import numpy as np
from ultralytics import YOLO
from bien_so_utils import xu_ly_bien_so

# =============================================
# KHỞI TẠO
# =============================================
model         = YOLO("best_bien_so_vn.pt")
model_vehicle = YOLO("yolov8n.pt")
reader        = easyocr.Reader(['en'], gpu=False)
ALLOWLIST     = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.'

# Model OCR riêng (YOLOv8 detect từng ký tự)
_OCR_MODEL_PATH = os.path.join(os.path.dirname(__file__), "lp_ocr_v8.pt")
model_ocr = None
if model_ocr:
    print(f"[OCR Model] Loaded: {_OCR_MODEL_PATH}")
else:
    print(f"[OCR Model] Không tìm thấy {_OCR_MODEL_PATH} — chỉ dùng EasyOCR")

# Map index → ký tự (36 class: 0-9 rồi A-Z)
_IDX2CHAR = {i: str(i) for i in range(10)}
_IDX2CHAR.update({i+10: chr(65+i) for i in range(26)})

VEHICLE_CLASS = {
    2: "o_to",    # car
    3: "xe_may",  # motorcycle
    5: "o_to",    # bus
    7: "o_to",    # truck
}

# =============================================
# SUPER RESOLUTION NHẸ
# =============================================
def super_resolution_nhe(img):
    h, w = img.shape[:2]
    if h < 60:
        scale = 150 / h
        img   = cv2.resize(img, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_LANCZOS4)
    elif w < 120:
        scale = 240 / w
        img   = cv2.resize(img, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_LANCZOS4)
    elif w < 200:
        img   = cv2.resize(img, None, fx=1.5, fy=1.5,
                           interpolation=cv2.INTER_LANCZOS4)
    return img

# =============================================
# ĐO ĐỘ SẮC NÉT
# =============================================
def do_sac_net(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# =============================================
# PHÁT HIỆN MÀU BIỂN
# =============================================
def phat_hien_mau_bien(img):
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    tong = img.shape[0] * img.shape[1]

    mask_vang = cv2.inRange(hsv,
                            np.array([15, 80, 80]),
                            np.array([40, 255, 255]))
    if np.sum(mask_vang > 0) / tong > 0.15:
        return "vang"

    mask_xanh = cv2.inRange(hsv,
                            np.array([90, 80, 80]),
                            np.array([135, 255, 255]))
    if np.sum(mask_xanh > 0) / tong > 0.15:
        return "xanh"

    mask_do1 = cv2.inRange(hsv,
                           np.array([0, 80, 80]),
                           np.array([10, 255, 255]))
    mask_do2 = cv2.inRange(hsv,
                           np.array([170, 80, 80]),
                           np.array([180, 255, 255]))
    if np.sum(cv2.bitwise_or(mask_do1, mask_do2) > 0) / tong > 0.15:
        return "do"

    return "trang"

# =============================================
# PHÂN LOẠI XE — CHỈ DÙNG MODEL
# =============================================
def phan_loai_xe(frame, box_bien_so, mau_bien):
    """
    Dùng YOLO cho tất cả màu biển.
    Màu biển chỉ dùng để log / thống kê, không quyết định loại xe.
    """
    return _detect_vehicle_yolo(frame, box_bien_so)


def _detect_vehicle_yolo(frame, box_bien_so):
    x1, y1, x2, y2 = box_bien_so
    h_img, w_img   = frame.shape[:2]

    bw      = x2 - x1
    bh      = y2 - y1
    pad_x   = int(bw * 2.5)
    pad_top = int(bh * 6)
    pad_bot = int(bh * 0.5)

    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_top)
    rx2 = min(w_img, x2 + pad_x)
    ry2 = min(h_img, y2 + pad_bot)

    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        print(f"  [Loại xe]: ROI rỗng → mặc định xe máy")
        return "xe_may"

    results = model_vehicle(
        roi,
        conf=0.25,
        verbose=False,
        classes=list(VEHICLE_CLASS.keys())
    )
    boxes = results[0].boxes

    if len(boxes) == 0:
        print(f"  [Loại xe]: không detect được → mặc định xe máy")
        return "xe_may"

    best_loai = None
    best_conf = 0
    for b in boxes:
        cls  = int(b.cls[0])
        conf = float(b.conf[0])
        if cls in VEHICLE_CLASS and conf > best_conf:
            best_conf = conf
            best_loai = VEHICLE_CLASS[cls]

    print(f"  [Loại xe]: {best_loai} (YOLO conf={best_conf:.1%})")
    return best_loai or "xe_may"

# =============================================
# TIỀN XỬ LÝ THEO MÀU BIỂN
# =============================================
def tien_xu_ly_theo_mau(img, mau_bien):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if mau_bien == "vang":
        s_channel = hsv[:, :, 1]
        clahe     = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        s_channel = clahe.apply(s_channel)
        _, t = cv2.threshold(s_channel, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return t

    if mau_bien == "xanh":
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        g     = clahe.apply(gray)
        _, t  = cv2.threshold(g, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.sum(t == 255) / t.size > 0.6:
            t = cv2.bitwise_not(t)
        return t

    if mau_bien == "do":
        s_channel = hsv[:, :, 1]
        clahe     = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        s_channel = clahe.apply(s_channel)
        _, t = cv2.threshold(s_channel, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.sum(t == 255) / t.size > 0.5:
            t = cv2.bitwise_not(t)
        return t

    # Trắng / mặc định
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g     = clahe.apply(gray)
    g     = cv2.bilateralFilter(g, 11, 17, 17)
    _, t  = cv2.threshold(g, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.sum(t == 255) / t.size > 0.5:
        t = cv2.bitwise_not(t)
    return t

# =============================================
# TIỀN XỬ LÝ ẢNH — MULTI STRATEGY
# =============================================
def tien_xu_ly_anh(img):
    img      = super_resolution_nhe(img)
    mau_bien = phat_hien_mau_bien(img)
    print(f"  [Màu biển]: {mau_bien}")

    h, w = img.shape[:2]
    if w < 400:
        img = cv2.resize(img, None, fx=400/w, fy=400/w,
                         interpolation=cv2.INTER_CUBIC)

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    results = []

    # Strategy 1: Theo màu biển
    t1 = tien_xu_ly_theo_mau(img, mau_bien)
    results.append(t1)

    # Strategy 2: Adaptive threshold
    g2 = cv2.bilateralFilter(gray, 11, 17, 17)
    t2 = cv2.adaptiveThreshold(g2, 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 10)
    if np.sum(t2 == 255) / t2.size > 0.5:
        t2 = cv2.bitwise_not(t2)
    results.append(t2)

    # Strategy 3: Tăng sáng mạnh
    clahe3 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    g3     = cv2.convertScaleAbs(gray, alpha=1.8, beta=40)
    g3     = clahe3.apply(g3)
    _, t3  = cv2.threshold(g3, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.sum(t3 == 255) / t3.size > 0.5:
        t3 = cv2.bitwise_not(t3)
    results.append(t3)

    # Strategy 4: Ảnh màu gốc
    results.append(img)

    return results, mau_bien

# =============================================
# OCR TỐT NHẤT
# =============================================
def deskew_bien_so(crop):
    """
    Tìm 4 góc thực của biển số bằng contour, áp perspective transform.
    Trả về ảnh đã căn thẳng, hoặc ảnh gốc nếu không tìm được góc.
    """
    h, w = crop.shape[:2]

    # Convert sang grayscale + blur + threshold
    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Tìm contour lớn nhất (viền biển số)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return crop

    # Lọc contour có diện tích đủ lớn (> 20% diện tích ảnh)
    min_area = h * w * 0.2
    cnts = [c for c in cnts if cv2.contourArea(c) > min_area]
    if not cnts:
        return crop

    cnt = max(cnts, key=cv2.contourArea)

    # Xấp xỉ thành tứ giác
    peri   = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

    if len(approx) != 4:
        # Fallback: dùng minAreaRect
        rect   = cv2.minAreaRect(cnt)
        approx = cv2.boxPoints(rect).reshape(4, 1, 2).astype(int)

    pts = approx.reshape(4, 2).astype(np.float32)

    # Sắp xếp 4 góc: top-left, top-right, bottom-right, bottom-left
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl   = pts[np.argmin(s)]
    br   = pts[np.argmax(s)]
    tr   = pts[np.argmin(diff)]
    bl   = pts[np.argmax(diff)]
    src  = np.array([tl, tr, br, bl], dtype=np.float32)

    # Tính kích thước output
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))

    if W < 40 or H < 10:
        return crop

    dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)
    M   = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(crop, M, (W, H))

    print(f"  [Deskew] {w}x{h} → {W}x{H}")
    return warped


def ocr_yolo(anh):
    """
    Deskew → YOLO detect từng ký tự → sort 2D → ghép chuỗi.
    Trả về (text, conf) hoặc ("", 0) nếu không detect được.
    """
    if model_ocr is None:
        return "", 0

    # Bước 1: căn thẳng biển số
    anh_deskew = deskew_bien_so(anh)
    h, w       = anh_deskew.shape[:2]

    # Bước 2: detect ký tự
    results = model_ocr(anh_deskew, conf=0.25, verbose=False)
    boxes   = results[0].boxes
    if len(boxes) == 0:
        return "", 0

    # Bước 3: thu thập bbox
    chars = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        xc   = (x1 + x2) / 2
        yc   = (y1 + y2) / 2
        bh   = y2 - y1
        cls  = int(b.cls[0])
        conf = float(b.conf[0])
        char = _IDX2CHAR.get(cls, "")
        if char:
            chars.append((yc, xc, bh, char, conf))

    if not chars:
        return "", 0

    # Bước 4: phân dòng (dùng y_center, ngưỡng = 40% chiều cao ký tự trung bình)
    avg_bh    = sum(c[2] for c in chars) / len(chars)
    threshold = avg_bh * 0.4

    chars.sort(key=lambda c: c[0])  # sort theo y trước
    dong1, dong2 = [], []
    y_ref = chars[0][0]
    for c in chars:
        if abs(c[0] - y_ref) < threshold:
            dong1.append(c)
        else:
            dong2.append(c)

    # Sort từng dòng theo x
    dong1.sort(key=lambda c: c[1])
    dong2.sort(key=lambda c: c[1])

    # Ghép text
    if dong2:
        text = "".join(c[3] for c in dong1) + "-" + "".join(c[3] for c in dong2)
    else:
        text = "".join(c[3] for c in dong1)

    conf = sum(c[4] for c in chars) / len(chars)

    print(f"  [YOLO OCR] text={text} conf={conf:.1%} (dòng1={len(dong1)} dòng2={len(dong2)})")
    return text, conf


def ocr_tot_nhat(anh_list, anh_goc=None):
    from bien_so_utils import (trich_bien_so, chuan_hoa_bien_so,
                               sua_theo_vi_tri, chuan_hoa_ve_dang_chuan, hop_le_bien_so)
    candidates = []

    for idx, anh in enumerate(anh_list):
        ocr_results = reader.readtext(
            anh,
            allowlist=ALLOWLIST,
            paragraph=False,
            min_size=10,
        )
        if not ocr_results:
            continue

        conf  = max(c for (_, _, c) in ocr_results)
        texts = [t for (_, t, _) in ocr_results]
        text  = "-".join(texts) if len(texts) == 2 else " ".join(texts)
        print(f"  [Strategy {idx+1}] text={text} conf={conf:.1%}")
        candidates.append((text, conf, ocr_results))

    # Strategy 5: YOLO OCR riêng (nếu có model)
    if model_ocr is not None:
        yolo_text, yolo_conf = ocr_yolo(anh_goc if anh_goc is not None else anh_list[0])
        if yolo_text:
            # Wrap về cùng format để scoring chung
            # Tạo synthetic ocr_results để pipeline không bị lỗi khi YOLO thắng
            synthetic = [([0,0,0,0], yolo_text, yolo_conf)]
            candidates.append((yolo_text, yolo_conf, synthetic))

    if not candidates:
        return [], "", 0

    best_text    = ""
    best_conf    = 0
    best_results = []
    best_score   = -1

    for text, conf, ocr_results in candidates:
        trich = trich_bien_so(text)
        chuan = chuan_hoa_bien_so(trich)
        chuan = sua_theo_vi_tri(chuan)
        final  = chuan_hoa_ve_dang_chuan(chuan)
        hop_le = 1 if hop_le_bien_so(final) else 0
        # YOLO OCR (ocr_results là synthetic list) nhân penalty 0.85
        # để EasyOCR được ưu tiên khi cùng hop_le
        is_yolo = (len(ocr_results) == 1 and
                   isinstance(ocr_results[0], list) and
                   len(ocr_results[0]) == 4 and
                   ocr_results[0][0] == 0)
        penalty = 0.85 if is_yolo else 1.0
        score   = ((hop_le * 1000) + (conf * 100) + len(trich)) * penalty

        if score > best_score:
            best_score   = score
            best_conf    = conf
            best_text    = text
            best_results = ocr_results

    return best_results, best_text, best_conf

# =============================================
# XỬ LÝ FRAME — VIDEO PIPELINE
# =============================================
def xu_ly_frame_pipeline(frame, conf_threshold=0.25):
    h_img, w_img = frame.shape[:2]
    detections   = model(frame, conf=conf_threshold, verbose=False)
    boxes        = detections[0].boxes
    img_show     = frame.copy()
    ket_qua      = []

    if len(boxes) == 0:
        return img_show, []

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        yolo_conf       = float(box.conf[0])

        if yolo_conf < 0.25:
            continue

        pad_x = int((x2 - x1) * 0.2)
        pad_y = int((y2 - y1) * 0.2)
        x1c   = max(0, x1 - pad_x)
        y1c   = max(0, y1 - pad_y)
        x2c   = min(w_img, x2 + pad_x)
        y2c   = min(h_img, y2 + pad_y)

        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue

        sac_net = do_sac_net(crop)
        if sac_net < 50:
            continue

        # Tiền xử lý — trả về cả mau_bien
        anh_list, mau_bien = tien_xu_ly_anh(crop)

        # Phân loại xe bằng model
        loai_xe = phan_loai_xe(
            frame,
            box_bien_so=(x1c, y1c, x2c, y2c),
            mau_bien=mau_bien
        )

        ocr_results, bien_so_raw, ocr_conf = ocr_tot_nhat(anh_list, anh_goc=crop)

        if not ocr_results or ocr_conf < 0.2:
            continue

        bien_so_final, hop_le = xu_ly_bien_so(
            bien_so_raw,
            mau_bien=mau_bien,
            loai_xe=loai_xe
        )

        mau = (0, 255, 0) if hop_le else (0, 0, 255)
        cv2.rectangle(img_show, (x1c, y1c), (x2c, y2c), mau, 2)
        cv2.putText(img_show, bien_so_final,
                    (x1c, y1c - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, mau, 2)

        ket_qua.append({
            "bien_so_final": bien_so_final,
            "hop_le"       : hop_le,
            "yolo_conf"    : yolo_conf,
            "ocr_conf"     : ocr_conf,
            "sac_net"      : sac_net,
            "mau_bien"     : mau_bien,
            "loai_xe"      : loai_xe,
            "box": (x1c, y1c, x2c, y2c),
            "ghi_db"       : False,
        })

    return img_show, ket_qua

# =============================================
# NHẬN DIỆN ẢNH TĨNH
# =============================================
def nhan_dien_bien_so(img_path, conf_threshold=0.25, ghi_db=True):
    from database import xe_vao, tra_cuu_bien_so

    img = cv2.imread(img_path)
    if img is None:
        print(f"Không đọc được ảnh: {img_path}")
        return []

    h_img, w_img = img.shape[:2]
    detections   = model(img, conf=conf_threshold, verbose=False)
    boxes        = detections[0].boxes
    print(f"YOLO phát hiện: {len(boxes)} biển số")

    if len(boxes) == 0:
        return []

    img_show = img.copy()
    ket_qua  = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        yolo_conf       = float(box.conf[0])

        pad_x = int((x2 - x1) * 0.2)
        pad_y = int((y2 - y1) * 0.2)
        x1c   = max(0, x1 - pad_x)
        y1c   = max(0, y1 - pad_y)
        x2c   = min(w_img, x2 + pad_x)
        y2c   = min(h_img, y2 + pad_y)

        crop = img[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue

        sac_net = do_sac_net(crop)
        print(f"\n[Biển #{i+1}] sắc nét={sac_net:.1f}")

        anh_list, mau_bien = tien_xu_ly_anh(crop)

        loai_xe = phan_loai_xe(
            img,
            box_bien_so=(x1c, y1c, x2c, y2c),
            mau_bien=mau_bien
        )

        ocr_results, bien_so_raw, ocr_conf = ocr_tot_nhat(anh_list, anh_goc=crop)

        if not ocr_results:
            print(f"  OCR không đọc được")
            continue

        bien_so_final, hop_le = xu_ly_bien_so(
            bien_so_raw,
            mau_bien=mau_bien,
            loai_xe=loai_xe
        )

        print(f"  Biển số  : {bien_so_final}")
        print(f"  Loại xe  : {loai_xe}")
        print(f"  Màu biển : {mau_bien}")
        print(f"  YOLO conf: {yolo_conf:.1%}")
        print(f"  OCR conf : {ocr_conf:.1%}")
        print(f"  Sắc nét  : {sac_net:.1f}")

        db_msg = ""
        if hop_le and ghi_db:
            db_info = tra_cuu_bien_so(bien_so_final)
            if db_info:
                db_msg = (f"Đang trong bãi từ "
                          f"{db_info['thoi_gian_vao'].strftime('%H:%M:%S')}")
            else:
                loai_xe_db = 1 if loai_xe == "xe_may" else 2
                _, db_msg  = xe_vao(bien_so_final, loai_xe=loai_xe_db)
            print(f"  DB       : {db_msg}")

        mau = (0, 255, 0) if hop_le else (0, 0, 255)
        cv2.rectangle(img_show, (x1c, y1c), (x2c, y2c), mau, 2)
        cv2.putText(img_show, bien_so_final,
                    (x1c, y1c - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, mau, 2)

        ket_qua.append({
            "bien_so_final": bien_so_final,
            "hop_le"       : hop_le,
            "yolo_conf"    : yolo_conf,
            "ocr_conf"     : ocr_conf,
            "sac_net"      : sac_net,
            "mau_bien"     : mau_bien,
            "loai_xe"      : loai_xe,
            "box": (x1c, y1c, x2c, y2c),
            "db_msg"       : db_msg,
        })

    cv2.imwrite("pipeline_result.jpg", img_show)
    return ket_qua


if __name__ == "__main__":
    ket_qua = nhan_dien_bien_so("bien_so.jpg")
    print(f"\n=== Tổng: {len(ket_qua)} biển ===")
    for item in ket_qua:
        ok = "✓" if item['hop_le'] else "✗"
        print(f"{ok} {item['bien_so_final']:15s} "
              f"loại={item['loai_xe']:8s} "
              f"màu={item['mau_bien']}")