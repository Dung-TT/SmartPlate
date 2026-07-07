# video_luuluong.py
import cv2
import datetime
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from pipeline import xu_ly_frame_pipeline

# =============================================
# CẤU HÌNH
# =============================================
NGUON               = "test_video.mp4"
OUTPUT              = "output.mp4"
COOLDOWN_GIAY       = 30
PROCESS_MOI_N_FRAME = 5
IOU_THRESHOLD       = 0.3
TRACK_TIMEOUT       = 40
VOTE_MIN_COUNT      = 3   # tăng từ 2 → 3 để chắc hơn
VOTE_WINDOW         = 7   # số OCR gần nhất dùng để voting

# =============================================
# FUZZY COMPARE
# =============================================
def fuzzy_match(a, b, threshold=0.8):
    """Kiểm tra 2 biển số có giống nhau >= threshold không."""
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= threshold


def tim_bien_so_tuong_tu(bien_so, tap_bien_so, threshold=0.8):
    """Tìm biển số đã tồn tại trong tập mà giống với bien_so."""
    for bs in tap_bien_so:
        if fuzzy_match(bien_so, bs, threshold):
            return bs
    return None

# =============================================
# IOU
# =============================================
def tinh_iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    areaA = (ax2 - ax1) * (ay2 - ay1)
    areaB = (bx2 - bx1) * (by2 - by1)
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

# =============================================
# TRACK
# =============================================
class Track:
    _next_id = 0

    def __init__(self, box, bien_so, loai_xe, hop_le, mau_bien="trang"):
        Track._next_id  += 1
        self.track_id    = Track._next_id
        self.box         = box
        self.box_smooth  = list(box)
        self.miss_count  = 0
        self.da_ghi_nhan = False
        self.mau_bien    = mau_bien

        # Buffer rolling window để voting
        self.ocr_buffer  = []   # danh sách OCR gần nhất (tối đa VOTE_WINDOW)
        self.vote_loai   = defaultdict(int)

        if bien_so and hop_le:
            self.ocr_buffer.append(bien_so)
        if loai_xe:
            self.vote_loai[loai_xe] += 1

    def update(self, box, bien_so, loai_xe, hop_le, mau_bien="trang"):
        # Smooth box
        alpha = 0.6
        self.box_smooth = [
            int(alpha * b + (1 - alpha) * s)
            for b, s in zip(box, self.box_smooth)
        ]
        self.box        = box
        self.miss_count = 0
        self.mau_bien   = mau_bien

        if bien_so and hop_le:
            self.ocr_buffer.append(bien_so)
            # Giữ tối đa VOTE_WINDOW kết quả gần nhất
            if len(self.ocr_buffer) > VOTE_WINDOW:
                self.ocr_buffer.pop(0)

        if loai_xe:
            self.vote_loai[loai_xe] += 1

    def bien_so_tot_nhat(self):
        """
        Voting theo majority trong rolling window.
        Trả về (bien_so_tot_nhat, so_lan_xuat_hien).
        """
        if not self.ocr_buffer:
            return None, 0

        # Fuzzy merge: gộp các biển số giống nhau >= 80%
        merged = {}  # representative → count
        for k in self.ocr_buffer:
            rep = None
            best_ratio = 0
            for existing in merged:
                ratio = SequenceMatcher(None, k, existing).ratio()
                if ratio >= 0.8 and ratio > best_ratio:
                    best_ratio = ratio
                    rep = existing
            if rep:
                merged[rep] += 1
            else:
                merged[k] = 1

        bien_so = max(merged, key=merged.get)
        return bien_so, merged[bien_so]

    def loai_xe_tot_nhat(self):
        # Biển vàng → luôn là ô tô
        if self.mau_bien == "vang":
            return "o_to"
        if not self.vote_loai:
            return "xe_may"
        return max(self.vote_loai, key=self.vote_loai.get)

# =============================================
# TRACKER
# =============================================
class SimpleTracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections):
        matched_track_ids  = set()
        matched_detect_ids = set()

        # Match detection với track qua IoU
        for d_idx, det in enumerate(detections):
            best_iou   = IOU_THRESHOLD
            best_track = None

            for track in self.tracks:
                iou = tinh_iou(det["box"], track.box)
                if iou > best_iou:
                    best_iou   = iou
                    best_track = track

            if best_track is not None:
                best_track.update(
                    det["box"],
                    det["bien_so"],
                    det["loai_xe"],
                    det["hop_le"],
                    det["mau_bien"],
                )
                matched_track_ids.add(best_track.track_id)
                matched_detect_ids.add(d_idx)

        # Detection không match → track mới
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_detect_ids:
                t = Track(
                    det["box"],
                    det["bien_so"],
                    det["loai_xe"],
                    det["hop_le"],
                    det["mau_bien"],
                )
                self.tracks.append(t)

        # Track không match → tăng miss
        for track in self.tracks:
            if track.track_id not in matched_track_ids:
                track.miss_count += 1

        # Xóa track quá cũ
        self.tracks = [
            t for t in self.tracks
            if t.miss_count <= TRACK_TIMEOUT
        ]

        return self.tracks

# =============================================
# CHẠY VIDEO
# =============================================
def chay_video():
    cap = cv2.VideoCapture(NGUON)
    if not cap.isOpened():
        print(f"Không mở được: {NGUON}")
        return

    tong_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps        = cap.get(cv2.CAP_PROP_FPS) or 30
    w          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # [THAY ĐỔI] Tính COOLDOWN_FRAME ở đây vì fps chỉ có sau khi mở cap
    # Cooldown tính theo frame thay vì giây → chính xác với nội dung video,
    # không bị ảnh hưởng bởi tốc độ CPU khi xử lý
    COOLDOWN_FRAME = int(fps * COOLDOWN_GIAY)

    print(f"Video: {tong_frame} frames | {fps:.0f} FPS "
          f"| {tong_frame/fps:.1f}s")
    print(f"Nguồn  : {NGUON}")
    print(f"Output : {OUTPUT}")
    print(f"Cooldown: {COOLDOWN_GIAY}s = {COOLDOWN_FRAME} frames | "
          f"Xử lý mỗi {PROCESS_MOI_N_FRAME} frame\n")

    writer = cv2.VideoWriter(
        OUTPUT,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (w, h)
    )

    tracker        = SimpleTracker()
    # [THAY ĐỔI] Bỏ cooldown_dict (time-based), thay bằng frame_cooldown (frame-based)
    # bien_so → frame_idx lần ghi nhận gần nhất
    frame_cooldown = {}
    ds_bien_so     = []
    tong_detect    = 0
    frame_idx      = 0
    last_tracks    = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        img_show   = frame.copy()

        # ── Xử lý mỗi N frame ──────────────────────────────────────
        if frame_idx % PROCESS_MOI_N_FRAME == 0:
            pct = frame_idx / tong_frame * 100
            print(f"  Frame {frame_idx}/{tong_frame} ({pct:.1f}%) "
                  f"| Đã detect: {tong_detect} xe")

            _, ket_qua = xu_ly_frame_pipeline(frame)

            # Build detections (CHỈ 1 LẦN — đã fix bug gọi 2 lần)
            detections = []
            for item in ket_qua:
                box = item.get("box")
                if not box or box == (0, 0, 0, 0):
                    continue
                detections.append({
                    "box"     : box,
                    "bien_so" : item["bien_so_final"],
                    "loai_xe" : item.get("loai_xe", "xe_may"),
                    "mau_bien": item.get("mau_bien", "trang"),
                    "hop_le"  : item["hop_le"],
                })

            last_tracks = tracker.update(detections)

            # ── Kiểm tra ghi nhận ──────────────────────────────────
            for track in last_tracks:
                bien_so, count = track.bien_so_tot_nhat()
                if not bien_so:
                    continue
                if count < VOTE_MIN_COUNT:
                    continue
                if track.da_ghi_nhan:
                    continue

                # [THAY ĐỔI] Dùng frame_cooldown thay vì time-based cooldown
                # So sánh khoảng cách frame → chính xác với nội dung video
                bs_trung = tim_bien_so_tuong_tu(bien_so, frame_cooldown.keys())
                if bs_trung and frame_idx - frame_cooldown[bs_trung] < COOLDOWN_FRAME:
                    # Biển này rất giống bs_trung đã ghi gần đây → bỏ qua
                    continue

                # Ghi nhận
                loai_xe  = track.loai_xe_tot_nhat()
                loai_str = "Xe máy" if loai_xe == "xe_may" else "Ô tô"
                gio      = datetime.datetime.now().strftime("%H:%M:%S")

                # [THAY ĐỔI] Lưu frame_idx thay vì timestamp
                frame_cooldown[bien_so] = frame_idx
                track.da_ghi_nhan      = True
                tong_detect           += 1

                ds_bien_so.append({
                    "bien_so"  : bien_so,
                    "loai"     : loai_str,
                    "thoi_gian": gio,
                })

                print(f"  [GHI NHẬN] {bien_so} ({loai_str}) "
                      f"lúc {gio} — vote={count}/{len(track.ocr_buffer)}")

        # ── Vẽ tracks lên mọi frame ────────────────────────────────
        for track in last_tracks:
            if track.miss_count > TRACK_TIMEOUT // 2:
                continue

            bien_so, count = track.bien_so_tot_nhat()
            label = bien_so if bien_so else f"#{track.track_id}"

            x1, y1, x2, y2 = track.box_smooth

            if track.da_ghi_nhan:
                mau = (0, 255, 0)     # xanh lá — đã ghi nhận
            elif count >= VOTE_MIN_COUNT:
                mau = (0, 200, 255)   # vàng — đủ vote
            else:
                mau = (255, 100, 0)   # xanh dương — đang track

            cv2.rectangle(img_show, (x1, y1), (x2, y2), mau, 2)
            cv2.putText(img_show, label,
                        (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2)
            cv2.putText(img_show, f"v:{count}/{len(track.ocr_buffer)}",
                        (x1, min(y2 + 18, h - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, mau, 1)

        writer.write(img_show)

    # ── Flush tracks cuối video chưa đủ vote ──────────────────────
    print("\n[Flush tracks cuối video]")
    for track in last_tracks:
        if track.da_ghi_nhan:
            continue

        bien_so, count = track.bien_so_tot_nhat()
        if not bien_so or count < 1:
            continue

        # [THAY ĐỔI] Flush cũng dùng frame_cooldown, frame_idx lúc này = tong_frame
        bs_trung = tim_bien_so_tuong_tu(bien_so, frame_cooldown.keys())
        if bs_trung and frame_idx - frame_cooldown[bs_trung] < COOLDOWN_FRAME:
            continue

        loai_xe  = track.loai_xe_tot_nhat()
        loai_str = "Xe máy" if loai_xe == "xe_may" else "Ô tô"
        gio      = datetime.datetime.now().strftime("%H:%M:%S")

        frame_cooldown[bien_so] = frame_idx
        track.da_ghi_nhan      = True
        tong_detect           += 1

        ds_bien_so.append({
            "bien_so"  : bien_so,
            "loai"     : loai_str,
            "thoi_gian": gio,
        })

        print(f"  [FLUSH] {bien_so} ({loai_str}) "
              f"lúc {gio} — vote={count}")

    cap.release()
    writer.release()
    print(f"\nHết video.\nĐã lưu: {OUTPUT}")

    # ── Tổng kết ──────────────────────────────────────────────────
    xe_may = sum(1 for x in ds_bien_so if x["loai"] == "Xe máy")
    o_to   = sum(1 for x in ds_bien_so if x["loai"] == "Ô tô")

    print(f"\n{'='*50}")
    print(f"TỔNG KẾT — {tong_detect} xe đã qua")
    print(f"{'='*50}")
    for x in ds_bien_so:
        print(f"  {x['thoi_gian']}  {x['bien_so']:<16s} {x['loai']}")
    print(f"{'-'*50}")
    print(f"  Xe máy: {xe_may} xe")
    print(f"  Ô tô  : {o_to} xe")


if __name__ == "__main__":
    chay_video()