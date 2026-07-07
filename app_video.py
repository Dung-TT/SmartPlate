# app.py
import streamlit as st
import cv2
import tempfile
import os
import time
import datetime
from collections import defaultdict
from difflib import SequenceMatcher

from pipeline import xu_ly_frame_pipeline

# =============================================
# CẤU HÌNH TRANG
# =============================================
st.set_page_config(
    page_title="Hệ thống nhận diện biển số xe",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Hệ thống nhận diện biển số xe")
st.caption("YOLOv8 + EasyOCR + SimpleTracker | CPU Mode")

# =============================================
# TRACKER — copy từ video_luuluong.py
# =============================================
IOU_THRESHOLD  = 0.3
TRACK_TIMEOUT  = 20
VOTE_MIN_COUNT = 2

def do_giong_nhau(a, b):
    return SequenceMatcher(None, a, b).ratio()

def tinh_iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0: return 0.0
    areaA = (ax2-ax1)*(ay2-ay1)
    areaB = (bx2-bx1)*(by2-by1)
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

class Track:
    _next_id = 0
    def __init__(self, box, bien_so, loai_xe, hop_le, mau_bien="trang"):
        Track._next_id += 1
        self.track_id    = Track._next_id
        self.box         = box
        self.box_smooth  = list(box)
        self.miss_count  = 0
        self.da_ghi_nhan = False
        self.mau_bien    = mau_bien
        self.vote        = defaultdict(int)
        self.vote_loai   = defaultdict(int)
        if bien_so and hop_le:
            self.vote[bien_so] += 1
        if loai_xe:
            self.vote_loai[loai_xe] += 1

    def update(self, box, bien_so, loai_xe, hop_le, mau_bien="trang"):
        alpha = 0.6
        self.box_smooth = [int(alpha*b + (1-alpha)*s)
                           for b, s in zip(box, self.box_smooth)]
        self.box        = box
        self.miss_count = 0
        self.mau_bien   = mau_bien
        if bien_so and hop_le:
            self.vote[bien_so] += 1
        if loai_xe:
            self.vote_loai[loai_xe] += 1

    def bien_so_tot_nhat(self):
        if not self.vote: return None, 0
        nhom = {}; da_xu_ly = set()
        items = list(self.vote.items())
        for i, (bs1, v1) in enumerate(items):
            if bs1 in da_xu_ly: continue
            tong = v1; dai_dien = bs1
            for j, (bs2, v2) in enumerate(items):
                if i == j or bs2 in da_xu_ly: continue
                if do_giong_nhau(bs1, bs2) > 0.8:
                    tong += v2; da_xu_ly.add(bs2)
                    if v2 > v1: dai_dien = bs2
            nhom[dai_dien] = tong; da_xu_ly.add(bs1)
        best = max(nhom, key=nhom.get)
        return best, nhom[best]

    def loai_xe_tot_nhat(self):
        if self.mau_bien == "vang": return "o_to"
        if not self.vote_loai: return "xe_may"
        return max(self.vote_loai, key=self.vote_loai.get)

class SimpleTracker:
    def __init__(self):
        self.tracks = []

    def reset(self):
        self.tracks = []
        Track._next_id = 0

    def update(self, detections):
        matched_track_ids = set()
        matched_detect_ids = set()
        for d_idx, det in enumerate(detections):
            best_iou = IOU_THRESHOLD; best_track = None
            for track in self.tracks:
                iou = tinh_iou(det["box"], track.box)
                if iou > best_iou:
                    best_iou = iou; best_track = track
            if best_track:
                best_track.update(det["box"], det["bien_so"],
                                  det["loai_xe"], det["hop_le"], det["mau_bien"])
                matched_track_ids.add(best_track.track_id)
                matched_detect_ids.add(d_idx)
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_detect_ids:
                t = Track(det["box"], det["bien_so"],
                          det["loai_xe"], det["hop_le"], det["mau_bien"])
                self.tracks.append(t)
        for track in self.tracks:
            if track.track_id not in matched_track_ids:
                track.miss_count += 1
        self.tracks = [t for t in self.tracks if t.miss_count <= TRACK_TIMEOUT]
        return self.tracks

def da_ghi_nhan_tuong_tu(bien_so, ds_bien_so, nguong=0.85):
    for x in ds_bien_so:
        if do_giong_nhau(bien_so, x["bien_so"]) >= nguong:
            return True, x["bien_so"]
    return False, None

# =============================================
# XỬ LÝ VIDEO
# =============================================
def xu_ly_video(video_path, progress_bar, status_text,
                frame_placeholder, table_placeholder,
                stats_placeholder, process_every=5,
                cooldown_giay=30):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Không mở được video!")
        return None, []

    tong_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps        = cap.get(cv2.CAP_PROP_FPS) or 30
    w          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Tạo file output tạm
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp_out.name
    tmp_out.close()

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps, (w, h)
    )

    tracker       = SimpleTracker()
    cooldown_dict = defaultdict(float)
    ds_bien_so    = []
    tong_detect   = 0
    frame_idx     = 0
    last_tracks   = []

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame_idx += 1
        img_show   = frame.copy()

        if frame_idx % process_every == 0:
            pct = frame_idx / tong_frame
            progress_bar.progress(pct)
            status_text.text(f"Đang xử lý frame {frame_idx}/{tong_frame} "
                             f"({pct*100:.1f}%) | Đã detect: {tong_detect} xe")

            _, ket_qua = xu_ly_frame_pipeline(frame)

            detections = []
            for item in ket_qua:
                box = item.get("box")
                if not box or box == (0,0,0,0): continue
                detections.append({
                    "box"     : box,
                    "bien_so" : item["bien_so_final"],
                    "loai_xe" : item.get("loai_xe", "xe_may"),
                    "mau_bien": item.get("mau_bien", "trang"),
                    "hop_le"  : item["hop_le"],
                })

            last_tracks = tracker.update(detections)

            for track in last_tracks:
                bien_so, count = track.bien_so_tot_nhat()
                if not bien_so or count < VOTE_MIN_COUNT: continue
                if track.da_ghi_nhan: continue

                now = time.time()
                if now - cooldown_dict[bien_so] < cooldown_giay: continue

                trung, bien_cu = da_ghi_nhan_tuong_tu(bien_so, ds_bien_so)
                if trung:
                    track.da_ghi_nhan = True
                    continue

                loai_xe  = track.loai_xe_tot_nhat()
                loai_str = "Xe máy" if loai_xe == "xe_may" else "Ô tô"
                gio      = datetime.datetime.now().strftime("%H:%M:%S")

                cooldown_dict[bien_so] = now
                track.da_ghi_nhan      = True
                tong_detect           += 1

                ds_bien_so.append({
                    "bien_so"  : bien_so,
                    "loai"     : loai_str,
                    "thoi_gian": gio,
                })

                # Cập nhật bảng realtime
                table_placeholder.dataframe(
                    ds_bien_so,
                    use_container_width=True
                )
                xe_may = sum(1 for x in ds_bien_so if x["loai"] == "Xe máy")
                o_to   = sum(1 for x in ds_bien_so if x["loai"] == "Ô tô")
                stats_placeholder.metric("Tổng xe", tong_detect)

        # Vẽ tracks
        for track in last_tracks:
            if track.miss_count > TRACK_TIMEOUT // 2: continue
            bien_so, count = track.bien_so_tot_nhat()
            label = bien_so if bien_so else f"#{track.track_id}"
            x1, y1, x2, y2 = [int(v) for v in track.box_smooth]
            if track.da_ghi_nhan:
                mau = (0, 255, 0)
            elif count >= VOTE_MIN_COUNT:
                mau = (0, 200, 255)
            else:
                mau = (255, 100, 0)
            cv2.rectangle(img_show, (x1, y1), (x2, y2), mau, 2)
            cv2.putText(img_show, label, (x1, max(y1-10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2)

        writer.write(img_show)

        # Hiện frame mỗi 10 frame để không lag UI
        if frame_idx % 10 == 0:
            rgb = cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB",
                                    use_container_width=True)

    # Flush cuối video
    for track in last_tracks:
        if track.da_ghi_nhan: continue
        bien_so, count = track.bien_so_tot_nhat()
        if not bien_so or count < 1: continue
        now = time.time()
        if now - cooldown_dict[bien_so] < cooldown_giay: continue
        trung, _ = da_ghi_nhan_tuong_tu(bien_so, ds_bien_so)
        if trung: continue
        loai_xe  = track.loai_xe_tot_nhat()
        loai_str = "Xe máy" if loai_xe == "xe_may" else "Ô tô"
        gio      = datetime.datetime.now().strftime("%H:%M:%S")
        cooldown_dict[bien_so] = now
        track.da_ghi_nhan      = True
        tong_detect           += 1
        ds_bien_so.append({"bien_so": bien_so, "loai": loai_str, "thoi_gian": gio})

    cap.release()
    writer.release()

    progress_bar.progress(1.0)
    status_text.text(f"✅ Hoàn thành! Đã detect {tong_detect} xe")

    return out_path, ds_bien_so

# =============================================
# GIAO DIỆN CHÍNH
# =============================================
tab_video, tab_webcam = st.tabs(["📹 Upload Video", "📷 Webcam Realtime"])

# ──────────────── TAB VIDEO ────────────────
with tab_video:
    st.subheader("Xử lý video")

    col_upload, col_setting = st.columns([2, 1])

    with col_upload:
        uploaded = st.file_uploader(
            "Chọn video",
            type=["mp4", "avi", "mov", "mkv"],
            help="Hỗ trợ MP4, AVI, MOV, MKV"
        )

    with col_setting:
        st.markdown("**⚙️ Cài đặt**")
        process_every = st.slider(
            "Xử lý mỗi N frame",
            min_value=1, max_value=15, value=5,
            help="Càng nhỏ càng chính xác nhưng chậm hơn"
        )
        cooldown = st.slider(
            "Cooldown (giây)",
            min_value=5, max_value=60, value=30,
            help="Thời gian chờ trước khi ghi nhận lại cùng biển số"
        )
        vote_min = st.slider(
            "Vote tối thiểu",
            min_value=1, max_value=5, value=2,
            help="Số lần phải detect đúng mới ghi nhận"
        )
        VOTE_MIN_COUNT = vote_min

    if uploaded:
        # Lưu file upload tạm
        tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_in.write(uploaded.read())
        tmp_in.close()

        if st.button("▶️ Bắt đầu xử lý", type="primary",
                     use_container_width=True):

            st.divider()

            # Layout kết quả
            col_vid, col_result = st.columns([3, 2])

            with col_vid:
                st.markdown("**📺 Video đang xử lý**")
                frame_ph = st.empty()

            with col_result:
                st.markdown("**📊 Kết quả**")
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    stats_ph = st.empty()
                    stats_ph.metric("Tổng xe", 0)
                with col_m2:
                    st.metric("Status", "Đang xử lý...")

                st.markdown("**📋 Danh sách xe**")
                table_ph = st.empty()
                table_ph.info("Chưa có xe nào được ghi nhận")

            progress_ph = st.progress(0)
            status_ph   = st.empty()

            # Chạy xử lý
            out_path, ds = xu_ly_video(
                tmp_in.name,
                progress_ph, status_ph,
                frame_ph, table_ph, stats_ph,
                process_every=process_every,
                cooldown_giay=cooldown
            )

            # Hiện kết quả cuối
            st.divider()
            st.subheader("✅ Kết quả cuối cùng")

            xe_may = sum(1 for x in ds if x["loai"] == "Xe máy")
            o_to   = sum(1 for x in ds if x["loai"] == "Ô tô")

            col1, col2, col3 = st.columns(3)
            col1.metric("Tổng xe", len(ds))
            col2.metric("🏍️ Xe máy", xe_may)
            col3.metric("🚗 Ô tô", o_to)

            if ds:
                import pandas as pd
                df = pd.DataFrame(ds)
                df.columns = ["Biển số", "Loại xe", "Thời gian"]
                st.dataframe(df, use_container_width=True, hide_index=True)

            # Download video output
            if out_path and os.path.exists(out_path):
                with open(out_path, "rb") as f:
                    st.download_button(
                        "⬇️ Tải video kết quả",
                        data=f,
                        file_name="output_detected.mp4",
                        mime="video/mp4",
                        use_container_width=True
                    )

            # Dọn file tạm
            try:
                os.unlink(tmp_in.name)
                os.unlink(out_path)
            except:
                pass

# ──────────────── TAB WEBCAM ────────────────
with tab_webcam:
    st.subheader("Webcam Realtime")
    st.info("⚠️ CPU mode — tốc độ thấp (~1-2 FPS). Phù hợp để demo.")

    col_ctrl, col_cam = st.columns([1, 3])

    with col_ctrl:
        cam_id = st.number_input("Camera ID", min_value=0,
                                  max_value=5, value=0)
        process_every_cam = st.slider(
            "Xử lý mỗi N frame",
            min_value=5, max_value=30, value=10,
            key="cam_slider"
        )
        start_cam = st.button("▶️ Bắt đầu", type="primary",
                               use_container_width=True)
        stop_cam  = st.button("⏹️ Dừng", use_container_width=True)

        st.markdown("**Kết quả**")
        cam_table = st.empty()
        cam_count = st.empty()
        cam_count.metric("Tổng xe", 0)

    with col_cam:
        cam_frame = st.empty()

    if start_cam:
        cap = cv2.VideoCapture(int(cam_id))
        if not cap.isOpened():
            st.error(f"Không mở được camera {cam_id}!")
        else:
            tracker_cam   = SimpleTracker()
            cooldown_cam  = defaultdict(float)
            ds_cam        = []
            frame_idx_cam = 0
            last_tracks_cam = []
            tong_cam = 0

            st.success("Camera đang chạy. Nhấn Dừng để tắt.")

            while not stop_cam:
                ret, frame = cap.read()
                if not ret: break

                frame_idx_cam += 1
                img_show = frame.copy()

                if frame_idx_cam % process_every_cam == 0:
                    _, ket_qua = xu_ly_frame_pipeline(frame)
                    detections = []
                    for item in ket_qua:
                        box = item.get("box")
                        if not box or box == (0,0,0,0): continue
                        detections.append({
                            "box"     : box,
                            "bien_so" : item["bien_so_final"],
                            "loai_xe" : item.get("loai_xe", "xe_may"),
                            "mau_bien": item.get("mau_bien", "trang"),
                            "hop_le"  : item["hop_le"],
                        })

                    last_tracks_cam = tracker_cam.update(detections)

                    for track in last_tracks_cam:
                        bien_so, count = track.bien_so_tot_nhat()
                        if not bien_so or count < 2: continue
                        if track.da_ghi_nhan: continue
                        now = time.time()
                        if now - cooldown_cam[bien_so] < 30: continue
                        trung, _ = da_ghi_nhan_tuong_tu(bien_so, ds_cam)
                        if trung:
                            track.da_ghi_nhan = True
                            continue
                        loai_xe  = track.loai_xe_tot_nhat()
                        loai_str = "Xe máy" if loai_xe == "xe_may" else "Ô tô"
                        gio      = datetime.datetime.now().strftime("%H:%M:%S")
                        cooldown_cam[bien_so] = now
                        track.da_ghi_nhan = True
                        tong_cam += 1
                        ds_cam.append({"bien_so": bien_so,
                                       "loai": loai_str, "thoi_gian": gio})
                        cam_count.metric("Tổng xe", tong_cam)
                        cam_table.dataframe(ds_cam, use_container_width=True)

                # Vẽ tracks
                for track in last_tracks_cam:
                    if track.miss_count > TRACK_TIMEOUT // 2: continue
                    bien_so, count = track.bien_so_tot_nhat()
                    label = bien_so if bien_so else f"#{track.track_id}"
                    x1, y1, x2, y2 = [int(v) for v in track.box_smooth]
                    mau = (0,255,0) if track.da_ghi_nhan else \
                          (0,200,255) if count >= 2 else (255,100,0)
                    cv2.rectangle(img_show, (x1,y1), (x2,y2), mau, 2)
                    cv2.putText(img_show, label, (x1, max(y1-10,10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2)

                rgb = cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB)
                cam_frame.image(rgb, channels="RGB",
                                use_container_width=True)

            cap.release()
            st.info("Camera đã dừng.")