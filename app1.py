# app.py — Hệ thống nhận diện & quản lý bãi giữ xe
import streamlit as st
import cv2
import tempfile
import os
import time
import datetime
from collections import defaultdict
from difflib import SequenceMatcher

from pipeline import nhan_dien_bien_so, xu_ly_frame_pipeline
from database import (
    xe_vao, xe_ra,
    lay_xe_trong_bai, lay_lich_su,
    tong_doanh_thu_hom_nay,
)

# ══════════════════════════════════════════════════════════════════════
# CẤU HÌNH TRANG
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Bãi Giữ Xe Thông Minh",
    layout="wide",
)

st.markdown("""
<style>
    /* Nền tổng thể */
    .stApp { background-color: #f0f4f8; }
    #MainMenu, footer, header { visibility: hidden; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f3460;
    }
    [data-testid="stSidebar"] * {
        color: #e8edf5 !important;
    }
    [data-testid="stSidebar"] .stMetric {
        background-color: #16213e;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #4fc3f7 !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
        color: #90caf9 !important;
        font-size: 0.78rem !important;
    }
    /* Radio nav trong sidebar */
    [data-testid="stSidebar"] .stRadio label {
        font-size: 1rem !important;
        font-weight: 600 !important;
        padding: 8px 12px;
        border-radius: 6px;
        display: block;
        color: #cfd8dc !important;
    }
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background-color: #1565c0;
        color: #ffffff !important;
    }

    /* Tiêu đề trang */
    h1, h2 { color: #0f3460 !important; }
    h3      { color: #1565c0 !important; }

    /* Tabs input mode (Video / Camera / Anh) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: #dde6f0;
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #37474f;
        background-color: transparent;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1565c0 !important;
        color: #ffffff !important;
    }

    /* Nút primary (Xe vao, Bat dau) */
    .stButton > button[kind="primary"] {
        background-color: #1565c0;
        border: none;
        color: #ffffff;
        font-weight: 600;
        border-radius: 6px;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0d47a1;
    }

    /* Nút secondary (Xe ra, Don vi phu) */
    .stButton > button[kind="secondary"] {
        border: 2px solid #c62828;
        color: #c62828;
        font-weight: 600;
        border-radius: 6px;
        background-color: transparent;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #ffebee;
    }

    /* Container card bien so */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1.5px solid #bbdefb !important;
        border-radius: 10px !important;
        background-color: #ffffff !important;
        padding: 4px !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background-color: #1565c0;
    }

    /* Metric card (trang detect) */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 10px 14px;
        border-left: 4px solid #1565c0;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# TRACKER
# ══════════════════════════════════════════════════════════════════════
IOU_THRESHOLD  = 0.3
TRACK_TIMEOUT  = 20
VOTE_MIN_COUNT = 2


def _giong(a, b):
    return SequenceMatcher(None, a, b).ratio()


def _iou(A, B):
    ax1, ay1, ax2, ay2 = A
    bx1, by1, bx2, by2 = B
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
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
        a = 0.6
        self.box_smooth = [int(a*b + (1-a)*s) for b, s in zip(box, self.box_smooth)]
        self.box        = box
        self.miss_count = 0
        self.mau_bien   = mau_bien
        if bien_so and hop_le:
            self.vote[bien_so] += 1
        if loai_xe:
            self.vote_loai[loai_xe] += 1

    def bien_so_tot_nhat(self):
        if not self.vote:
            return None, 0
        nhom = {}
        done = set()
        items = list(self.vote.items())
        for i, (b1, v1) in enumerate(items):
            if b1 in done:
                continue
            tong, best = v1, b1
            for j, (b2, v2) in enumerate(items):
                if i == j or b2 in done:
                    continue
                if _giong(b1, b2) > 0.8:
                    tong += v2
                    done.add(b2)
                    if v2 > v1:
                        best = b2
            nhom[best] = tong
            done.add(b1)
        b = max(nhom, key=nhom.get)
        return b, nhom[b]

    def loai_xe_tot_nhat(self):
        if self.mau_bien == "vang":
            return "o_to"
        if not self.vote_loai:
            return "xe_may"
        return max(self.vote_loai, key=self.vote_loai.get)


class SimpleTracker:
    def __init__(self):
        self.tracks = []

    def reset(self):
        self.tracks = []
        Track._next_id = 0

    def update(self, detections):
        matched_t = set()
        matched_d = set()
        for di, det in enumerate(detections):
            best_iou, best_t = IOU_THRESHOLD, None
            for t in self.tracks:
                iou = _iou(det["box"], t.box)
                if iou > best_iou:
                    best_iou, best_t = iou, t
            if best_t:
                best_t.update(det["box"], det["bien_so"],
                              det["loai_xe"], det["hop_le"], det["mau_bien"])
                matched_t.add(best_t.track_id)
                matched_d.add(di)
        for di, det in enumerate(detections):
            if di not in matched_d:
                self.tracks.append(
                    Track(det["box"], det["bien_so"],
                          det["loai_xe"], det["hop_le"], det["mau_bien"])
                )
        for t in self.tracks:
            if t.track_id not in matched_t:
                t.miss_count += 1
        self.tracks = [t for t in self.tracks if t.miss_count <= TRACK_TIMEOUT]
        return self.tracks


# ══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
def _da_co(bien_so, ds, nguong=0.85):
    for x in ds:
        if _giong(bien_so, x["bien_so"]) >= nguong:
            return True
    return False


def _them_detected(bien_so, loai_str):
    if _da_co(bien_so, st.session_state.detected_list):
        return False
    st.session_state.detected_list.append({
        "bien_so"  : bien_so,
        "loai"     : loai_str,
        "thoi_gian": datetime.datetime.now().strftime("%H:%M:%S"),
        "status"   : "pending",
    })
    return True


def _loai_str(track):
    lx = track.loai_xe_tot_nhat()
    return "Xe máy" if lx == "xe_may" else "Ô tô"


def _detections_from_pipeline(frame):
    _, ket_qua = xu_ly_frame_pipeline(frame)
    out = []
    for item in ket_qua:
        box = item.get("box")
        if not box or box == (0, 0, 0, 0):
            continue
        out.append({
            "box"     : box,
            "bien_so" : item["bien_so_final"],
            "loai_xe" : item.get("loai_xe", "xe_may"),
            "mau_bien": item.get("mau_bien", "trang"),
            "hop_le"  : item["hop_le"],
        })
    return out


def _draw_tracks(img, tracks):
    for t in tracks:
        if t.miss_count > TRACK_TIMEOUT // 2:
            continue
        bs, cnt = t.bien_so_tot_nhat()
        label = bs if bs else f"#{t.track_id}"
        x1, y1, x2, y2 = [int(v) for v in t.box_smooth]
        mau = (0, 255, 0) if t.da_ghi_nhan else \
              (0, 200, 255) if cnt >= VOTE_MIN_COUNT else (255, 100, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), mau, 2)
        cv2.putText(img, label, (x1, max(y1-10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2)


def _render_detected_panel():
    """Cot phai: danh sach bien so da phat hien + nut Vao/Ra."""
    st.markdown(
        "<h3 style='color:#0f3460; margin-bottom:12px;'>BIEN SO NHAN DIEN</h3>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    if c1.button("Xoa tat ca", use_container_width=True, key="btn_clear"):
        st.session_state.detected_list = []
        st.rerun()
    if c2.button("Lam moi", use_container_width=True, key="btn_refresh"):
        st.rerun()

    detected = st.session_state.detected_list
    if not detected:
        st.markdown(
            "<div style='background:#e3f2fd; border-left:4px solid #1565c0;"
            " padding:14px; border-radius:6px; color:#0d47a1; margin-top:12px;'>"
            "Chua co bien so nao duoc phat hien.</div>",
            unsafe_allow_html=True,
        )
        return

    for rev_i, item in enumerate(reversed(detected)):
        real_idx = len(detected) - 1 - rev_i
        status   = item["status"]

        # Mau card theo trang thai
        if status == "vao":
            border_color = "#2e7d32"
            bg_color     = "#f1f8e9"
        elif status == "ra":
            border_color = "#b71c1c"
            bg_color     = "#fce4ec"
        else:
            border_color = "#1565c0"
            bg_color     = "#ffffff"

        st.markdown(
            f"<div style='border-left:5px solid {border_color}; background:{bg_color};"
            f" border-radius:8px; padding:12px 16px; margin-bottom:4px;'>"
            f"<span style='font-size:1.4rem; font-weight:800; color:{border_color}; "
            f"letter-spacing:2px;'>{item['bien_so']}</span>"
            f"<br><span style='font-size:0.8rem; color:#546e7a;'>"
            f"{item['loai']}  |  {item['thoi_gian']}</span></div>",
            unsafe_allow_html=True,
        )

        if status == "pending":
            col_vao, col_ra = st.columns(2)
            if col_vao.button(
                "VAO BAI",
                key=f"vao_{real_idx}",
                use_container_width=True,
                type="primary",
            ):
                loai_id = 1 if item["loai"] == "Xe may" else 2
                ok, msg = xe_vao(item["bien_so"], loai_id)
                st.session_state.detected_list[real_idx]["status"] = "vao"
                st.toast(msg, icon="✅")
                st.rerun()
            if col_ra.button(
                "XE RA",
                key=f"ra_{real_idx}",
                use_container_width=True,
            ):
                ok, msg, _ = xe_ra(item["bien_so"])
                st.session_state.detected_list[real_idx]["status"] = "ra"
                st.toast(msg, icon="✅")
                st.rerun()

        st.markdown("<div style='margin-bottom:6px'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════
_defaults = {
    "page"          : "detect",
    "detected_list" : [],
    "cam_running"   : False,
    "cam_tracker"   : None,
    "cam_cooldown"  : None,
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## BAI GIU XE THONG MINH")

    nav = st.radio(
        "nav",
        ["Nhan dien", "Quan ly bai xe"],
        label_visibility="collapsed",
    )
    st.session_state.page = "detect" if "Nhan" in nav else "manage"

    st.divider()
    _xe_bai = lay_xe_trong_bai()
    _dt     = tong_doanh_thu_hom_nay()
    st.metric("Xe trong bãi",      len(_xe_bai))
    st.metric("Doanh thu hôm nay", f"{_dt}k")

    _pending = [x for x in st.session_state.detected_list if x["status"] == "pending"]
    if _pending:
        st.divider()
        st.warning(f"{len(_pending)} xe cho xac nhan")


# ══════════════════════════════════════════════════════════════════════
# TRANG 1 — NHẬN DIỆN
# ══════════════════════════════════════════════════════════════════════
if st.session_state.page == "detect":

    col_feed, col_result = st.columns([3, 2], gap="large")

    with col_feed:
        st.subheader("Nhan dien bien so")

        tab_video, tab_camera, tab_anh = st.tabs(["Video", "Camera", "Anh"])

        # ── TAB VIDEO ─────────────────────────────────────────────────
        with tab_video:
            uploaded = st.file_uploader(
                "Upload video", type=["mp4", "avi", "mov", "mkv"],
                key="vid_upload",
            )

            c1, c2, c3 = st.columns(3)
            every    = c1.slider("Mỗi N frame", 1, 15, 5, key="vid_every")
            cooldown = c2.slider("Cooldown (giây)", 5, 60, 30, key="vid_cool")
            vote_min = c3.slider("Vote tối thiểu", 1, 5, 2, key="vid_vote")

            if uploaded:
                tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                tmp.write(uploaded.read())
                tmp.close()

                if st.button("Bat dau xu ly", type="primary",
                             use_container_width=True, key="vid_start"):

                    frame_ph  = st.empty()
                    prog_ph   = st.progress(0)
                    status_ph = st.empty()

                    cap         = cv2.VideoCapture(tmp.name)
                    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                    tracker     = SimpleTracker()
                    cool_dict   = defaultdict(float)
                    frame_idx   = 0
                    last_tracks = []
                    n_detect    = 0

                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_idx += 1
                        img_show   = frame.copy()

                        if frame_idx % every == 0:
                            pct = frame_idx / total
                            prog_ph.progress(min(pct, 1.0))
                            status_ph.text(
                                f"Frame {frame_idx}/{total} "
                                f"({pct*100:.1f}%) · Phát hiện: {n_detect} xe"
                            )

                            detections  = _detections_from_pipeline(frame)
                            last_tracks = tracker.update(detections)

                            for t in last_tracks:
                                bs, cnt = t.bien_so_tot_nhat()
                                if not bs or cnt < vote_min or t.da_ghi_nhan:
                                    continue
                                now = time.time()
                                if now - cool_dict[bs] < cooldown:
                                    continue
                                if _da_co(bs, st.session_state.detected_list):
                                    t.da_ghi_nhan = True
                                    continue
                                cool_dict[bs] = now
                                t.da_ghi_nhan = True
                                n_detect     += 1
                                _them_detected(bs, _loai_str(t))

                        _draw_tracks(img_show, last_tracks)

                        if frame_idx % 10 == 0:
                            frame_ph.image(
                                cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB),
                                use_container_width=True,
                            )

                    cap.release()
                    prog_ph.progress(1.0)
                    status_ph.success(f"Hoan thanh! Phat hien {n_detect} xe")
                    try:
                        os.unlink(tmp.name)
                    except Exception:
                        pass
                    st.rerun()

        # ── TAB CAMERA ────────────────────────────────────────────────
        with tab_camera:
            st.info("CPU mode — khoang 1-2 FPS. Du dung cho demo.")

            cam_id    = st.number_input("Camera ID", 0, 5, 0, key="cam_id")
            every_cam = st.slider("Mỗi N frame", 5, 30, 10, key="cam_ev")

            c1, c2 = st.columns(2)
            if c1.button("Bat dau", type="primary",
                         use_container_width=True, key="cam_start"):
                st.session_state.cam_running  = True
                st.session_state.cam_tracker  = SimpleTracker()
                st.session_state.cam_cooldown = defaultdict(float)

            if c2.button("Dung", use_container_width=True, key="cam_stop"):
                st.session_state.cam_running = False

            if st.session_state.cam_running:
                cam_ph = st.empty()
                cap    = cv2.VideoCapture(int(cam_id))

                if not cap.isOpened():
                    st.error(f"Không mở được camera {cam_id}!")
                    st.session_state.cam_running = False
                else:
                    tracker   = st.session_state.cam_tracker
                    cool_dict = st.session_state.cam_cooldown
                    fi        = 0

                    for _ in range(200):
                        ret, frame = cap.read()
                        if not ret or not st.session_state.cam_running:
                            break
                        fi      += 1
                        img_show = frame.copy()

                        if fi % every_cam == 0:
                            detections = _detections_from_pipeline(frame)
                            tracks     = tracker.update(detections)

                            for t in tracks:
                                bs, cnt = t.bien_so_tot_nhat()
                                if not bs or cnt < VOTE_MIN_COUNT or t.da_ghi_nhan:
                                    continue
                                now = time.time()
                                if now - cool_dict[bs] < 30:
                                    continue
                                if _da_co(bs, st.session_state.detected_list):
                                    t.da_ghi_nhan = True
                                    continue
                                cool_dict[bs] = now
                                t.da_ghi_nhan = True
                                _them_detected(bs, _loai_str(t))

                            _draw_tracks(img_show, tracks)

                        cam_ph.image(
                            cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )

                    cap.release()
                    if st.session_state.cam_running:
                        st.rerun()

        # ── TAB ẢNH ───────────────────────────────────────────────────
        with tab_anh:
            upload = st.file_uploader(
                "Upload ảnh", type=["jpg", "jpeg", "png"],
                key="img_upload",
            )
            if upload:
                img_path = f"temp_{upload.name}"
                with open(img_path, "wb") as f:
                    f.write(upload.getbuffer())

                st.image(upload, use_container_width=True)

                if st.button("Nhan dien", type="primary",
                             use_container_width=True, key="img_detect"):
                    with st.spinner("Đang nhận diện..."):
                        ket_qua = nhan_dien_bien_so(img_path, ghi_db=False)

                    added = 0
                    for item in ket_qua:
                        if not item["hop_le"]:
                            continue
                        bs    = item["bien_so_final"]
                        parts = bs.split("-")
                        loai_str = (
                            "Xe máy"
                            if len(parts) == 3 and len(parts[0]) == 2
                            else "Ô tô"
                        )
                        if _them_detected(bs, loai_str):
                            added += 1

                    if added:
                        st.toast(f"Phat hien {added} bien so moi!", icon="✅")
                    else:
                        st.warning("Khong phat hien bien so moi.")
                    st.rerun()

    with col_result:
        _render_detected_panel()


# ══════════════════════════════════════════════════════════════════════
# TRANG 2 — QUẢN LÝ BÃI XE
# ══════════════════════════════════════════════════════════════════════
else:
    st.subheader("Quan ly bai xe")

    tab_bai, tab_ls = st.tabs(["Xe trong bai", "Lich su & Doanh thu"])

    with tab_bai:
        if st.button("Lam moi", key="ref2"):
            st.rerun()

        xe_list = lay_xe_trong_bai()
        if not xe_list:
            st.info("Bai xe hien dang trong.")
        else:
            st.metric("Tổng số xe", len(xe_list))
            st.dataframe(
                [{
                    "Biển số"     : x["bien_so"],
                    "Loại xe"     : x["ten_loai"],
                    "Chủ xe"      : x["ten_chu"] or "Không rõ",
                    "Giờ vào"     : x["thoi_gian_vao"].strftime("%H:%M %d/%m"),
                    "Số giờ"      : f"{x['so_gio']}h",
                    "Phí tạm tính": f"{x['phi_tam_tinh']}k",
                } for x in xe_list],
                use_container_width=True,
                hide_index=True,
            )

            st.divider()
            st.subheader("Thu phi xe ra")
            bien_so_ra = st.selectbox(
                "Chọn biển số", [x["bien_so"] for x in xe_list]
            )
            if st.button("Cho xe ra & thu phi", type="primary", key="btn_xe_ra"):
                ok, msg, _ = xe_ra(bien_so_ra)
                if ok:
                    st.success(msg)
                    st.balloons()
                    st.rerun()
                else:
                    st.error(msg)

    with tab_ls:
        if st.button("Lam moi", key="ref3"):
            st.rerun()

        doanh_thu = tong_doanh_thu_hom_nay()
        lich_su   = lay_lich_su(limit=100)
        da_ra     = [x for x in lich_su if x["trang_thai"] == "da_ra"]
        trong_bai = [x for x in lich_su if x["trang_thai"] == "trong_bai"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Doanh thu hôm nay", f"{doanh_thu}k")
        c2.metric("Lượt xe hôm nay",   len(da_ra))
        c3.metric("Xe trong bãi",      len(trong_bai))

        st.divider()
        if lich_su:
            st.dataframe(
                [{
                    "Biển số"   : x["bien_so"],
                    "Loại xe"   : x["ten_loai"] or "-",
                    "Chủ xe"    : x["ten_chu"]  or "Không rõ",
                    "Giờ vào"   : x["thoi_gian_vao"].strftime("%H:%M %d/%m") if x["thoi_gian_vao"] else "-",
                    "Giờ ra"    : x["thoi_gian_ra"].strftime("%H:%M %d/%m")  if x["thoi_gian_ra"]  else "Trong bãi",
                    "Phí (k)"   : x["phi_thu"] or 0,
                    "Trạng thái": "Đã ra" if x["trang_thai"] == "da_ra" else "Trong bãi",
                } for x in lich_su],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Chua co du lieu lich su.")