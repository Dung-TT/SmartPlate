import streamlit as st
import cv2
import numpy as np
from datetime import datetime
from pipeline import nhan_dien_bien_so
from database import (
    xe_vao, xe_ra,
    lay_xe_trong_bai, lay_lich_su,
    tong_doanh_thu_hom_nay
)

# CẤU HÌNH TRANG
st.set_page_config(
    page_title="Bãi Giữ Xe Thông Minh",
    layout="wide"
)

st.markdown("""
    <style>
        .stApp { background-color: #ffffff; }
        #MainMenu { visibility: hidden; }
        footer    { visibility: hidden; }
        header    { visibility: hidden; }
        .stTabs [data-baseweb="tab-list"] { gap: 12px; }
        .stTabs [data-baseweb="tab"] {
            font-size: 18px;
            font-weight: 600;
            padding: 12px 32px;
            background-color: #f1f5f9;
            border-radius: 8px 8px 0 0;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1C7293;
            color: #ffffff;
        }
    </style>
""", unsafe_allow_html=True)

st.title("Hệ thống quản lý bãi giữ xe thông minh")

# KHỞI TẠO SESSION STATE
if "loai_xe_detected"  not in st.session_state:
    st.session_state.loai_xe_detected  = "Xe máy"
if "ket_qua_pipeline"  not in st.session_state:
    st.session_state.ket_qua_pipeline  = []
if "last_upload"       not in st.session_state:
    st.session_state.last_upload       = ""

# 3 TAB CHÍNH
tab1, tab2, tab3 = st.tabs([
    "Nhận diện biển số",
    "Xe đang trong bãi",
    "Lịch sử & Doanh thu"
])

# TAB 1: NHẬN DIỆN
with tab1:
    st.subheader("Nhận diện biển số xe")

    col1, col2 = st.columns([1, 1])

    with col1:
        upload = st.file_uploader(
            "Upload ảnh xe",
            type=["jpg", "jpeg", "png"]
        )

        loai_xe_map = {"Xe máy": 1, "Ô tô": 2}

        # Label loại xe — tự cập nhật từ pipeline
        st.markdown(f"**Loại xe:** {st.session_state.loai_xe_detected}")

        col_vao, col_ra = st.columns(2)
        btn_vao = col_vao.button("Xe VAO", use_container_width=True, type="primary")
        btn_ra  = col_ra.button("Xe RA",  use_container_width=True)

    with col2:
        if upload:
            img_path = f"temp_{upload.name}"
            with open(img_path, "wb") as f:
                f.write(upload.getbuffer())

            st.image(upload, caption="Ảnh đầu vào", width="stretch")

            # Tự động nhận diện khi upload ảnh mới
            if upload.name != st.session_state.last_upload:
                with st.spinner("Đang nhận diện..."):
                    ket_qua = nhan_dien_bien_so(img_path, ghi_db=False)
                st.session_state.ket_qua_pipeline = ket_qua
                st.session_state.last_upload      = upload.name

                # Cập nhật loại xe từ biển số
                for item in ket_qua:
                    if item['hop_le']:
                        parts = item['bien_so_final'].split('-')
                        if len(parts) == 3 and len(parts[0]) == 2:
                            st.session_state.loai_xe_detected = "Xe máy"
                        else:
                            st.session_state.loai_xe_detected = "Ô tô"
                        break
                st.rerun()

            # Hiển thị kết quả
            ket_qua = st.session_state.ket_qua_pipeline
            if not ket_qua:
                st.warning("Không nhận diện được biển số!")
            else:
                for item in ket_qua:
                    bien_so = item['bien_so_final']
                    hop_le  = item['hop_le']

                    if hop_le:
                        st.success(f"Biển số: {bien_so}")

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("YOLO",    f"{item['yolo_conf']:.1%}")
                        m2.metric("OCR",     f"{item['ocr_conf']:.1%}")
                        m3.metric("Hợp lệ",  "Có")
                        m4.metric("Loại xe", st.session_state.loai_xe_detected)

                        if btn_vao:
                            loai_xe = loai_xe_map[st.session_state.loai_xe_detected]
                            ok, msg = xe_vao(bien_so, loai_xe)
                            if ok:
                                st.success(msg)
                            else:
                                st.warning(msg)

                        elif btn_ra:
                            ok, msg, phi = xe_ra(bien_so)
                            if ok:
                                st.success(msg)
                                st.balloons()
                            else:
                                st.error(msg)
                    else:
                        st.error(f"Biển số không hợp lệ: {item['bien_so_raw']}")

            result_img = cv2.imread("pipeline_result.jpg")
            if result_img is not None:
                result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                st.image(result_img, caption="Kết quả nhận diện", width="stretch")

    # Nhập thủ công
    st.divider()
    st.subheader("Nhập biển số thủ công")

    col3, col4 = st.columns([2, 1])
    bien_so_thu_cong = col3.text_input("Biển số", placeholder="VD: 51A-12345")
    loai_xe_tc       = col4.selectbox("Loại xe", ["Xe máy", "Ô tô"], key="tc")

    col_vao2, col_ra2 = st.columns(2)

    if col_vao2.button("Vào", key="vao_tc", use_container_width=True):
        if bien_so_thu_cong:
            ok, msg = xe_vao(bien_so_thu_cong.upper(), loai_xe_map[loai_xe_tc])
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

    if col_ra2.button("Ra", key="ra_tc", use_container_width=True):
        if bien_so_thu_cong:
            ok, msg, phi = xe_ra(bien_so_thu_cong.upper())
            if ok:
                st.success(msg)
            else:
                st.error(msg)

# TAB 2: XE TRONG BÃI
with tab2:
    st.subheader("Xe đang trong bãi")

    if st.button("Làm mới", key="refresh_tab2"):
        st.rerun()

    xe_list = lay_xe_trong_bai()

    if not xe_list:
        st.info("Bãi xe hiện đang trống.")
    else:
        st.metric("Tổng số xe", len(xe_list))
        st.dataframe(
            data=[{
                "Biển số"     : x["bien_so"],
                "Loại xe"     : x["ten_loai"],
                "Chủ xe"      : x["ten_chu"] or "Không rõ",
                "Giờ vào"     : x["thoi_gian_vao"].strftime("%H:%M %d/%m"),
                "Số giờ"      : f"{x['so_gio']}h",
                "Phí tạm tính": f"{x['phi_tam_tinh']}k",
            } for x in xe_list],
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("Thu phí xe ra")
        bien_so_ra = st.selectbox(
            "Chọn biển số",
            [x["bien_so"] for x in xe_list]
        )
        if st.button("Cho xe ra & thu phí", type="primary"):
            ok, msg, phi = xe_ra(bien_so_ra)
            if ok:
                st.success(msg)
                st.balloons()
                st.rerun()
            else:
                st.error(msg)

# TAB 3: LỊCH SỬ & DOANH THU
with tab3:
    st.subheader("Lịch sử vào/ra & Doanh thu")

    if st.button("Làm mới", key="refresh_tab3"):
        st.rerun()

    doanh_thu = tong_doanh_thu_hom_nay()
    lich_su   = lay_lich_su(limit=50)
    da_ra     = [x for x in lich_su if x["trang_thai"] == "da_ra"]
    trong_bai = [x for x in lich_su if x["trang_thai"] == "trong_bai"]

    col_dt1, col_dt2, col_dt3 = st.columns(3)
    col_dt1.metric("Doanh thu hôm nay", f"{doanh_thu}k")
    col_dt2.metric("Lượt xe hôm nay",   len(da_ra))
    col_dt3.metric("Xe trong bãi",      len(trong_bai))

    st.divider()

    if not lich_su:
        st.info("Chưa có dữ liệu lịch sử.")
    else:
        st.dataframe(
            data=[{
                "Biển số"   : x["bien_so"],
                "Loại xe"   : x["ten_loai"] or "-",
                "Chủ xe"    : x["ten_chu"]  or "Không rõ",
                "Giờ vào"   : x["thoi_gian_vao"].strftime("%H:%M %d/%m") if x["thoi_gian_vao"] else "-",
                "Giờ ra"    : x["thoi_gian_ra"].strftime("%H:%M %d/%m")  if x["thoi_gian_ra"]  else "Đang trong bãi",
                "Phí (k)"   : x["phi_thu"] or 0,
                "Trạng thái": "Đã ra" if x["trang_thai"] == "da_ra" else "Trong bãi",
            } for x in lich_su],
            use_container_width=True,
            hide_index=True
        )