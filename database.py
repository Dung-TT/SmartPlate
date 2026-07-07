# database.py — SQLite (zero config, cross-platform)
import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "bai_xe.db")

# =============================================
# KHỞI TẠO SCHEMA
# =============================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS phi_gui_xe (
            id_loai   INTEGER PRIMARY KEY,
            ten_loai  TEXT NOT NULL,
            phi_moi_gio REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS xe_dang_ky (
            bien_so       TEXT PRIMARY KEY,
            ten_chu       TEXT,
            so_dien_thoai TEXT,
            loai_xe       INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS lich_su_vao_ra (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            bien_so        TEXT NOT NULL,
            thoi_gian_vao  TEXT NOT NULL,
            thoi_gian_ra   TEXT,
            loai_xe        INTEGER DEFAULT 1,
            phi_thu        REAL,
            trang_thai     TEXT DEFAULT 'trong_bai'
        );
    """)

    # Seed bảng phí nếu chưa có
    c.execute("SELECT COUNT(*) FROM phi_gui_xe")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO phi_gui_xe VALUES (?,?,?)",
            [(1, "Xe máy", 5.0), (2, "Ô tô", 10.0)]
        )

    conn.commit()
    conn.close()

init_db()

# =============================================
# HELPER
# =============================================
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _dt(s):
    """Parse chuỗi datetime từ SQLite."""
    if s is None:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None

# =============================================
# XE VÀO BÃI
# =============================================
def xe_vao(bien_so, loai_xe=1):
    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        SELECT id FROM lich_su_vao_ra
        WHERE bien_so = ? AND trang_thai = 'trong_bai'
    """, (bien_so,))
    if c.fetchone():
        conn.close()
        return False, "Xe đang trong bãi rồi!"

    row = c.execute(
        "SELECT loai_xe FROM xe_dang_ky WHERE bien_so = ?", (bien_so,)
    ).fetchone()
    if row:
        loai_xe = row["loai_xe"]

    thoi_gian_vao = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        INSERT INTO lich_su_vao_ra (bien_so, thoi_gian_vao, loai_xe)
        VALUES (?, ?, ?)
    """, (bien_so, thoi_gian_vao, loai_xe))

    conn.commit()
    conn.close()
    return True, f"Xe {bien_so} vào lúc {thoi_gian_vao[11:]}"

# =============================================
# XE RA BÃI
# =============================================
def xe_ra(bien_so):
    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        SELECT l.id, l.thoi_gian_vao, p.phi_moi_gio
        FROM lich_su_vao_ra l
        JOIN phi_gui_xe p ON l.loai_xe = p.id_loai
        WHERE l.bien_so = ? AND l.trang_thai = 'trong_bai'
        ORDER BY l.id DESC
    """, (bien_so,))
    row = c.fetchone()

    if not row:
        conn.close()
        return False, "Không tìm thấy xe trong bãi!", 0

    thoi_gian_ra = datetime.now()
    t_vao = _dt(row["thoi_gian_vao"])
    so_gio = (thoi_gian_ra - t_vao).total_seconds() / 3600
    so_gio = max(so_gio, 0.5)
    phi = round(so_gio * row["phi_moi_gio"], 1)

    c.execute("""
        UPDATE lich_su_vao_ra
        SET thoi_gian_ra = ?, phi_thu = ?, trang_thai = 'da_ra'
        WHERE id = ?
    """, (thoi_gian_ra.strftime("%Y-%m-%d %H:%M:%S"), phi, row["id"]))

    conn.commit()
    conn.close()
    return True, f"Xe {bien_so} ra — phí: {phi}k", phi

# =============================================
# TRA CỨU BIỂN SỐ
# =============================================
def tra_cuu_bien_so(bien_so):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT l.bien_so, l.thoi_gian_vao, p.ten_loai,
               p.phi_moi_gio, x.ten_chu, x.so_dien_thoai
        FROM lich_su_vao_ra l
        LEFT JOIN phi_gui_xe p ON l.loai_xe = p.id_loai
        LEFT JOIN xe_dang_ky x ON l.bien_so = x.bien_so
        WHERE l.bien_so = ? AND l.trang_thai = 'trong_bai'
    """, (bien_so,))
    row = c.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "bien_so"      : row["bien_so"],
        "thoi_gian_vao": _dt(row["thoi_gian_vao"]),
        "ten_loai"     : row["ten_loai"],
        "phi_moi_gio"  : row["phi_moi_gio"],
        "ten_chu"      : row["ten_chu"],
        "so_dien_thoai": row["so_dien_thoai"],
    }

# =============================================
# DANH SÁCH XE TRONG BÃI
# =============================================
def lay_xe_trong_bai():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT l.bien_so, l.thoi_gian_vao, p.ten_loai,
               p.phi_moi_gio, x.ten_chu,
               ROUND((julianday('now','localtime') - julianday(l.thoi_gian_vao)) * 24, 1) AS so_gio,
               ROUND((julianday('now','localtime') - julianday(l.thoi_gian_vao)) * 24
                     * p.phi_moi_gio, 1) AS phi_tam_tinh
        FROM lich_su_vao_ra l
        LEFT JOIN phi_gui_xe p ON l.loai_xe = p.id_loai
        LEFT JOIN xe_dang_ky x ON l.bien_so = x.bien_so
        WHERE l.trang_thai = 'trong_bai'
        ORDER BY l.thoi_gian_vao DESC
    """)
    rows = c.fetchall()
    conn.close()
    return [
        {
            "bien_so"      : r["bien_so"],
            "thoi_gian_vao": _dt(r["thoi_gian_vao"]),
            "ten_loai"     : r["ten_loai"],
            "phi_moi_gio"  : r["phi_moi_gio"],
            "ten_chu"      : r["ten_chu"],
            "so_gio"       : r["so_gio"] or 0,
            "phi_tam_tinh" : r["phi_tam_tinh"] or 0,
        }
        for r in rows
    ]

# =============================================
# LỊCH SỬ VÀO/RA
# =============================================
def lay_lich_su(limit=50):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT l.bien_so, l.thoi_gian_vao, l.thoi_gian_ra,
               l.phi_thu, l.trang_thai, p.ten_loai, x.ten_chu
        FROM lich_su_vao_ra l
        LEFT JOIN phi_gui_xe p ON l.loai_xe = p.id_loai
        LEFT JOIN xe_dang_ky x ON l.bien_so = x.bien_so
        ORDER BY l.id DESC
        LIMIT ?
    """, (limit,))
    rows = c.fetchall()
    conn.close()
    return [
        {
            "bien_so"      : r["bien_so"],
            "thoi_gian_vao": _dt(r["thoi_gian_vao"]),
            "thoi_gian_ra" : _dt(r["thoi_gian_ra"]),
            "phi_thu"      : r["phi_thu"],
            "trang_thai"   : r["trang_thai"],
            "ten_loai"     : r["ten_loai"],
            "ten_chu"      : r["ten_chu"],
        }
        for r in rows
    ]

# =============================================
# DOANH THU HÔM NAY
# =============================================
def tong_doanh_thu_hom_nay():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT COALESCE(SUM(phi_thu), 0)
        FROM lich_su_vao_ra
        WHERE DATE(thoi_gian_ra, 'localtime') = DATE('now', 'localtime')
        AND trang_thai = 'da_ra'
    """)
    row = c.fetchone()
    conn.close()
    return row[0]

# =============================================
# CHẠY THỬ
# =============================================
if __name__ == "__main__":
    print(f"DB: {DB_PATH}\n")

    ok, msg = xe_vao("51A-12345", loai_xe=1)
    print(msg)

    info = tra_cuu_bien_so("51A-12345")
    print(f"Tra cứu: {info}")

    xe_list = lay_xe_trong_bai()
    print(f"Xe trong bãi: {len(xe_list)} xe")

    ok, msg, phi = xe_ra("51A-12345")
    print(msg)

    print(f"Doanh thu hôm nay: {tong_doanh_thu_hom_nay()}k")