import re

# =============================================
# BẢNG CHUYỂN ĐỔI KÝ TỰ
# =============================================
CHU_SANG_SO = {
    'O': '0', 'I': '1', 'L': '1', 'l': '1',
    'Z': '2', 'S': '5', 'G': '6', 'T': '7', 'B': '8',
}
SO_SANG_CHU = {
    '0': 'O', '1': 'I', '2': 'Z', '4': 'A',
    '5': 'S', '6': 'G', '8': 'B',
}

def so_hoa(c):  return CHU_SANG_SO.get(c.upper(), c.upper())
def chu_hoa(c): return SO_SANG_CHU.get(c, c.upper())
def ep_so(s):   return ''.join(so_hoa(c) for c in s)
def ep_chu(s):  return ''.join(chu_hoa(c) for c in s)

# =============================================
# PATTERNS VALIDATE
# =============================================
PATTERNS = [
    # Ngoại giao — đứng đầu tránh nhầm oto_dan_su
    re.compile(r'^\d{2}(NG|NN|QT|CV|CD|CH)[-]\d{3}[.\-]\d{2}$', re.IGNORECASE),
    # Ô tô dân sự + taxi
    re.compile(r'^\d{2}(?:[A-Z]{1,2}|[A-Z]\d)[-](?:\d{3,4}[.\-]\d{2}|\d{4,5})$', re.IGNORECASE),
    # Xe máy mới (từ 8/2023): 29-AA-123.45
    re.compile(r'^\d{2}-[A-Z]{2}[-\s]\d{3}[.\-]\d{2}$', re.IGNORECASE),
    # Xe máy cũ: 59-P1-664.80 | 29H1-456.78 | 29-H1-56789
    re.compile(r'^\d{2}[-]?[A-Z]\d[-\s]?(?:\d{3}[.\-]\d{2}|\d{4,5})$', re.IGNORECASE),
    # Quân sự
    re.compile(r'^[A-Z]{2}[-]\d{3}(RM|BM|RMC)?$', re.IGNORECASE),
    re.compile(r'^[A-Z]{2}[-]\d{4}$', re.IGNORECASE),
    # Chuyên dùng
    re.compile(r'^[A-Z]{2}[LSX][-]\d{4}$', re.IGNORECASE),
]

def hop_le_bien_so(bs):
    bs = bs.strip().upper()
    return any(p.match(bs) for p in PATTERNS)

# =============================================
# CHUẨN HÓA THÔ
# =============================================
def chuan_hoa_bien_so(text_raw):
    text = text_raw.strip().upper()
    text = re.sub(r'[\s:]+', '-', text)
    text = re.sub(r'-{2,}', '-', text)
    text = re.sub(r'[^A-Z0-9.\-]', '', text)
    return text

# =============================================
# TRÍCH XUẤT BIỂN SỐ KHỎI CHUỖI RÁC
# =============================================
def trich_bien_so(text_raw):
    text = text_raw.upper().strip()
    text = re.sub(r'[^A-Z0-9.\-\s]', '', text)
    text = re.sub(r'([A-Z])\.([A-Z0-9])', r'\1-\2', text)
    text = re.sub(r'([0-9])\.([A-Z])', r'\1-\2', text)

    patterns = [
        r'\d{2}-[A-Z]{2}-\d{3}\.\d{2}',
        r'\d{2}-[A-Z]{2}-\d{4,5}',
        r'\d{2}-[A-Z][0-9]-\d{3}\.\d{2}',
        r'\d{2}-[A-Z][0-9]-\d{4,5}',
        r'\d{2}[A-Z]-\d{3}\.\d{2}',
        r'\d{2}[A-Z]-\d{4,5}',
        r'\d{2}[A-Z]{2}-\d{3}\.\d{2}',
        r'\d{2}[A-Z]{2}-\d{4,5}',
        r'\d{2}[A-Z][0-9]-\d{3}\.\d{2}',
        r'\d{2}[A-Z][0-9]-\d{4,5}',
        r'\d{2}[A-Z]{2}\d{4,5}',
        r'\d{2}[A-Z]\d{5,6}',
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            found = m.group(0).strip()
            print(f"  [Trích xuất]: '{found}'")
            return found

    print(f"  [Trích xuất]: không tìm thấy pattern")
    return text_raw

# =============================================
# SỬA THEO VỊ TRÍ
# =============================================
def sua_theo_vi_tri(text):
    text = re.sub(r'^(\d{2})\.([A-Z])', r'\1-\2', text)
    parts = text.split('-')

    if len(parts) == 2:
        p0, p1 = parts
        if len(p0) >= 3:
            so_tinh = ep_so(p0[:2])
            seri    = chu_hoa(p0[2])
            extra   = ep_so(p0[3:]) if len(p0) > 3 else ''
            p0_new  = so_tinh + seri + extra
        else:
            p0_new = ep_so(p0)
        p1_new = '.'.join(ep_so(x) for x in p1.split('.'))
        result = p0_new + '-' + p1_new
        print(f"  [Sửa vị trí ô tô]: '{result}'")
        return result

    elif len(parts) == 3:
        p0, p1, p2 = parts
        p0_new = ep_so(p0)
        if len(p1) >= 1:
            c0 = chu_hoa(p1[0])
            if len(p1) >= 2:
                c1 = ep_so(p1[1]) if p1[1].isdigit() else p1[1].upper()
                p1_new = c0 + c1
            else:
                p1_new = c0
        else:
            p1_new = p1
        p2_new = '.'.join(ep_so(x) for x in p2.split('.'))
        result = p0_new + '-' + p1_new + '-' + p2_new
        print(f"  [Sửa vị trí xe máy]: '{result}'")
        return result

    elif len(parts) == 1:
        p = parts[0]
        m = re.match(r'^(\d{2})([A-Z]{2})(\d+)$', p)
        if m:
            so, seri, duoi = m.groups()
            result = ep_so(so) + '-' + seri + '-' + ep_so(duoi)
            print(f"  [Sửa vị trí xe máy thiếu dấu]: '{result}'")
            return result
        m = re.match(r'^(\d{2})([A-Z])(\d)(\d+)$', p)
        if m:
            so, chu, seri_so, duoi = m.groups()
            result = ep_so(so) + '-' + chu + seri_so + '-' + ep_so(duoi)
            print(f"  [Sửa vị trí xe máy thiếu dấu]: '{result}'")
            return result
        if len(p) >= 7:
            result = ep_so(p[:2]) + chu_hoa(p[2]) + '-' + ep_so(p[3:])
            print(f"  [Sửa vị trí ô tô thiếu dấu]: '{result}'")
            return result

    print(f"  [Sửa vị trí]: giữ nguyên '{text}'")
    return text

# =============================================
# FORMAT VỀ DẠNG CHUẨN
# =============================================
def chuan_hoa_ve_dang_chuan(text, mau_bien=None, loai_xe=None):
    """Chỉ format, không validate — validation do hop_le_bien_so()"""
    clean = re.sub(r'[.\-]', '', text)
    la_o_to   = (mau_bien == "vang") or (loai_xe == "o_to")
    la_xe_may = (loai_xe == "xe_may") and (mau_bien != "vang")

    # Khi không có context: dùng số dấu gạch làm tiebreak
    # 1 gạch (74A-093.93) → ô tô | 2 gạch (59-T1-832.03) → xe máy
    if not la_o_to and not la_xe_may:
        so_gach = text.count('-')
        if so_gach == 1:
            la_o_to = True
        elif so_gach >= 2:
            la_xe_may = True

    # Xe máy 2 chữ: XX-AB-NNN.NN | XX-AB-NNNN
    m = re.match(r'^(\d{2})([A-Z]{2})(\d{4,5})$', clean)
    if m and not la_o_to:
        so, chu, duoi = m.groups()
        so = ep_so(so)
        if len(duoi) == 5:
            return f"{so}-{chu}-{duoi[:3]}.{duoi[3:]}"
        return f"{so}-{chu}-{duoi}"

    # Xe máy chữ+số: XX-A1-NNN.NN | XX-A1-NNNN
    m = re.match(r'^(\d{2})([A-Z])(\d)(\d{4,5})$', clean)
    if m and not la_o_to:
        so, chu, seri_so, duoi = m.groups()
        so = ep_so(so)
        if len(duoi) == 5:
            return f"{so}-{chu}{seri_so}-{duoi[:3]}.{duoi[3:]}"
        return f"{so}-{chu}{seri_so}-{duoi}"

    # Ô tô 2 dòng: XX[A]-NNN.NN
    m = re.match(r'^(\d{2})([A-Z])(\d{5})$', clean)
    if m and not la_xe_may:
        so, chu, duoi = m.groups()
        return f"{ep_so(so)}{chu}-{duoi[:3]}.{duoi[3:]}"

    # Ô tô 1 dòng: XX[A]-NNNN
    m = re.match(r'^(\d{2})([A-Z])(\d{4})$', clean)
    if m and not la_xe_may:
        so, chu, duoi = m.groups()
        return f"{ep_so(so)}{chu}-{duoi}"

    # Ô tô seri 2 ký tự: XX[AB]-NNNN(N)
    m = re.match(r'^(\d{2})([A-Z]{2})(\d{4,5})$', clean)
    if m and not la_xe_may:
        so, seri, duoi = m.groups()
        if len(duoi) == 5:
            return f"{ep_so(so)}{seri}-{duoi[:3]}.{duoi[3:]}"
        return f"{ep_so(so)}{seri}-{duoi}"

    # Ô tô seri chữ+số: XX[A1]-NNNN(N)
    m = re.match(r'^(\d{2})([A-Z]\d)(\d{4,5})$', clean)
    if m and not la_xe_may:
        so, seri, duoi = m.groups()
        if len(duoi) == 5:
            return f"{ep_so(so)}{seri}-{duoi[:3]}.{duoi[3:]}"
        return f"{ep_so(so)}{seri}-{duoi}"

    return text

# =============================================
# HÀM TỔNG HỢP
# =============================================
def xu_ly_bien_so(text_raw, mau_bien=None, loai_xe=None):
    print(f"  OCR thô      : {text_raw}")

    text = trich_bien_so(text_raw)
    print(f"  Sau trích xuất: {text}")

    text = chuan_hoa_bien_so(text)
    print(f"  Sau chuẩn hóa: {text}")

    text = sua_theo_vi_tri(text)
    print(f"  Sau sửa vị trí: {text}")

    text_final = chuan_hoa_ve_dang_chuan(text, mau_bien=mau_bien, loai_xe=loai_xe)
    hop_le     = hop_le_bien_so(text_final)

    if hop_le:
        print(f"  Kết quả      : {text_final} ✓")
        return text_final, True
    else:
        print(f"  Kết quả      : {text_final} ✗")
        return text_final, False

# =============================================
# TEST
# =============================================
if __name__ == "__main__":
    cases = [
        ("74A-093.93",   None,    None,      "74A-093.93"),
        ("T4A-093.93",   None,    None,      "74A-093.93"),
        ("51H-565.71",   None,    "o_to",    "51H-565.71"),
        ("59-LA-229.76", None,    "xe_may",  "59-LA-229.76"),
        ("59-T1-832.03", None,    "xe_may",  "59-T1-832.03"),
        ("54-T5-8811",   None,    "xe_may",  "54-T5-8811"),
        ("55-Y7-0246",   None,    "xe_may",  "55-Y7-0246"),
        ("63E-000.06",   "vang",  "o_to",    "63E-000.06"),
        ("54.T5-8811",   None,    "xe_may",  "54-T5-8811"),
        ("59LA-0L2.84",  None,    "xe_may",  "59-LA-012.84"),
        ("6L-B2-145.76", None,    "xe_may",  "61-B2-145.76"),
    ]

    import io, contextlib
    dung = 0
    for text_in, mau, loai, expect in cases:
        with contextlib.redirect_stdout(io.StringIO()):
            ket_qua, hop_le = xu_ly_bien_so(text_in, mau_bien=mau, loai_xe=loai)
        ok = ket_qua == expect
        if ok: dung += 1
        print(f"{'✓' if ok else '✗'} {text_in:20s} → {ket_qua:20s} (expect: {expect})")
    print(f"\n{dung}/{len(cases)} đúng")