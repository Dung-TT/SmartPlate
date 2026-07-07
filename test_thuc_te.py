# test_thuc_te.py
import os
from pipeline import nhan_dien_bien_so

# =============================================
# Test nhiều ảnh cùng lúc
# =============================================
# Đặt ảnh vào thư mục "test_imgs" trong project
TEST_FOLDER = "test_imgs"
os.makedirs(TEST_FOLDER, exist_ok=True)

def test_nhieu_anh(folder):
    anh_list = [f for f in os.listdir(folder)
                if f.endswith(('.jpg', '.jpeg', '.png'))]

    if not anh_list:
        print("Chưa có ảnh trong thư mục test_imgs!")
        print("Copy ảnh biển số vào thư mục test_imgs rồi chạy lại.")
        return

    print(f"Tìm thấy {len(anh_list)} ảnh\n")
    print("=" * 50)

    tong = len(anh_list)
    detect_duoc = 0
    hop_le = 0

    for anh in anh_list:
        duong_dan = os.path.join(folder, anh)
        print(f"\nFile: {anh}")
        print("-" * 30)

        ket_qua = nhan_dien_bien_so(duong_dan)

        if ket_qua:
            detect_duoc += 1
            for item in ket_qua:
                if item['hop_le']:
                    hop_le += 1
                    print(f"Biển số: {item['bien_so_final']} ✓")
                else:
                    print(f"Biển số: {item['bien_so_final']} — không hợp lệ ✗")
        else:
            print("Không detect được biển số")

        print("=" * 50)

    # Thống kê
    print(f"\n=== THỐNG KÊ ===")
    print(f"Tổng ảnh test    : {tong}")
    print(f"Detect được      : {detect_duoc}/{tong} "
          f"({detect_duoc/tong:.0%})")
    print(f"Biển số hợp lệ   : {hop_le}/{tong} "
          f"({hop_le/tong:.0%})")

if __name__ == "__main__":
    test_nhieu_anh(TEST_FOLDER)