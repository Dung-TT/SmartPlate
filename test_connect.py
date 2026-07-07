# test_connect.py
import pyodbc

SERVER   = r"DESKTOP-GGT6QNU\CSDLPTNHOM5"
DATABASE = "bai_xe"

CONNECTION_STRING = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    f"Trusted_Connection=yes;"
    f"TrustServerCertificate=yes;"
)

def get_connection():
    return pyodbc.connect(CONNECTION_STRING)

if __name__ == "__main__":
    try:
        conn = get_connection()
        cursor = conn.cursor()

        # Kiểm tra 3 bảng có đủ không
        cursor.execute("SELECT name FROM sys.tables ORDER BY name")
        tables = [row[0] for row in cursor.fetchall()]
        print(f"Kết nối thành công!")
        print(f"Các bảng trong database: {tables}")

        # Kiểm tra dữ liệu giá
        cursor.execute("SELECT * FROM phi_gui_xe")
        rows = cursor.fetchall()
        print(f"\nBảng giá:")
        for row in rows:
            print(f"  {row[1]}: {row[2]}k/giờ")

        conn.close()
    except Exception as e:
        print(f"Lỗi kết nối: {e}")