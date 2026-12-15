


import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"  # Ép matplotlib dùng thư mục /tmp được phép ghi trên Vercel
import io
import json
import httpx
from typing import List, Literal
from fastapi import FastAPI, Request
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from anastruct import SystemElements

import matplotlib
matplotlib.use("Agg")  # Chạy chế độ không màn hình trên server Vercel
import matplotlib.pyplot as plt

app = FastAPI()

# Đã gắn trực tiếp Key của bạn (ưu tiên biến môi trường trên Vercel nếu có)
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_API_URL = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

# ==========================================
# 1. CẤU TRÚC DỮ LIỆU KẾT CẤU (SCHEMA)
# ==========================================
class Node(BaseModel):
    id: int = Field(description="ID của nút, đánh số từ 1")
    x: float = Field(description="Tọa độ X (mét)")
    y: float = Field(description="Tọa độ Y (mét), dầm ngang thì y=0")

class Element(BaseModel):
    node_start: int = Field(description="ID nút đầu")
    node_end: int = Field(description="ID nút cuối")

class Support(BaseModel):
    node_id: int = Field(description="ID nút đặt gối tựa")
    type: Literal["hinged", "roll", "fixed"] = Field(
        description="Loại gối: 'hinged' (gối cố định), 'roll' (gối di động), 'fixed' (ngàm)"
    )

class PointLoad(BaseModel):
    node_id: int = Field(description="ID nút đặt lực tập trung")
    Fx: float = Field(default=0.0, description="Lực ngang X (kN), hướng sang phải là dương")
    Fy: float = Field(default=0.0, description="Lực đứng Y (kN), hướng lên là dương, xuống là âm")
    Mz: float = Field(default=0.0, description="Momen tập trung (kNm), ngược chiều kim đồng hồ là dương")

class DistributedLoad(BaseModel):
    element_id: int = Field(description="Số thứ tự phần tử thanh (tính từ 1)")
    q: float = Field(description="Cường độ lực phân bố đều (kN/m), hướng xuống là âm")

class StructuralModel(BaseModel):
    nodes: List[Node]
    elements: List[Element]
    supports: List[Support]
    point_loads: List[PointLoad]
    distributed_loads: List[DistributedLoad]

# ==========================================
# 2. HÀM GỌI GEMINI ĐỌC ẢNH SƠ ĐỒ TÍNH
# ==========================================
def parse_image_to_structure(img: Image.Image) -> StructuralModel:
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = """
    Bạn là kỹ sư kết cấu chuyên về Sức bền vật liệu.
    Hãy đọc ảnh sơ đồ tính này và trích xuất chính xác hình học, liên kết gối tựa và tải trọng.
    Quy ước:
    - Gốc (0, 0) tại nút ngoài cùng bên trái.
    - Trục X sang phải (mét), Trục Y hướng lên trên (mét).
    - Lực hướng xuống là ÂM (-), hướng lên là DƯƠNG (+).
    - Momen ngược chiều kim đồng hồ là DƯƠNG (+), cùng chiều kim đồng hồ là ÂM (-).
    - Chia nhỏ thanh tại các điểm đặt lực tập trung hoặc gối tựa để tạo thành các nút.
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[img, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=StructuralModel,
            temperature=0.1,
        ),
    )
    return StructuralModel(**json.loads(response.text))

# ==========================================
# 3. GIẢI CƠ HỌC & XUẤT ẢNH BIỂU ĐỒ TRÊN RAM
# ==========================================
def fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def solve_structure(model: StructuralModel):
    ss = SystemElements()
    node_coords = {n.id: [n.x, n.y] for n in model.nodes}

    for el in model.elements:
        ss.add_element(location=[node_coords[el.node_start], node_coords[el.node_end]])

    for sup in model.supports:
        nid = ss.find_node_id(node_coords[sup.node_id])
        if sup.type == "hinged":
            ss.add_support_hinged(node_id=nid)
        elif sup.type == "roll":
            ss.add_support_roll(node_id=nid, direction=2)
        elif sup.type == "fixed":
            ss.add_support_fixed(node_id=nid)

    for pl in model.point_loads:
        nid = ss.find_node_id(node_coords[pl.node_id])
        if pl.Fx != 0 or pl.Fy != 0:
            ss.point_load(node_id=nid, Fx=pl.Fx, Fy=pl.Fy)
        if pl.Mz != 0:
            ss.moment_load(node_id=nid, Ty=-pl.Mz)

    for dl in model.distributed_loads:
        ss.q_load(q=dl.q, element_id=dl.element_id, direction="y")

    ss.solve()

    # Tổng hợp text phản lực gối tựa
    lines = ["✅ **KẾT QUẢ PHẢN LỰC GỐI TỰA:**"]
    for nid, r in ss.reaction_forces.items():
        lines.append(f"• Nút {nid}: Fx = `{r.Fx:.2f}` kN | Fy = `{r.Fy:.2f}` kN | M = `{r.Ty:.2f}` kNm")
    reaction_text = "\n".join(lines)

    # Xuất 4 biểu đồ dạng bytes
    images = {
        "sodo.png": fig_to_bytes(ss.show_structure(show=False)),
        "lucdoc_N.png": fig_to_bytes(ss.show_axial_force(show=False)),
        "luccat_Q.png": fig_to_bytes(ss.show_shear_force(show=False)),
        "momen_M.png": fig_to_bytes(ss.show_bending_moment(show=False)),
    }
    return reaction_text, images

# ==========================================
# 4. ENDPOINT WEBHOOK NHẬN TIN NHẮN TELEGRAM
# ==========================================
@app.post("/api/webhook")
async def telegram_webhook(request: Request):
    data = await request.json()
    message = data.get("message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]

    async with httpx.AsyncClient(timeout=25.0) as client:
        # Nếu người dùng gửi ảnh
        if "photo" in message:
            await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                "chat_id": chat_id,
                "text": "⏳ Đang nhận diện sơ đồ tính và vẽ biểu đồ nội lực..."
            })

            try:
                # Lấy ảnh độ phân giải cao nhất
                file_id = message["photo"][-1]["file_id"]
                file_info = (await client.get(f"{TELEGRAM_API_URL}/getFile?file_id={file_id}")).json()
                file_path = file_info["result"]["file_path"]

                # Tải ảnh về RAM
                img_bytes = (await client.get(f"https://api.telegram.org/file/bot{TELEGRAM_TOKEN}/{file_path}")).content
                img = Image.open(io.BytesIO(img_bytes))

                # AI đọc ảnh + Giải SBVL
                parsed_model = parse_image_to_structure(img)
                reaction_text, images = solve_structure(parsed_model)

                # Gửi kết quả phản lực
                await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                    "chat_id": chat_id,
                    "text": reaction_text,
                    "parse_mode": "Markdown"
                })

                # Gửi album 4 ảnh biểu đồ
                media = [
                    {"type": "photo", "media": "attach://sodo.png", "caption": "1. Sơ đồ tính AI nhận diện"},
                    {"type": "photo", "media": "attach://lucdoc_N.png", "caption": "2. Biểu đồ lực dọc (N)"},
                    {"type": "photo", "media": "attach://luccat_Q.png", "caption": "3. Biểu đồ lực cắt (Q)"},
                    {"type": "photo", "media": "attach://momen_M.png", "caption": "4. Biểu đồ momen uốn (M)"},
                ]
                files = {name: (name, img_data, "image/png") for name, img_data in images.items()}
                await client.post(
                    f"{TELEGRAM_API_URL}/sendMediaGroup",
                    data={"chat_id": str(chat_id), "media": json.dumps(media)},
                    files=files
                )

            except Exception as e:
                await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                    "chat_id": chat_id,
                    "text": f"❌ Lỗi khi giải bài toán: {str(e)}\nBạn hãy thử chụp rõ nét kích thước và giá trị lực hơn nhé."
                })
        else:
            await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                "chat_id": chat_id,
                "text": "👋 Hãy gửi cho mình **hình ảnh sơ đồ tính** (dầm, khung phẳng có ghi rõ kích thước và lực), mình sẽ tính phản lực gối tựa và vẽ biểu đồ N, Q, M giúp bạn!"
            })

    return {"ok": True}

@app.get("/")
def health_check():
    return {"status": "SBVL AI Bot is running on Vercel!"}
