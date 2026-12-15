import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"  # Fix lỗi quyền ghi thư mục tạm của matplotlib trên Vercel

import io
import json
import math
import httpx
import numpy as np
from typing import List, Literal
from fastapi import FastAPI, Request
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = FastAPI()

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
    q: float = Field(description="Cường độ lực phân bố đều vuông góc thanh (kN/m), hướng xuống là âm")

class StructuralModel(BaseModel):
    nodes: List[Node]
    elements: List[Element]
    supports: List[Support]
    point_loads: List[PointLoad]
    distributed_loads: List[DistributedLoad]

# ==========================================
# 2. GEMINI AI ĐỌC ẢNH SƠ ĐỒ TÍNH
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
    - Chia nhỏ thanh tại tất cả các điểm đặt lực tập trung hoặc gối tựa để tạo thành các nút.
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
# 3. BỘ GIẢI PHẦN TỬ HỮU HẠN 2D THUẦN NUMPY & VẼ BIỂU ĐỒ
# ==========================================
def fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def solve_and_plot(model: StructuralModel):
    node_map = {n.id: idx for idx, n in enumerate(model.nodes)}
    n_nodes = len(model.nodes)
    ndof = 3 * n_nodes

    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)
    EA = 2.1e7  # Độ cứng dọc quy ước
    EI = 2.1e5  # Độ cứng uốn quy ước

    # Lực tập trung tại nút
    for pl in model.point_loads:
        idx = node_map[pl.node_id]
        F[3*idx] += pl.Fx
        F[3*idx + 1] += pl.Fy
        F[3*idx + 2] += pl.Mz

    q_map = {dl.element_id: dl.q for dl in model.distributed_loads}
    elem_data = []

    for e_idx, el in enumerate(model.elements, start=1):
        i = node_map[el.node_start]
        j = node_map[el.node_end]
        x1, y1 = model.nodes[i].x, model.nodes[i].y
        x2, y2 = model.nodes[j].x, model.nodes[j].y
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L

        # Ma trận độ cứng địa phương
        k_loc = np.array([
            [EA/L, 0, 0, -EA/L, 0, 0],
            [0, 12*EI/L**3, 6*EI/L**2, 0, -12*EI/L**3, 6*EI/L**2],
            [0, 6*EI/L**2, 4*EI/L, 0, -6*EI/L**2, 2*EI/L],
            [-EA/L, 0, 0, EA/L, 0, 0],
            [0, -12*EI/L**3, -6*EI/L**2, 0, 12*EI/L**3, -6*EI/L**2],
            [0, 6*EI/L**2, 2*EI/L, 0, -6*EI/L**2, 4*EI/L]
        ])

        T = np.array([
            [c, s, 0, 0, 0, 0],
            [-s, c, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, c, s, 0],
            [0, 0, 0, -s, c, 0],
            [0, 0, 0, 0, 0, 1]
        ])

        k_glob = T.T @ k_loc @ T
        dofs = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
        for r in range(6):
            for col in range(6):
                K[dofs[r], dofs[col]] += k_glob[r, col]

        # Tải phân bố đều trên phần tử
        q = q_map.get(e_idx, 0.0)
        f_loc_eq = np.array([0.0, q*L/2, q*L**2/12, 0.0, q*L/2, -q*L**2/12])
        f_glob_eq = T.T @ f_loc_eq
        for r in range(6):
            F[dofs[r]] += f_glob_eq[r]

        elem_data.append((e_idx, x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q))

    # Điều kiện biên (gối tựa)
    fixed_dofs = []
    for sup in model.supports:
        idx = node_map[sup.node_id]
        if sup.type == "fixed":
            fixed_dofs.extend([3*idx, 3*idx+1, 3*idx+2])
        elif sup.type == "hinged":
            fixed_dofs.extend([3*idx, 3*idx+1])
        elif sup.type == "roll":
            fixed_dofs.append(3*idx+1)

    fixed_dofs = sorted(list(set(fixed_dofs)))
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

    U = np.zeros(ndof)
    U[free_dofs] = np.linalg.solve(K[np.ix_(free_dofs, free_dofs)], F[free_dofs])
    R_global = K @ U - F

    # Text phản lực gối tựa
    lines = ["✅ **KẾT QUẢ PHẢN LỰC GỐI TỰA:**"]
    for sup in model.supports:
        idx = node_map[sup.node_id]
        rx = R_global[3*idx] if 3*idx in fixed_dofs else 0.0
        ry = R_global[3*idx+1] if 3*idx+1 in fixed_dofs else 0.0
        rm = R_global[3*idx+2] if 3*idx+2 in fixed_dofs else 0.0
        lines.append(f"• Nút {sup.node_id} ({sup.type}): Fx = `{rx:.2f}` kN | Fy = `{ry:.2f}` kN | M = `{rm:.2f}` kNm")
    reaction_text = "\n".join(lines)

    # Tính nội lực dọc theo từng thanh để vẽ biểu đồ
    all_N, all_Q, all_M = [], [], []
    segments = []
    for (e_idx, x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q) in elem_data:
        u_loc = T @ U[dofs]
        f_end = k_loc @ u_loc - f_loc_eq  # [N1, Q1, M1, N2, Q2, M2]
        N1, Q1, M1 = -f_end[0], f_end[1], -f_end[2]
        xs = np.linspace(0, L, 30)
        Ns = np.full_like(xs, N1)
        Qs = Q1 + q * xs
        Ms = M1 + Q1 * xs + 0.5 * q * xs**2
        all_N.extend(Ns)
        all_Q.extend(Qs)
        all_M.extend(Ms)
        segments.append((x1, y1, x2, y2, L, c, s, xs, Ns, Qs, Ms))

    max_len = max([seg[4] for seg in segments] + [1.0])

    def plot_diagram(mode: str, title: str, color: str):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_aspect("equal", adjustable="datalim")

        vals = all_N if mode == "N" else (all_Q if mode == "Q" else all_M)
        max_v = max([abs(v) for v in vals] + [1e-6])
        scale = (0.25 * max_len) / max_v if max_v > 1e-5 else 0.0

        for (x1, y1, x2, y2, L, c, s, xs, Ns, Qs, Ms) in segments:
            ax.plot([x1, x2], [y1, y2], "k-", linewidth=2.5)
            if mode == "STRUCT":
                continue
            arr = Ns if mode == "N" else (Qs if mode == "Q" else -Ms) # M vẽ về thớ căng
            bx = x1 + xs * c
            by = y1 + xs * s
            px = bx - arr * scale * s
            py = by + arr * scale * c
            ax.plot(px, py, color=color, linewidth=1.5)
            ax.fill(np.concatenate([bx, px[::-1]]), np.concatenate([by, py[::-1]]), color=color, alpha=0.25)

            real_arr = Ns if mode == "N" else (Qs if mode == "Q" else Ms)
            for k in [0, -1]:
                if abs(real_arr[k]) > 1e-3:
                    ax.text(px[k], py[k], f"{real_arr[k]:.2f}", fontsize=8, color=color, fontweight="bold")

        # Vẽ nút & gối tựa
        for n in model.nodes:
            ax.plot(n.x, n.y, "ko", markersize=5)
            if mode == "STRUCT":
                ax.text(n.x, n.y + 0.08*max_len, f"N{n.id}", fontsize=9, ha="center", fontweight="bold")
        for sup in model.supports:
            n = model.nodes[node_map[sup.node_id]]
            marker = "^" if sup.type == "hinged" else ("o" if sup.type == "roll" else "s")
            ax.plot(n.x, n.y - 0.04*max_len, marker=marker, markersize=9, color="red")

        return fig_to_bytes(fig)

    images = {
        "sodo.png": plot_diagram("STRUCT", "1. SƠ ĐỒ TÍNH AI NHẬN DIỆN", "black"),
        "lucdoc_N.png": plot_diagram("N", "2. BIỂU ĐỒ LỰC DỌC N (kN)", "green"),
        "luccat_Q.png": plot_diagram("Q", "3. BIỂU ĐỒ LỰC CẮT Q (kN)", "blue"),
        "momen_M.png": plot_diagram("M", "4. BIỂU ĐỒ MOMEN UỐN M (kNm - Vẽ thớ căng)", "crimson"),
    }
    return reaction_text, images

# ==========================================
# 4. ENDPOINT WEBHOOK TELEGRAM
# ==========================================
@app.post("/api/webhook")
async def telegram_webhook(request: Request):
    data = await request.json()
    message = data.get("message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]

    async with httpx.AsyncClient(timeout=25.0) as client:
        if "photo" in message:
            await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                "chat_id": chat_id,
                "text": "⏳ Đang nhận diện sơ đồ tính và vẽ biểu đồ nội lực..."
            })

            try:
                file_id = message["photo"][-1]["file_id"]
                file_info = (await client.get(f"{TELEGRAM_API_URL}/getFile?file_id={file_id}")).json()
                file_path = file_info["result"]["file_path"]

                img_bytes = (await client.get(f"https://api.telegram.org/file/bot{TELEGRAM_TOKEN}/{file_path}")).content
                img = Image.open(io.BytesIO(img_bytes))

                parsed_model = parse_image_to_structure(img)
                reaction_text, images = solve_and_plot(parsed_model)

                await client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                    "chat_id": chat_id,
                    "text": reaction_text,
                    "parse_mode": "Markdown"
                })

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
                "text": "👋 Hãy gửi cho mình hình ảnh sơ đồ tính (dầm, khung phẳng có ghi rõ kích thước và lực), mình sẽ tính phản lực gối tựa và vẽ biểu đồ N, Q, M giúp bạn!"
            })

    return {"ok": True}

@app.get("/")
def health_check():
    return {"status": "SBVL AI Bot is running smoothly on Vercel!"}
