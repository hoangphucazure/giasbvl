import os
import io
import json
import math
import base64
import httpx
from http.server import BaseHTTPRequestHandler
from PIL import Image, ImageDraw, ImageFont

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_API_URL = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

# ==========================================
# 1. GỌI GEMINI REST API ĐỌC ẢNH SƠ ĐỒ TÍNH
# ==========================================
def get_available_models(client: httpx.Client) -> list:
    # Tự động hỏi Google xem API Key này đang mở những model nào
    list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    resp = client.get(list_url)
    if resp.status_code != 200:
        raise RuntimeError(f"Không lấy được danh sách model ({resp.status_code}): {resp.text}")
    models = []
    for m in resp.json().get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            name = m["name"].replace("models/", "")
            # Ưu tiên các dòng flash / hydro / pro mới nhất, tránh model embedding/tts
            if "gemini" in name and not any(x in name for x in ["embedding", "aqa", "imagen", "veo", "tts"]):
                models.append(name)
    # Ưu tiên dòng flash/hydro chạy nhanh trước
    models.sort(key=lambda x: (0 if ("flash" in x or "hydro" in x) else 1, x))
    return models

def parse_image_with_gemini(img_bytes: bytes) -> dict:
    b64_img = base64.b64encode(img_bytes).decode("utf-8")

    prompt = """
    Bạn là kỹ sư kết cấu chuyên về Sức bền vật liệu.
    Phân tích hình ảnh sơ đồ tính và trả về DUY NHẤT một JSON hợp lệ (không markdown) theo đúng cấu trúc:
    {
      "nodes": [{"id": 1, "x": 0.0, "y": 0.0}],
      "elements": [{"node_start": 1, "node_end": 2}],
      "supports": [{"node_id": 1, "type": "hinged"}],
      "point_loads": [{"node_id": 2, "Fx": 0.0, "Fy": -10.0, "Mz": 0.0}],
      "distributed_loads": [{"element_id": 1, "q": -5.0}]
    }
    Quy ước bắt buộc:
    - Loại gối (type): chỉ dùng "hinged" (gối cố định), "roll" (gối di động), hoặc "fixed" (ngàm).
    - Gốc (0, 0) tại nút ngoài cùng bên trái. Trục X sang phải (mét), Trục Y hướng lên trên (mét).
    - Lực hướng xuống là ÂM (-), hướng lên là DƯƠNG (+). Lực sang phải là DƯƠNG (+), sang trái là ÂM (-).
    - Momen ngược chiều kim đồng hồ là DƯƠNG (+), cùng chiều kim đồng hồ là ÂM (-).
    - Chia nhỏ thanh tại mọi điểm đặt lực tập trung, momen tập trung hoặc gối tựa để tạo thành các nút.
    """

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json"
        }
    }

    last_error = None
    with httpx.Client(timeout=25.0) as client:
        models_to_try = get_available_models(client)
        if not models_to_try:
            raise RuntimeError("API Key không có model Gemini nào hỗ trợ generateContent.")

        for model_name in models_to_try[:5]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                result = resp.json()
                text = result["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            last_error = f"{model_name}: {resp.status_code} - {resp.text}"

    raise RuntimeError(last_error)

# ==========================================
# 2. GIẢI HỆ PHƯƠNG TRÌNH FEM 2D THUẦN PYTHON
# ==========================================
def solve_linear_system(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[pivot] = M[pivot], M[i]
        if abs(M[i][i]) < 1e-12:
            continue
        for r in range(i + 1, n):
            factor = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= factor * M[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(M[i][i]) < 1e-12:
            x[i] = 0.0
        else:
            s = sum(M[i][c] * x[c] for c in range(i + 1, n))
            x[i] = (M[i][n] - s) / M[i][i]
    return x

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    C = [[0.0] * p for _ in range(n)]
    for i in range(n):
        for k in range(m):
            if A[i][k] != 0:
                for j in range(p):
                    C[i][j] += A[i][k] * B[k][j]
    return C

def transpose(A):
    return [list(col) for col in zip(*A)]

def solve_structure(model: dict):
    nodes = model["nodes"]
    node_map = {n["id"]: idx for idx, n in enumerate(nodes)}
    ndof = 3 * len(nodes)

    K = [[0.0] * ndof for _ in range(ndof)]
    F = [0.0] * ndof
    EA, EI = 2.1e7, 2.1e5

    for pl in model.get("point_loads", []):
        idx = node_map[pl["node_id"]]
        F[3*idx] += pl.get("Fx", 0.0)
        F[3*idx + 1] += pl.get("Fy", 0.0)
        F[3*idx + 2] += pl.get("Mz", 0.0)

    q_map = {dl["element_id"]: dl["q"] for dl in model.get("distributed_loads", [])}
    elem_data = []

    for e_idx, el in enumerate(model["elements"], start=1):
        i = node_map[el["node_start"]]
        j = node_map[el["node_end"]]
        x1, y1 = nodes[i]["x"], nodes[i]["y"]
        x2, y2 = nodes[j]["x"], nodes[j]["y"]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L

        k_loc = [
            [EA/L, 0, 0, -EA/L, 0, 0],
            [0, 12*EI/L**3, 6*EI/L**2, 0, -12*EI/L**3, 6*EI/L**2],
            [0, 6*EI/L**2, 4*EI/L, 0, -6*EI/L**2, 2*EI/L],
            [-EA/L, 0, 0, EA/L, 0, 0],
            [0, -12*EI/L**3, -6*EI/L**2, 0, 12*EI/L**3, -6*EI/L**2],
            [0, 6*EI/L**2, 2*EI/L, 0, -6*EI/L**2, 4*EI/L]
        ]
        T = [
            [c, s, 0, 0, 0, 0],
            [-s, c, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, c, s, 0],
            [0, 0, 0, -s, c, 0],
            [0, 0, 0, 0, 0, 1]
        ]
        Tt = transpose(T)
        k_glob = mat_mul(mat_mul(Tt, k_loc), T)
        dofs = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
        for r in range(6):
            for col in range(6):
                K[dofs[r]][dofs[col]] += k_glob[r][col]

        q = q_map.get(e_idx, 0.0)
        f_loc_eq = [0.0, q*L/2, q*L**2/12, 0.0, q*L/2, -q*L**2/12]
        f_glob_eq = mat_vec_mul(Tt, f_loc_eq)
        for r in range(6):
            F[dofs[r]] += f_glob_eq[r]

        elem_data.append((x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q))

    fixed_dofs = set()
    for sup in model.get("supports", []):
        idx = node_map[sup["node_id"]]
        if sup["type"] == "fixed":
            fixed_dofs.update([3*idx, 3*idx+1, 3*idx+2])
        elif sup["type"] == "hinged":
            fixed_dofs.update([3*idx, 3*idx+1])
        elif sup["type"] == "roll":
            fixed_dofs.add(3*idx+1)

    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]
    K_ff = [[K[r][c] for c in free_dofs] for r in free_dofs]
    F_f = [F[r] for r in free_dofs]
    U_f = solve_linear_system(K_ff, F_f)

    U = [0.0] * ndof
    for idx_f, dof in enumerate(free_dofs):
        U[dof] = U_f[idx_f]

    KU = mat_vec_mul(K, U)
    R_global = [KU[d] - F[d] for d in range(ndof)]

    lines = ["✅ *KẾT QUẢ PHẢN LỰC GỐI TỰA:*"]
    for sup in model.get("supports", []):
        idx = node_map[sup["node_id"]]
        rx = R_global[3*idx] if (3*idx) in fixed_dofs else 0.0
        ry = R_global[3*idx+1] if (3*idx+1) in fixed_dofs else 0.0
        rm = R_global[3*idx+2] if (3*idx+2) in fixed_dofs else 0.0
        lines.append(f"• Nút {sup['node_id']} ({sup['type']}): Fx = `{rx:.2f}` kN | Fy = `{ry:.2f}` kN | M = `{rm:.2f}` kNm")
    reaction_text = "\n".join(lines)

    segments = []
    all_N, all_Q, all_M = [], [], []
    for (x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q) in elem_data:
        u_e = [U[d] for d in dofs]
        u_loc = mat_vec_mul(T, u_e)
        ku = mat_vec_mul(k_loc, u_loc)
        f_end = [ku[m] - f_loc_eq[m] for m in range(6)]
        N1, Q1, M1 = -f_end[0], f_end[1], -f_end[2]
        steps = 25
        xs = [L * k / steps for k in range(steps + 1)]
        Ns = [N1 for _ in xs]
        Qs = [Q1 + q * x for x in xs]
        Ms = [M1 + Q1 * x + 0.5 * q * x * x for x in xs]
        all_N.extend(Ns)
        all_Q.extend(Qs)
        all_M.extend(Ms)
        segments.append((x1, y1, x2, y2, L, c, s, xs, Ns, Qs, Ms))

    def render_diagram(mode: str, title: str, fill_rgb: tuple, line_rgb: tuple) -> bytes:
        W, H = 900, 450
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        font = ImageFont.load_default()

        draw.text((25, 18), title, fill=(20, 20, 20), font=font)

        xs_all = [n["x"] for n in nodes]
        ys_all = [n["y"] for n in nodes]
        min_x, max_x = min(xs_all), max(xs_all)
        min_y, max_y = min(ys_all), max(ys_all)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        scale_xy = min((W - 220) / span_x, (H - 220) / span_y)
        if max_y - min_y < 1e-6:
            scale_xy = (W - 220) / span_x

        cx_mid = (min_x + max_x) / 2.0
        cy_mid = (min_y + max_y) / 2.0

        def to_px(x, y):
            px = W / 2.0 + (x - cx_mid) * scale_xy
            py = H / 2.0 + 15 - (y - cy_mid) * scale_xy
            return px, py

        vals = all_N if mode == "N" else (all_Q if mode == "Q" else all_M)
        max_v = max([abs(v) for v in vals] + [1e-6])
        amp_px = 95.0 / max_v if max_v > 1e-5 else 0.0

        for (x1, y1, x2, y2, L, c, s, xs, Ns, Qs, Ms) in segments:
            p1 = to_px(x1, y1)
            p2 = to_px(x2, y2)
            draw.line([p1, p2], fill=(30, 30, 30), width=4)
            if mode == "STRUCT":
                continue

            arr = Ns if mode == "N" else (Qs if mode == "Q" else [-m for m in Ms])
            real_arr = Ns if mode == "N" else (Qs if mode == "Q" else Ms)

            base_pts = [to_px(x1 + x * c, y1 + x * s) for x in xs]
            diag_pts = []
            for idx_p, (bx, by) in enumerate(base_pts):
                nx, ny = -s, -c
                diag_pts.append((bx + arr[idx_p] * amp_px * nx, by + arr[idx_p] * amp_px * ny))

            poly = base_pts + diag_pts[::-1]
            draw.polygon(poly, fill=fill_rgb)
            draw.line(diag_pts, fill=line_rgb, width=2)
            draw.line([base_pts[0], diag_pts[0]], fill=line_rgb, width=2)
            draw.line([base_pts[-1], diag_pts[-1]], fill=line_rgb, width=2)

            for k in [0, -1]:
                if abs(real_arr[k]) > 1e-3:
                    tx, ty = diag_pts[k]
                    draw.text((tx + 4, ty - 12), f"{real_arr[k]:.2f}", fill=line_rgb, font=font)

        for n in nodes:
            px, py = to_px(n["x"], n["y"])
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(0, 0, 0))
            if mode == "STRUCT":
                draw.text((px - 8, py - 18), f"N{n['id']}", fill=(0, 0, 180), font=font)

        for sup in model.get("supports", []):
            n = nodes[node_map[sup["node_id"]]]
            px, py = to_px(n["x"], n["y"])
            if sup["type"] == "fixed":
                draw.rectangle([px - 8, py - 8, px + 8, py + 8], outline=(220, 0, 0), width=3)
            elif sup["type"] == "hinged":
                draw.polygon([(px, py + 4), (px - 9, py + 18), (px + 9, py + 18)], outline=(220, 0, 0), width=2)
            else:
                draw.ellipse([px - 7, py + 4, px + 7, py + 18], outline=(220, 0, 0), width=2)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    images = {
        "sodo.png": render_diagram("STRUCT", "1. SO DO TINH AI NHAN DIEN", (0, 0, 0, 0), (0, 0, 0)),
        "lucdoc_N.png": render_diagram("N", "2. BIEU DO LUC DOC N (kN)", (46, 204, 113, 70), (22, 160, 133)),
        "luccat_Q.png": render_diagram("Q", "3. BIEU DO LUC CAT Q (kN)", (52, 152, 219, 70), (41, 128, 185)),
        "momen_M.png": render_diagram("M", "4. BIEU DO MOMEN UON M (kNm - Ve tho cang)", (231, 76, 60, 70), (192, 57, 43)),
    }
    return reaction_text, images

# ==========================================
# 3. SERVERLESS HANDLER CHUẨN CỦA VERCEL
# ==========================================
class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SBVL AI Bot is running smoothly on Vercel!"}).encode())

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        data = json.loads(body.decode("utf-8"))

        message = data.get("message")
        if message:
            chat_id = message["chat"]["id"]
            with httpx.Client(timeout=25.0) as client:
                if "photo" in message:
                    client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                        "chat_id": chat_id,
                        "text": "⏳ Đang nhận diện sơ đồ tính và vẽ biểu đồ nội lực..."
                    })
                    try:
                        file_id = message["photo"][-1]["file_id"]
                        file_info = client.get(f"{TELEGRAM_API_URL}/getFile?file_id={file_id}").json()
                        file_path = file_info["result"]["file_path"]
                        img_bytes = client.get(f"https://api.telegram.org/file/bot{TELEGRAM_TOKEN}/{file_path}").content

                        parsed_model = parse_image_with_gemini(img_bytes)
                        reaction_text, images = solve_structure(parsed_model)

                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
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
                        client.post(
                            f"{TELEGRAM_API_URL}/sendMediaGroup",
                            data={"chat_id": str(chat_id), "media": json.dumps(media)},
                            files=files
                        )
                    except Exception as e:
                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                            "chat_id": chat_id,
                            "text": f"❌ Lỗi khi giải bài toán: {str(e)}"
                        })
                else:
                    client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                        "chat_id": chat_id,
                        "text": "👋 Hãy gửi cho mình hình ảnh sơ đồ tính (dầm, khung phẳng có ghi rõ kích thước và lực), mình sẽ tính phản lực gối tựa và vẽ biểu đồ N, Q, M giúp bạn!"
                    })

        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True}).encode())
