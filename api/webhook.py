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
# 0. TẢI FONT UNICODE TOÁN HỌC (DEJAVU SANS) VÀO /tmp
# ==========================================
def get_math_font(size: int = 20):
    font_path = "/tmp/DejaVuSans.ttf"
    if not os.path.exists(font_path):
        urls = [
            "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans.ttf",
            "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Regular.ttf"
        ]
        for url in urls:
            try:
                with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                    r = client.get(url)
                    if r.status_code == 200 and len(r.content) > 50000:
                        with open(font_path, "wb") as f:
                            f.write(r.content)
                        break
            except Exception:
                continue
    if os.path.exists(font_path):
        return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()

def draw_math_text(draw: ImageDraw.ImageDraw, pos: tuple, text: str, font_size: int = 19, fill=(25, 25, 25)):
    x, y = pos
    f_main = get_math_font(font_size)
    f_sub = get_math_font(max(11, int(font_size * 0.68)))

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("_", "^") and i + 1 < n:
            mode = ch
            if text[i + 1] == "{":
                end_b = text.find("}", i + 2)
                if end_b != -1:
                    token = text[i + 2:end_b]
                    i = end_b + 1
                else:
                    token = text[i + 1]
                    i += 2
            else:
                token = text[i + 1]
                i += 2

            dy = int(font_size * 0.36) if mode == "_" else -int(font_size * 0.24)
            draw.text((x, y + dy), token, fill=fill, font=f_sub)
            x += draw.textlength(token, font=f_sub) + 1
        else:
            j = i + 1
            while j < n and text[j] not in ("_", "^"):
                j += 1
            seg = text[i:j]
            draw.text((x, y), seg, fill=fill, font=f_main)
            x += draw.textlength(seg, font=f_main)
            i = j
    return x

def wrap_math_lines(text: str, max_chars: int = 86) -> list:
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]

# ==========================================
# 1. GỌI GEMINI REST API ĐỌC ẢNH SƠ ĐỒ TÍNH (CHAIN-OF-THOUGHT OCR)
# ==========================================
def get_available_models(client: httpx.Client) -> list:
    list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    resp = client.get(list_url)
    if resp.status_code != 200:
        raise RuntimeError(f"Không lấy được danh sách model ({resp.status_code}): {resp.text}")
    models = []
    for m in resp.json().get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            name = m["name"].replace("models/", "")
            if "gemini" in name and not any(x in name for x in ["embedding", "aqa", "imagen", "image", "veo", "tts", "thinking", "exp", "preview"]):
                models.append(name)

    def priority(m_name):
        if "2.5-flash" in m_name and "lite" not in m_name:
            return 0
        if "2.0-flash" in m_name and "lite" not in m_name:
            return 1
        if "flash" in m_name:
            return 2
        return 3

    models.sort(key=lambda x: (priority(x), x))
    return models

def call_gemini_raw(payload: dict) -> str:
    last_error = None
    with httpx.Client(timeout=45.0) as client:
        models_to_try = get_available_models(client)
        if not models_to_try:
            raise RuntimeError("API Key không có model Gemini nào hỗ trợ generateContent.")
        for model_name in models_to_try[:12]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                result = resp.json()
                parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                if text.strip():
                    return text
            last_error = f"{model_name}: {resp.status_code} - {resp.text[:180]}"
    raise RuntimeError(last_error or "Gemini không trả về nội dung.")

def normalize_beam_coords(data: dict) -> dict:
    nodes = data.get("nodes", [])
    elements = data.get("elements", [])
    if nodes and elements and all(abs(n.get("y", 0.0)) < 1e-6 for n in nodes):
        node_by_id = {n["id"]: n for n in nodes}
        node_by_id[elements[0]["node_start"]]["x"] = 0.0
        for el in elements:
            L_val = el.get("length")
            if L_val is not None and float(L_val) > 0:
                x_start = node_by_id[el["node_start"]]["x"]
                node_by_id[el["node_end"]]["x"] = round(x_start + float(L_val), 4)
    return data

def parse_image_with_gemini(img_bytes: bytes) -> dict:
    b64_img = base64.b64encode(img_bytes).decode("utf-8")
    prompt = """
    Bạn là kỹ sư kết cấu chuyên về Sức bền vật liệu.
    Bước 1: Đọc nguyên văn TẤT CẢ các nhãn chữ và số xuất hiện trên hình (ví dụ: "M = 20 kN.m", "q = 5 kN/m", "P = 10 kN", "2m", "2m", "1m") và ghi vào mảng "ocr_texts" để đối chiếu chính xác tuyệt đối từng chữ số (không tự ý nhân hay chia tỷ lệ các số).
    Bước 2: Chuyển đổi đúng các giá trị đã đọc ở Bước 1 sang mô hình kết cấu JSON hợp lệ (không markdown):
    {
      "ocr_texts": ["M = 20 kN.m", "q = 5 kN/m", "P = 10 kN", "2m", "2m", "1m"],
      "nodes": [{"id": 1, "x": 0.0, "y": 0.0, "label": "A"}],
      "elements": [{"node_start": 1, "node_end": 2, "length": 2.0}],
      "supports": [{"node_id": 1, "type": "fixed"}],
      "point_loads": [{"node_id": 2, "Fx": 0.0, "Fy": 0.0, "Mz": 20.0}, {"node_id": 4, "Fx": 0.0, "Fy": -10.0, "Mz": 0.0}],
      "distributed_loads": [{"element_id": 2, "q": -5.0}]
    }
    Quy ước bắt buộc:
    - Giá trị số trong "length", "Fy", "Mz", "q" PHẢI khớp 100% với các con số trong "ocr_texts".
    - Loại gối (type): chỉ dùng "hinged" (gối cố định), "roll" (gối di động), hoặc "fixed" (ngàm).
    - Nếu trên hình có ký hiệu tên điểm (A, B, C, D...), ghi vào trường "label" của nút tương ứng.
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
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}
    }
    data = json.loads(call_gemini_raw(payload))
    return normalize_beam_coords(data)

# ==========================================
# 2. VẼ SƠ ĐỒ TÁCH PHẦN MẶT CẮT (FREE BODY DIAGRAM)
# ==========================================
def draw_arrow(draw, x1, y1, x2, y2, color, width=3, head_len=10):
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    p1 = (x2 - head_len * math.cos(ang - math.pi / 6), y2 - head_len * math.sin(ang - math.pi / 6))
    p2 = (x2 - head_len * math.cos(ang + math.pi / 6), y2 - head_len * math.sin(ang + math.pi / 6))
    draw.polygon([(x2, y2), p1, p2], fill=color)

def render_section_cut_diagram(model: dict, elem_results: list, cut_idx: int) -> Image.Image:
    W, H = 980, 270
    img = Image.new("RGB", (W, H), (250, 252, 255))
    draw = ImageDraw.Draw(img)

    draw.rectangle([2, 2, W - 3, H - 3], outline=(210, 220, 235), width=2)

    nodes = model["nodes"]
    node_label = {n["id"]: n.get("label") or f"N_{{{n['id']}}}" for n in nodes}
    q_map = {dl["element_id"]: dl["q"] for dl in model.get("distributed_loads", [])}
    sup_map = {s["node_id"]: s["type"] for s in model.get("supports", [])}
    pl_map = {}
    for pl in model.get("point_loads", []):
        nid = pl["node_id"]
        pl_map.setdefault(nid, {"Fx": 0.0, "Fy": 0.0, "Mz": 0.0})
        pl_map[nid]["Fx"] += pl.get("Fx", 0.0)
        pl_map[nid]["Fy"] += pl.get("Fy", 0.0)
        pl_map[nid]["Mz"] += pl.get("Mz", 0.0)

    active_elems = elem_results[:cut_idx]
    total_vis_len = sum(e["L"] for e in active_elems[:-1]) + 0.65 * active_elems[-1]["L"]
    total_vis_len = max(total_vis_len, 0.5)

    x_start_px = 135
    x_end_px = 735
    scale_x = (x_end_px - x_start_px) / total_vis_len
    y_beam = 145

    draw_math_text(draw, (16, 12), f"Sơ đồ tách phần cân bằng trái — Mặt cắt {cut_idx}-{cut_idx} (trọng tâm O_{{{cut_idx}}}):", font_size=17, fill=(20, 50, 110))

    vis_node_x = {}
    cur_len = 0.0
    vis_node_x[active_elems[0]["n1_id"]] = x_start_px
    for idx_e, er in enumerate(active_elems):
        if idx_e < len(active_elems) - 1:
            cur_len += er["L"]
            vis_node_x[er["n2_id"]] = x_start_px + cur_len * scale_x
        else:
            cut_x_px = x_start_px + (cur_len + 0.65 * er["L"]) * scale_x

    draw.line([(x_start_px, y_beam), (cut_x_px, y_beam)], fill=(30, 30, 30), width=5)

    for idx_e, er in enumerate(active_elems):
        e_id = er["e_idx"]
        q = q_map.get(e_id, 0.0)
        x1_p = vis_node_x[er["n1_id"]]
        x2_p = vis_node_x[er["n2_id"]] if idx_e < len(active_elems) - 1 else cut_x_px
        if abs(q) > 1e-4:
            q_color = (210, 70, 30)
            y_top = y_beam - 36 if q < 0 else y_beam + 36
            draw.line([(x1_p, y_top), (x2_p, y_top)], fill=q_color, width=2)
            n_arrows = max(3, int((x2_p - x1_p) / 28))
            for k in range(n_arrows + 1):
                ax = x1_p + (x2_p - x1_p) * k / n_arrows
                if q < 0:
                    draw_arrow(draw, ax, y_top, ax, y_beam - 4, q_color, width=1, head_len=6)
                else:
                    draw_arrow(draw, ax, y_top, ax, y_beam + 4, q_color, width=1, head_len=6)
            draw_math_text(draw, ((x1_p + x2_p) / 2 - 32, y_top - 22 if q < 0 else y_top + 4), f"q = {abs(q):.1f}", font_size=15, fill=q_color)

    for nid, px in vis_node_x.items():
        lbl = node_label[nid]
        draw.ellipse([px - 4, y_beam - 4, px + 4, y_beam + 4], fill=(0, 0, 0))
        draw_math_text(draw, (px - 10, y_beam + 24), lbl, font_size=16, fill=(0, 0, 160))

        if nid in sup_map:
            stype = sup_map[nid]
            r_col = (180, 0, 120)
            if stype == "fixed":
                draw.line([(px, y_beam - 28), (px, y_beam + 28)], fill=(40, 40, 40), width=4)
                for hy in range(y_beam - 24, y_beam + 25, 10):
                    draw.line([(px - 10, hy + 6), (px, hy)], fill=(80, 80, 80), width=2)
                draw_arrow(draw, px - 18, y_beam + 48, px - 18, y_beam + 8, r_col, width=2, head_len=8)
                draw_math_text(draw, (px - 56, y_beam + 35), f"V_{{{lbl}}}", font_size=15, fill=r_col)
                draw.arc([px - 45, y_beam - 25, px - 15, y_beam + 25], start=110, end=250, fill=r_col, width=2)
                draw_math_text(draw, (px - 78, y_beam - 28), f"M_{{{lbl}}}", font_size=15, fill=r_col)
            elif stype == "hinged":
                draw.polygon([(px, y_beam + 4), (px - 10, y_beam + 20), (px + 10, y_beam + 20)], outline=(40, 40, 40), width=2)
                draw_arrow(draw, px, y_beam + 55, px, y_beam + 22, r_col, width=2, head_len=8)
                draw_math_text(draw, (px + 8, y_beam + 42), f"V_{{{lbl}}}", font_size=15, fill=r_col)
            elif stype == "roll":
                draw.ellipse([px - 8, y_beam + 4, px + 8, y_beam + 20], outline=(40, 40, 40), width=2)
                draw_arrow(draw, px, y_beam + 55, px, y_beam + 22, r_col, width=2, head_len=8)
                draw_math_text(draw, (px + 8, y_beam + 42), f"V_{{{lbl}}}", font_size=15, fill=r_col)

        if nid in pl_map:
            fy = pl_map[nid]["Fy"]
            mz = pl_map[nid]["Mz"]
            p_col = (200, 20, 20)
            if abs(fy) > 1e-4:
                if fy < 0:
                    draw_arrow(draw, px, y_beam - 58, px, y_beam - 6, p_col, width=3, head_len=9)
                    draw_math_text(draw, (px + 6, y_beam - 62), f"P = {abs(fy):.1f}", font_size=15, fill=p_col)
                else:
                    draw_arrow(draw, px, y_beam + 58, px, y_beam + 6, p_col, width=3, head_len=9)
                    draw_math_text(draw, (px + 6, y_beam + 45), f"P = {abs(fy):.1f}", font_size=15, fill=p_col)
            if abs(mz) > 1e-4:
                draw.arc([px - 22, y_beam - 22, px + 22, y_beam + 22], start=200, end=340, fill=p_col, width=2)
                draw_math_text(draw, (px - 25, y_beam - 42), f"M = {abs(mz):.1f}", font_size=15, fill=p_col)

    for dy in range(-32, 33, 10):
        draw.line([(cut_x_px, y_beam + dy), (cut_x_px, y_beam + dy + 5)], fill=(220, 0, 0), width=2)
    draw_math_text(draw, (cut_x_px - 18, y_beam - 52), f"{cut_idx}", font_size=16, fill=(220, 0, 0))
    draw_math_text(draw, (cut_x_px - 18, y_beam + 38), f"{cut_idx}", font_size=16, fill=(220, 0, 0))
    draw_math_text(draw, (cut_x_px - 26, y_beam + 8), f"O_{{{cut_idx}}}", font_size=15, fill=(20, 20, 20))

    draw_arrow(draw, cut_x_px + 6, y_beam, cut_x_px + 72, y_beam, (22, 160, 133), width=3, head_len=9)
    draw_math_text(draw, (cut_x_px + 76, y_beam - 10), "N_{z}", font_size=16, fill=(22, 160, 133))

    draw_arrow(draw, cut_x_px + 14, y_beam + 6, cut_x_px + 14, y_beam + 62, (41, 128, 185), width=3, head_len=9)
    draw_math_text(draw, (cut_x_px + 22, y_beam + 48), "Q_{y}", font_size=16, fill=(41, 128, 185))

    draw.arc([cut_x_px - 26, y_beam - 34, cut_x_px + 38, y_beam + 34], start=-75, end=75, fill=(192, 57, 43), width=3)
    draw_arrow(draw, cut_x_px + 18, y_beam - 31, cut_x_px + 8, y_beam - 34, (192, 57, 43), width=2, head_len=7)
    draw_math_text(draw, (cut_x_px + 38, y_beam - 36), "M_{x}", font_size=16, fill=(192, 57, 43))

    y_dim = 228
    draw.line([(x_start_px, y_dim), (cut_x_px, y_dim)], fill=(90, 90, 90), width=1)
    for idx_e, er in enumerate(active_elems):
        x1_p = vis_node_x[er["n1_id"]]
        x2_p = vis_node_x[er["n2_id"]] if idx_e < len(active_elems) - 1 else cut_x_px
        draw.line([(x1_p, y_dim - 6), (x1_p, y_dim + 6)], fill=(90, 90, 90), width=2)
        draw.line([(x2_p, y_dim - 6), (x2_p, y_dim + 6)], fill=(90, 90, 90), width=2)
        dim_txt = f"{er['L']:.1f}m" if idx_e < len(active_elems) - 1 else "z"
        draw_math_text(draw, ((x1_p + x2_p) / 2 - 12, y_dim + 4), dim_txt, font_size=16, fill=(40, 40, 40))

    return img

# ==========================================
# 3. GIẢI FEM 2D & TẠO CẤU TRÚC THUYẾT MINH KÝ HIỆU TOÁN HỌC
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

def fmt_num(v: float) -> str:
    if abs(v) < 1e-4:
        return "0"
    if abs(v - round(v)) < 1e-4:
        return f"{int(round(v))}"
    return f"{v:.2f}"

def fmt_poly_linear(a: float, b: float, var: str = "z") -> str:
    parts = []
    if abs(a) > 1e-4:
        if abs(a - 1.0) < 1e-4:
            parts.append(var)
        elif abs(a + 1.0) < 1e-4:
            parts.append(f"-{var}")
        else:
            parts.append(f"{fmt_num(a)}·{var}")
    if abs(b) > 1e-4 or not parts:
        if parts:
            sign = "+" if b >= 0 else "-"
            parts.append(f" {sign} {fmt_num(abs(b))}")
        else:
            parts.append(fmt_num(b))
    return "".join(parts)

def fmt_poly_quad(a: float, b: float, c: float, var: str = "z") -> str:
    parts = []
    if abs(a) > 1e-4:
        if abs(a - 1.0) < 1e-4:
            parts.append(f"{var}^{{2}}")
        elif abs(a + 1.0) < 1e-4:
            parts.append(f"-{var}^{{2}}")
        else:
            parts.append(f"{fmt_num(a)}·{var}^{{2}}")
    if abs(b) > 1e-4:
        if parts:
            sign = "+" if b >= 0 else "-"
            parts.append(f" {sign} {fmt_num(abs(b))}·{var}")
        else:
            parts.append(f"{fmt_num(b)}·{var}")
    if abs(c) > 1e-4 or not parts:
        if parts:
            sign = "+" if c >= 0 else "-"
            parts.append(f" {sign} {fmt_num(abs(c))}")
        else:
            parts.append(fmt_num(c))
    return "".join(parts)

def build_structured_blocks(model: dict, reactions_info: list, elem_results: list, hyperstatic_deg: int, all_N: list, all_Q: list, all_M: list) -> list:
    nodes = model["nodes"]
    node_label = {n["id"]: n.get("label") or f"N_{{{n['id']}}}" for n in nodes}
    blocks = []

    if hyperstatic_deg <= 0:
        blocks.append({"type": "heading", "text": "BÀI TOÁN HỆ TĨNH ĐỊNH (n = 0) — PHƯƠNG PHÁP MẶT CẮT"})
        blocks.append({"type": "heading", "text": "I. XÁC ĐỊNH PHẢN LỰC GỐI TỰA:"})
        blocks.append({"type": "text", "text": "Thiết lập các phương trình cân bằng tĩnh học cho toàn hệ: ∑F_{{x}} = 0 ;  ∑F_{{y}} = 0 ;  ∑M = 0:"})
        for r in reactions_info:
            lbl = node_label[r["node_id"]]
            if r["type"] == "fixed":
                blocks.append({"type": "text", "text": f"• Tại ngàm {lbl}:  H_{{{lbl}}} = {fmt_num(r['Fx'])} kN  ;  V_{{{lbl}}} = {fmt_num(r['Fy'])} kN  ;  M_{{{lbl}}} = {fmt_num(r['M'])} kNm"})
            elif r["type"] == "hinged":
                blocks.append({"type": "text", "text": f"• Tại gối cố định {lbl}:  H_{{{lbl}}} = {fmt_num(r['Fx'])} kN  ;  V_{{{lbl}}} = {fmt_num(r['Fy'])} kN"})
            else:
                blocks.append({"type": "text", "text": f"• Tại gối di động {lbl}:  V_{{{lbl}}} = {fmt_num(r['Fy'])} kN"})

        blocks.append({"type": "heading", "text": "II. BIỂU THỨC NỘI LỰC TRÊN TỪNG ĐOẠN THANH:"})
        for er in elem_results:
            e_idx = er["e_idx"]
            lbl1 = node_label[er["n1_id"]]
            lbl2 = node_label[er["n2_id"]]
            L = er["L"]
            q = er["q"]
            N1, Q1, M1 = er["N1"], er["Q1"], er["M1"]
            Q2, M2 = er["Q2"], er["M2"]

            blocks.append({"type": "text", "text": f"_ Dùng m/c {e_idx}-{e_idx} qua đoạn {lbl1}{lbl2}, giữ trái (0 ≤ z ≤ {fmt_num(L)} m):"})
            cut_img = render_section_cut_diagram(model, elem_results, e_idx)
            blocks.append({"type": "image", "img": cut_img})

            blocks.append({"type": "text", "text": f"  +, ∑F_{{x}} = 0  ⇔  N_{{z}}(z) = {fmt_num(N1)} (kN)"})
            if abs(q) > 1e-4:
                blocks.append({"type": "text", "text": f"  +, ∑F_{{y}} = 0  ⇔  Q_{{y}}(z) - Q_{{trái}} - q·z = 0  ⇔  Q_{{y}}(z) = {fmt_poly_linear(q, Q1, 'z')} (kN)"})
                blocks.append({"type": "text", "text": f"  +, ∑M_{{/O{e_idx}}} = 0  ⇔  M_{{x}}(z) - M_{{trái}} - Q_{{trái}}·z - (q·z^{{2}})/2 = 0"})
                blocks.append({"type": "text", "text": f"      ⇔  M_{{x}}(z) = {fmt_poly_quad(0.5 * q, Q1, M1, 'z')} (kNm)"})
            else:
                blocks.append({"type": "text", "text": f"  +, ∑F_{{y}} = 0  ⇔  Q_{{y}}(z) = {fmt_num(Q1)} (kN)"})
                blocks.append({"type": "text", "text": f"  +, ∑M_{{/O{e_idx}}} = 0  ⇔  M_{{x}}(z) = {fmt_poly_linear(Q1, M1, 'z')} (kNm)"})

            blocks.append({
                "type": "brace_pair",
                "line1": f"z = 0          ⇒  M_{{x}} = {fmt_num(M1)} kNm ;  Q_{{y}} = {fmt_num(Q1)} kN  (tại {lbl1})",
                "line2": f"z = {fmt_num(L)} m      ⇒  M_{{x}} = {fmt_num(M2)} kNm ;  Q_{{y}} = {fmt_num(Q2)} kN  (tại {lbl2})"
            })

            if abs(q) > 1e-5:
                z_ext = -Q1 / q
                if 0.0 < z_ext < L:
                    m_ext = M1 + Q1 * z_ext + 0.5 * q * z_ext * z_ext
                    blocks.append({"type": "text", "text": f"      ⇒ Cực trị tại z = {fmt_num(z_ext)} m (khi Q_{{y}} = 0):  M_{{x,cực trị}} = {fmt_num(m_ext)} kNm"})
    else:
        blocks.append({"type": "heading", "text": f"BÀI TOÁN HỆ SIÊU TĨNH (Bậc siêu tĩnh n = {hyperstatic_deg}) — PHƯƠNG PHÁP LỰC"})
        blocks.append({"type": "heading", "text": "I. XÁC ĐỊNH BẬC SIÊU TĨNH & PHƯƠNG TRÌNH CHÍNH TẮC:"})
        blocks.append({"type": "text", "text": f"• Tổng số phản lực liên kết tựa trừ 3 phương trình cân bằng tĩnh học  ⇒  Bậc siêu tĩnh n = {hyperstatic_deg}."})
        blocks.append({"type": "text", "text": f"• Loại bỏ {hyperstatic_deg} liên kết thừa để lập hệ cơ bản tĩnh định, thay bằng các ẩn lực X_{{1}}...X_{{{hyperstatic_deg}}}."})
        if hyperstatic_deg == 1:
            blocks.append({"type": "text", "text": "• Phương trình chính tắc Phương pháp lực:   δ_{{11}}·X_{{1}} + Δ_{{1P}} = 0"})
        else:
            blocks.append({"type": "text", "text": "• Hệ phương trình chính tắc Phương pháp lực:   ∑(δ_{{ij}}·X_{{j}}) + Δ_{{iP}} = 0"})
        blocks.append({"type": "text", "text": "• Nhân biểu đồ Vereshchagin:   δ_{{ij}} = ∑[(Ω_{{i}}·y_{{cj}}) / EI]  ;   Δ_{{iP}} = ∑[(Ω_{{P}}·y_{{ci}}) / EI]."})
        blocks.append({"type": "text", "text": f"• Nguyên lý cộng tác dụng:   M = M̄_{{1}}·X_{{1}} + ... + M̄_{{{hyperstatic_deg}}}·X_{{{hyperstatic_deg}}} + M_{{P}}^{{0}}."})

        blocks.append({"type": "heading", "text": "II. PHẢN LỰC GỐI TỰA & BIỂU THỨC NỘI LỰC CUỐI CÙNG:"})
        for r in reactions_info:
            lbl = node_label[r["node_id"]]
            blocks.append({"type": "text", "text": f"• Tại nút {lbl} ({r['type']}):  H_{{{lbl}}} = {fmt_num(r['Fx'])} kN  ;  V_{{{lbl}}} = {fmt_num(r['Fy'])} kN  ;  M_{{{lbl}}} = {fmt_num(r['M'])} kNm"})
        for er in elem_results:
            lbl1 = node_label[er["n1_id"]]
            lbl2 = node_label[er["n2_id"]]
            L, q = er["L"], er["q"]
            Q1, M1, Q2, M2 = er["Q1"], er["M1"], er["Q2"], er["M2"]
            blocks.append({"type": "text", "text": f"• Đoạn {lbl1}{lbl2} (L = {fmt_num(L)} m,  0 ≤ z ≤ {fmt_num(L)} m):"})
            blocks.append({"type": "text", "text": f"  + Q_{{y}}(z) = {fmt_poly_linear(q, Q1, 'z')} (kN)   ⇒  Tại {lbl1}: {fmt_num(Q1)} kN ;  Tại {lbl2}: {fmt_num(Q2)} kN"})
            blocks.append({"type": "text", "text": f"  + M_{{x}}(z) = {fmt_poly_quad(0.5 * q, Q1, M1, 'z')} (kNm)  ⇒  Tại {lbl1}: {fmt_num(M1)} kNm ;  Tại {lbl2}: {fmt_num(M2)} kNm"})

    max_N_abs = max(abs(v) for v in all_N) if all_N else 0.0
    max_Q_abs = max(abs(v) for v in all_Q) if all_Q else 0.0
    max_M_abs = max(abs(v) for v in all_M) if all_M else 0.0
    blocks.append({"type": "heading", "text": "III. TỔNG HỢP GIÁ TRỊ NỘI LỰC NGUY HIỂM:"})
    blocks.append({"type": "text", "text": f"• Lực dọc lớn nhất:    |N_{{z}}|_{{max}} = {fmt_num(max_N_abs)} kN"})
    blocks.append({"type": "text", "text": f"• Lực cắt lớn nhất:    |Q_{{y}}|_{{max}} = {fmt_num(max_Q_abs)} kN"})
    blocks.append({"type": "text", "text": f"• Momen uốn lớn nhất:  |M_{{x}}|_{{max}} = {fmt_num(max_M_abs)} kNm"})
    return blocks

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

        elem_data.append((e_idx, el["node_start"], el["node_end"], x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q))

    fixed_dofs = set()
    for sup in model.get("supports", []):
        idx = node_map[sup["node_id"]]
        if sup["type"] == "fixed":
            fixed_dofs.update([3*idx, 3*idx+1, 3*idx+2])
        elif sup["type"] == "hinged":
            fixed_dofs.update([3*idx, 3*idx+1])
        elif sup["type"] == "roll":
            fixed_dofs.add(3*idx+1)

    hyperstatic_deg = max(0, len(fixed_dofs) - 3)

    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]
    K_ff = [[K[r][c] for c in free_dofs] for r in free_dofs]
    F_f = [F[r] for r in free_dofs]
    U_f = solve_linear_system(K_ff, F_f)

    U = [0.0] * ndof
    for idx_f, dof in enumerate(free_dofs):
        U[dof] = U_f[idx_f]

    KU = mat_vec_mul(K, U)
    R_global = [KU[d] - F[d] for d in range(ndof)]

    segments = []
    all_N, all_Q, all_M = [], [], []
    elem_results = []

    for (e_idx, n1_id, n2_id, x1, y1, x2, y2, L, c, s, k_loc, T, dofs, f_loc_eq, q) in elem_data:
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
        elem_results.append({
            "e_idx": e_idx, "n1_id": n1_id, "n2_id": n2_id, "L": L, "q": q,
            "N1": Ns[0], "N2": Ns[-1], "Q1": Qs[0], "Q2": Qs[-1], "M1": Ms[0], "M2": Ms[-1]
        })

    seg_str = " | ".join([f"{er['L']:.2f}m" for er in elem_results])
    loads_summary = []
    for pl in model.get("point_loads", []):
        if abs(pl.get("Fy", 0.0)) > 1e-4:
            loads_summary.append(f"P(N{pl['node_id']})={pl['Fy']}kN")
        if abs(pl.get("Mz", 0.0)) > 1e-4:
            loads_summary.append(f"M(N{pl['node_id']})={pl['Mz']}kNm")
    for dl in model.get("distributed_loads", []):
        if abs(dl.get("q", 0.0)) > 1e-4:
            loads_summary.append(f"q(đoạn {dl['element_id']})={dl['q']}kN/m")
    loads_str = ", ".join(loads_summary) if loads_summary else "Không có"

    lines = [
        f"📐 *Kích thước AI đọc:* `{seg_str}`",
        f"⚡ *Tải trọng AI đọc:* `{loads_str}`",
        f"✅ *KẾT QUẢ PHẢN LỰC GỐI TỰA* (Hệ {'tĩnh định' if hyperstatic_deg == 0 else f'siêu tĩnh bậc {hyperstatic_deg}'}):"
    ]
    reactions_info = []
    for sup in model.get("supports", []):
        idx = node_map[sup["node_id"]]
        rx = R_global[3*idx] if (3*idx) in fixed_dofs else 0.0
        ry = R_global[3*idx+1] if (3*idx+1) in fixed_dofs else 0.0
        rm = R_global[3*idx+2] if (3*idx+2) in fixed_dofs else 0.0
        lines.append(f"• Nút {sup['node_id']} ({sup['type']}): Fx = `{rx:.2f}` kN | Fy = `{ry:.2f}` kN | M = `{rm:.2f}` kNm")
        reactions_info.append({"node_id": sup["node_id"], "type": sup["type"], "Fx": rx, "Fy": ry, "M": rm})
    lines.append("\n💡 _Nếu AI đọc nhầm số do ảnh mờ, hãy nhắn:_ `sua P=-10` _,_ `sua q=-5` _,_ `sua M=20` _hoặc_ `sua L=2,2,1`")
    reaction_text = "\n".join(lines)

    blocks = build_structured_blocks(
        model, reactions_info, elem_results, hyperstatic_deg, all_N, all_Q, all_M
    )

    def render_diagram(mode: str, title: str, fill_rgb: tuple, line_rgb: tuple) -> bytes:
        W, H = 900, 450
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        font = get_math_font(18)
        font_val = get_math_font(16)

        draw.text((25, 16), title, fill=(20, 20, 20), font=font)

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
                mid_x = (p1[0] + p2[0]) / 2.0
                mid_y = (p1[1] + p2[1]) / 2.0
                draw.text((mid_x - 22, mid_y + 12), f"{L:.2f}m", fill=(80, 80, 80), font=font_val)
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
                    draw.text((tx + 5, ty - 16), f"{real_arr[k]:.2f}", fill=line_rgb, font=font_val)

        for n in nodes:
            px, py = to_px(n["x"], n["y"])
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(0, 0, 0))
            if mode == "STRUCT":
                lbl = n.get("label") or f"N{n['id']}"
                draw.text((px - 10, py - 24), lbl, fill=(0, 0, 180), font=font_val)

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
        "sodo.png": render_diagram("STRUCT", "1. SƠ ĐỒ TÍNH AI NHẬN DIỆN", (0, 0, 0, 0), (0, 0, 0)),
        "lucdoc_N.png": render_diagram("N", "2. BIỂU ĐỒ LỰC DỌC N (kN)", (46, 204, 113, 70), (22, 160, 133)),
        "luccat_Q.png": render_diagram("Q", "3. BIỂU ĐỒ LỰC CẮT Q (kN)", (52, 152, 219, 70), (41, 128, 185)),
        "momen_M.png": render_diagram("M", "4. BIỂU ĐỒ MOMEN UỐN M (kNm - Vẽ thớ căng)", (231, 76, 60, 70), (192, 57, 43)),
    }
    return reaction_text, images, blocks

# ==========================================
# 4. TẠO FILE PDF THUYẾT MINH LỜI GIẢI CHUẨN TOÁN HỌC
# ==========================================
def build_solution_pdf(blocks: list, images: dict) -> bytes:
    W, H = 1240, 1754
    margin = 75
    font_title = get_math_font(30)
    font_brace = get_math_font(48)

    pages = []
    cur_page = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(cur_page)
    y = margin

    def new_page():
        nonlocal cur_page, draw, y
        pages.append(cur_page)
        cur_page = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(cur_page)
        y = margin

    draw.text((margin, y), "THUYẾT MINH TÍNH TOÁN SỨC BỀN VẬT LIỆU", fill=(15, 45, 110), font=font_title)
    y += 48
    draw.line([(margin, y), (W - margin, y)], fill=(15, 45, 110), width=3)
    y += 24

    target_w = W - 2 * margin
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            if y > H - margin - 90:
                new_page()
            y += 10
            draw_math_text(draw, (margin, y), blk["text"], font_size=22, fill=(180, 30, 30))
            y += 38
        elif btype == "text":
            wrapped = wrap_math_lines(blk["text"], max_chars=88)
            for w_line in wrapped:
                if y > H - margin - 40:
                    new_page()
                draw_math_text(draw, (margin + 10, y), w_line, font_size=19, fill=(25, 25, 25))
                y += 30
        elif btype == "brace_pair":
            if y > H - margin - 75:
                new_page()
            draw.text((margin + 22, y - 4), "{", fill=(20, 20, 20), font=font_brace)
            draw_math_text(draw, (margin + 52, y + 2), blk["line1"], font_size=19, fill=(20, 60, 120))
            draw_math_text(draw, (margin + 52, y + 32), blk["line2"], font_size=19, fill=(20, 60, 120))
            y += 68
        elif btype == "image":
            cut_img = blk["img"]
            ratio = (target_w * 0.94) / cut_img.width
            cw = int(cut_img.width * ratio)
            ch = int(cut_img.height * ratio)
            cut_resized = cut_img.resize((cw, ch), Image.Resampling.LANCZOS)
            if y + ch > H - margin:
                new_page()
            cur_page.paste(cut_resized, (margin + 20, y))
            y += ch + 14

    new_page()
    draw_math_text(draw, (margin, y), "IV. BIỂU ĐỒ NỘI LỰC TỔNG HỢP (N_{{z}}, Q_{{y}}, M_{{x}})", font_size=22, fill=(180, 30, 30))
    y += 40

    img_keys = ["sodo.png", "lucdoc_N.png", "luccat_Q.png", "momen_M.png"]
    for key in img_keys:
        pil_diag = Image.open(io.BytesIO(images[key])).convert("RGB")
        ratio = target_w / pil_diag.width
        target_h = int(pil_diag.height * ratio * 0.72)
        pil_diag = pil_diag.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if y + target_h > H - margin:
            new_page()
        cur_page.paste(pil_diag, (margin, y))
        y += target_h + 18

    pages.append(cur_page)

    pdf_buf = io.BytesIO()
    pages[0].save(pdf_buf, format="PDF", save_all=True, append_images=pages[1:])
    return pdf_buf.getvalue()

def send_solution_to_chat(client: httpx.Client, chat_id: int, parsed_model: dict):
    reaction_text, images, _ = solve_structure(parsed_model)
    with open(f"/tmp/sbvl_{chat_id}.json", "w", encoding="utf-8") as f:
        json.dump({"model": parsed_model}, f, ensure_ascii=False)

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

    reply_markup = {
        "inline_keyboard": [[
            {"text": "📄 Xem thuyết minh lời giải (PDF)", "callback_data": "export_pdf"}
        ]]
    }
    client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
        "chat_id": chat_id,
        "text": reaction_text,
        "parse_mode": "Markdown",
        "reply_markup": reply_markup
    })

# ==========================================
# 5. SERVERLESS HANDLER CHUẨN CỦA VERCEL
# ==========================================
class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SBVL AI Bot with CoT OCR & Quick Edit is running!"}).encode())

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        data = json.loads(body.decode("utf-8"))

        with httpx.Client(timeout=35.0) as client:
            if "callback_query" in data:
                cb = data["callback_query"]
                cb_id = cb["id"]
                chat_id = cb["message"]["chat"]["id"]
                client.post(f"{TELEGRAM_API_URL}/answerCallbackQuery", json={"callback_query_id": cb_id})

                cache_file = f"/tmp/sbvl_{chat_id}.json"
                if not os.path.exists(cache_file):
                    client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                        "chat_id": chat_id,
                        "text": "⚠️ Phiên làm việc tạm đã hết hạn, bạn vui lòng gửi lại ảnh đề bài để mình xuất PDF nhé!"
                    })
                else:
                    try:
                        with open(cache_file, "r", encoding="utf-8") as f:
                            saved = json.load(f)

                        parsed_model = saved["model"]
                        _, images, blocks = solve_structure(parsed_model)
                        pdf_bytes = build_solution_pdf(blocks, images)

                        client.post(
                            f"{TELEGRAM_API_URL}/sendDocument",
                            data={"chat_id": str(chat_id), "caption": "📄 File PDF thuyết minh lời giải (ký hiệu toán học chuẩn & sơ đồ mặt cắt)"},
                            files={"document": ("Thuyet_Minh_Giai_SBVL.pdf", pdf_bytes, "application/pdf")}
                        )
                    except Exception as e:
                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                            "chat_id": chat_id,
                            "text": f"❌ Lỗi khi tạo file PDF: {str(e)}"
                        })

            elif "message" in data:
                message = data["message"]
                chat_id = message["chat"]["id"]
                txt = message.get("text", "").strip()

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
                        send_solution_to_chat(client, chat_id, parsed_model)

                    except Exception as e:
                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                            "chat_id": chat_id,
                            "text": f"❌ Lỗi khi giải bài toán: {str(e)}"
                        })
                elif txt.lower().startswith("sua "):
                    cache_file = f"/tmp/sbvl_{chat_id}.json"
                    if not os.path.exists(cache_file):
                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                            "chat_id": chat_id,
                            "text": "⚠️ Chưa có bài toán nào trong bộ nhớ tạm. Bạn hãy gửi ảnh đề bài trước nhé!"
                        })
                    else:
                        try:
                            with open(cache_file, "r", encoding="utf-8") as f:
                                model = json.load(f)["model"]
                            cmd = txt[4:].strip()
                            if cmd.upper().startswith("P="):
                                val = float(cmd.split("=", 1)[1])
                                for pl in model.get("point_loads", []):
                                    if abs(pl.get("Fy", 0.0)) > 1e-4:
                                        pl["Fy"] = val
                            elif cmd.lower().startswith("q="):
                                val = float(cmd.split("=", 1)[1])
                                for dl in model.get("distributed_loads", []):
                                    dl["q"] = val
                            elif cmd.upper().startswith("M="):
                                val = float(cmd.split("=", 1)[1])
                                for pl in model.get("point_loads", []):
                                    if abs(pl.get("Mz", 0.0)) > 1e-4:
                                        pl["Mz"] = val
                            elif cmd.upper().startswith("L="):
                                lens = [float(x) for x in cmd.split("=", 1)[1].split(",")]
                                for idx_e, el in enumerate(model.get("elements", [])):
                                    if idx_e < len(lens):
                                        el["length"] = lens[idx_e]
                                model = normalize_beam_coords(model)
                            send_solution_to_chat(client, chat_id, model)
                        except Exception as e:
                            client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                                "chat_id": chat_id,
                                "text": f"❌ Lỗi cú pháp sửa ({str(e)}). Ví dụ đúng: sua P=-10 hoặc sua L=2,2,1"
                            })
                else:
                    client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                        "chat_id": chat_id,
                        "text": "👋 Hãy gửi cho mình hình ảnh sơ đồ tính (dầm, khung phẳng có ghi rõ kích thước và lực), mình sẽ tính phản lực gối tựa, vẽ biểu đồ N, Q, M và xuất file PDF thuyết minh lời giải chi tiết!"
                    })

        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True}).encode())
