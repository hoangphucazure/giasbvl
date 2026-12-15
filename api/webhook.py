import os
import io
import json
import math
import base64
import textwrap
import httpx
from http.server import BaseHTTPRequestHandler
from PIL import Image, ImageDraw, ImageFont

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_API_URL = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

# ==========================================
# 0. TẢI FONT UNICODE TIẾNG VIỆT VÀO /tmp
# ==========================================
def get_vn_font(size: int = 20):
    font_path = "/tmp/Roboto-Regular.ttf"
    if not os.path.exists(font_path):
        try:
            url = "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Regular.ttf"
            with httpx.Client(timeout=4.0, follow_redirects=True) as client:
                r = client.get(url)
                if r.status_code == 200:
                    with open(font_path, "wb") as f:
                        f.write(r.content)
        except Exception:
            pass
    if os.path.exists(font_path):
        return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()

# ==========================================
# 1. GỌI GEMINI REST API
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
            if "gemini" in name and not any(x in name for x in ["embedding", "aqa", "imagen", "veo", "tts", "thinking"]):
                models.append(name)
    models.sort(key=lambda x: (0 if ("flash" in x or "hydro" in x or "lite" in x) else 1, x))
    return models

def call_gemini_raw(payload: dict) -> str:
    last_error = None
    with httpx.Client(timeout=45.0) as client:
        models_to_try = get_available_models(client)
        if not models_to_try:
            raise RuntimeError("API Key không có model Gemini nào hỗ trợ generateContent.")
        for model_name in models_to_try[:5]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                result = resp.json()
                parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                if text.strip():
                    return text
            last_error = f"{model_name}: {resp.status_code} - {resp.text}"
    raise RuntimeError(last_error or "Gemini không trả về nội dung.")

def parse_image_with_gemini(img_bytes: bytes) -> dict:
    b64_img = base64.b64encode(img_bytes).decode("utf-8")
    prompt = """
    Bạn là kỹ sư kết cấu chuyên về Sức bền vật liệu.
    Phân tích hình ảnh sơ đồ tính và trả về DUY NHẤT một JSON hợp lệ (không markdown) theo đúng cấu trúc:
    {
      "nodes": [{"id": 1, "x": 0.0, "y": 0.0, "label": "A"}],
      "elements": [{"node_start": 1, "node_end": 2}],
      "supports": [{"node_id": 1, "type": "hinged"}],
      "point_loads": [{"node_id": 2, "Fx": 0.0, "Fy": -10.0, "Mz": 0.0}],
      "distributed_loads": [{"element_id": 1, "q": -5.0}]
    }
    Quy ước bắt buộc:
    - Loại gối (type): chỉ dùng "hinged" (gối cố định), "roll" (gối di động), hoặc "fixed" (ngàm).
    - Gốc (0, 0) tại nút ngoài cùng bên trái. Trục X sang phải (mét), Trục Y hướng lên trên (mét).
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
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}
    }
    return json.loads(call_gemini_raw(payload))

# ==========================================
# 2. GIẢI FEM 2D & TỰ SINH THUYẾT MINH CHUẨN SÁCH GIÁO KHOA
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

def fmt_poly_linear(a, b, var="z"):
    parts = []
    if abs(a) > 1e-4:
        parts.append(f"{a:.2f}.{var}")
    if abs(b) > 1e-4 or not parts:
        if parts:
            sign = "+" if b >= 0 else "-"
            parts.append(f" {sign} {abs(b):.2f}")
        else:
            parts.append(f"{b:.2f}")
    return "".join(parts)

def fmt_poly_quad(a, b, c, var="z"):
    parts = []
    if abs(a) > 1e-4:
        parts.append(f"{a:.2f}.{var}^2")
    if abs(b) > 1e-4:
        if parts:
            sign = "+" if b >= 0 else "-"
            parts.append(f" {sign} {abs(b):.2f}.{var}")
        else:
            parts.append(f"{b:.2f}.{var}")
    if abs(c) > 1e-4 or not parts:
        if parts:
            sign = "+" if c >= 0 else "-"
            parts.append(f" {sign} {abs(c):.2f}")
        else:
            parts.append(f"{c:.2f}")
    return "".join(parts)

def build_textbook_explanation(model: dict, reactions_info: list, elem_results: list, hyperstatic_deg: int, all_N: list, all_Q: list, all_M: list) -> str:
    nodes = model["nodes"]
    node_label = {n["id"]: n.get("label") or f"N{n['id']}" for n in nodes}
    lines = []

    if hyperstatic_deg <= 0:
        lines.append("BÀI TOÁN HỆ TĨNH ĐỊNH (Bậc siêu tĩnh n = 0) - GIẢI BẰNG PHƯƠNG PHÁP MẶT CẮT")
        lines.append("")
        lines.append("I. XÁC ĐỊNH PHẢN LỰC GỐI TỰA:")
        lines.append("Thiết lập 3 phương trình cân bằng tĩnh học cho toàn hệ: Sum(Fx) = 0; Sum(Fy) = 0; Sum(M) = 0.")
        for r in reactions_info:
            lbl = node_label[r["node_id"]]
            if r["type"] == "fixed":
                lines.append(f"- Tại ngàm {lbl}: H_{lbl} = {r['Fx']:.2f} kN ; V_{lbl} = {r['Fy']:.2f} kN ; M_{lbl} = {r['M']:.2f} kNm")
            elif r["type"] == "hinged":
                lines.append(f"- Tại gối cố định {lbl}: H_{lbl} = {r['Fx']:.2f} kN ; V_{lbl} = {r['Fy']:.2f} kN")
            else:
                lines.append(f"- Tại gối di động {lbl}: V_{lbl} = {r['Fy']:.2f} kN")

        lines.append("")
        lines.append("II. VIẾT BIỂU THỨC NỘI LỰC BẰNG PHƯƠNG PHÁP MẶT CẮT:")
        for er in elem_results:
            e_idx = er["e_idx"]
            lbl1 = node_label[er["n1_id"]]
            lbl2 = node_label[er["n2_id"]]
            L = er["L"]
            q = er["q"]
            N1, Q1, M1 = er["N1"], er["Q1"], er["M1"]
            N2, Q2, M2 = er["N2"], er["Q2"], er["M2"]

            lines.append(f"_ Dùng mặt cắt m/c {e_idx}-{e_idx} qua đoạn {lbl1}{lbl2}, xét cân bằng phần bên trái (0 <= z <= {L:.2f} m):")
            lines.append(f"  + Phương trình cân bằng lực dọc (Sum Fx = 0):")
            lines.append(f"    => N_z(z) = {N1:.2f} (kN)")
            lines.append(f"  + Phương trình cân bằng lực cắt (Sum Fy = 0):")
            if abs(q) > 1e-4:
                lines.append(f"    Qy(z) - Q_trai - q.z = 0  <=>  Qy(z) = {fmt_poly_linear(q, Q1, 'z')} (kN)")
            else:
                lines.append(f"    Qy(z) - Q_trai = 0  <=>  Qy(z) = {Q1:.2f} (kN)")
            lines.append(f"  + Phương trình cân bằng momen tại trọng tâm mặt cắt O_{e_idx} (Sum M_/O{e_idx} = 0):")
            if abs(q) > 1e-4:
                lines.append(f"    Mx(z) - M_trai - Q_trai.z - (q.z^2)/2 = 0")
                lines.append(f"    <=> Mx(z) = {fmt_poly_quad(0.5 * q, Q1, M1, 'z')} (kNm)")
            else:
                lines.append(f"    Mx(z) - M_trai - Q_trai.z = 0")
                lines.append(f"    <=> Mx(z) = {fmt_poly_linear(Q1, M1, 'z')} (kNm)")

            lines.append(f"  * Thế cận hai đầu đoạn {lbl1}{lbl2}:")
            lines.append(f"    {{ z = 0        => Mx = {M1:.2f} kNm ; Qy = {Q1:.2f} kN  (tại {lbl1})")
            lines.append(f"    {{ z = {L:.2f} m  => Mx = {M2:.2f} kNm ; Qy = {Q2:.2f} kN  (tại {lbl2})")
            if abs(q) > 1e-5:
                z_ext = -Q1 / q
                if 0.0 < z_ext < L:
                    m_ext = M1 + Q1 * z_ext + 0.5 * q * z_ext * z_ext
                    lines.append(f"    => Cực trị tại z = {z_ext:.2f} m (Qy = 0): Mx_cuc_tri = {m_ext:.2f} kNm")
            lines.append("")
    else:
        lines.append(f"BÀI TOÁN HỆ SIÊU TĨNH (Bậc siêu tĩnh n = {hyperstatic_deg}) - PHƯƠNG PHÁP LỰC & NHÂN BIỂU ĐỒ")
        lines.append("")
        lines.append("I. XÁC ĐỊNH BẬC SIÊU TĨNH & CHỌN HỆ CƠ BẢN:")
        lines.append(f"- Tổng số liên kết tựa quy đổi C_tựa trừ 3 phương trình cân bằng tĩnh học => Bậc siêu tĩnh n = {hyperstatic_deg}.")
        lines.append(f"- Chọn hệ cơ bản tĩnh định bằng cách loại bỏ {hyperstatic_deg} liên kết thừa và thay bằng các ẩn lực X_1..X_{hyperstatic_deg}.")
        lines.append(f"- Hệ phương trình chính tắc của Phương pháp lực:")
        if hyperstatic_deg == 1:
            lines.append("  delta_11 . X_1 + Delta_1P = 0")
        else:
            lines.append("  Sum(delta_ij . X_j) + Delta_iP = 0   (i = 1, 2, ..., n)")
        lines.append("- Các hệ số delta_ij và số hạng tự do Delta_iP được tính bằng công thức nhân biểu đồ Vereshchagin:")
        lines.append("  delta_ij = Sum [ (Omega_i . y_cj) / EI ]  ;  Delta_iP = Sum [ (Omega_P . y_ci) / EI ]")
        lines.append("- Sau khi giải hệ phương trình chính tắc tìm được các ẩn X_i, nội lực cuối cùng được xác định theo nguyên lý cộng tác dụng:")
        lines.append("  M = M_ngang_1 . X_1 + ... + M_ngang_n . X_n + M_P^0")
        lines.append("")
        lines.append("II. KẾT QUẢ PHẢN LỰC GỐI TỰA SAU KHI GIẢI SIÊU TĨNH:")
        for r in reactions_info:
            lbl = node_label[r["node_id"]]
            lines.append(f"- Tại nút {lbl} ({r['type']}): H_{lbl} = {r['Fx']:.2f} kN ; V_{lbl} = {r['Fy']:.2f} kN ; M_{lbl} = {r['M']:.2f} kNm")
        lines.append("")
        lines.append("III. BIỂU THỨC & GIÁ TRỊ NỘI LỰC CUỐI CÙNG TRÊN CÁC ĐOẠN THANH:")
        for er in elem_results:
            e_idx = er["e_idx"]
            lbl1 = node_label[er["n1_id"]]
            lbl2 = node_label[er["n2_id"]]
            L = er["L"]
            q = er["q"]
            Q1, M1, Q2, M2 = er["Q1"], er["M1"], er["Q2"], er["M2"]
            lines.append(f"- Đoạn {lbl1}{lbl2} (L = {L:.2f} m, 0 <= z <= {L:.2f} m):")
            lines.append(f"  + Qy(z) = {fmt_poly_linear(q, Q1, 'z')} (kN)  => Tại {lbl1}: {Q1:.2f} kN ; Tại {lbl2}: {Q2:.2f} kN")
            lines.append(f"  + Mx(z) = {fmt_poly_quad(0.5 * q, Q1, M1, 'z')} (kNm) => Tại {lbl1}: {M1:.2f} kNm ; Tại {lbl2}: {M2:.2f} kNm")
            if abs(q) > 1e-5:
                z_ext = -Q1 / q
                if 0.0 < z_ext < L:
                    m_ext = M1 + Q1 * z_ext + 0.5 * q * z_ext * z_ext
                    lines.append(f"  + Cực trị tại z = {z_ext:.2f} m (Qy = 0): Mx = {m_ext:.2f} kNm")

    max_N_abs = max(abs(v) for v in all_N) if all_N else 0.0
    max_Q_abs = max(abs(v) for v in all_Q) if all_Q else 0.0
    max_M_abs = max(abs(v) for v in all_M) if all_M else 0.0
    lines.append("")
    lines.append("KẾT LUẬN GIÁ TRỊ NỘI LỰC NGUY HIỂM:")
    lines.append(f"- Lực dọc lớn nhất:   |N|_max = {max_N_abs:.2f} kN")
    lines.append(f"- Lực cắt lớn nhất:   |Q|_max = {max_Q_abs:.2f} kN")
    lines.append(f"- Momen uốn lớn nhất: |M|_max = {max_M_abs:.2f} kNm")
    return "\n".join(lines)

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

    # Bậc siêu tĩnh ngoài = tổng phản lực tựa - 3 phương trình cân bằng tĩnh học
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

    lines = [f"✅ *KẾT QUẢ PHẢN LỰC GỐI TỰA* (Hệ {'tĩnh định' if hyperstatic_deg == 0 else f'siêu tĩnh bậc {hyperstatic_deg}'}):"]
    reactions_info = []
    for sup in model.get("supports", []):
        idx = node_map[sup["node_id"]]
        rx = R_global[3*idx] if (3*idx) in fixed_dofs else 0.0
        ry = R_global[3*idx+1] if (3*idx+1) in fixed_dofs else 0.0
        rm = R_global[3*idx+2] if (3*idx+2) in fixed_dofs else 0.0
        lines.append(f"• Nút {sup['node_id']} ({sup['type']}): Fx = `{rx:.2f}` kN | Fy = `{ry:.2f}` kN | M = `{rm:.2f}` kNm")
        reactions_info.append({"node_id": sup["node_id"], "type": sup["type"], "Fx": rx, "Fy": ry, "M": rm})
    reaction_text = "\n".join(lines)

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

    explanation_text = build_textbook_explanation(
        model, reactions_info, elem_results, hyperstatic_deg, all_N, all_Q, all_M
    )

    def render_diagram(mode: str, title: str, fill_rgb: tuple, line_rgb: tuple) -> bytes:
        W, H = 900, 450
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        font = get_vn_font(18)
        font_val = get_vn_font(16)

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
    return reaction_text, images, explanation_text

# ==========================================
# 3. TẠO FILE PDF THUYẾT MINH LỜI GIẢI
# ==========================================
def build_solution_pdf(explanation_text: str, images: dict) -> bytes:
    W, H = 1240, 1754
    margin = 75
    font_title = get_vn_font(32)
    font_h2 = get_vn_font(23)
    font_body = get_vn_font(19)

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
    y += 50
    draw.line([(margin, y), (W - margin, y)], fill=(15, 45, 110), width=3)
    y += 25

    for raw_line in explanation_text.splitlines():
        if not raw_line.strip():
            y += 12
            continue
        is_heading = raw_line.startswith(("I.", "II.", "III.", "BÀI TOÁN", "KẾT LUẬN"))
        if is_heading:
            if y > H - margin - 80:
                new_page()
            draw.text((margin, y), raw_line.strip(), fill=(180, 30, 30), font=font_h2)
            y += 35
        else:
            wrapped = textwrap.wrap(raw_line, width=96)
            for w_line in wrapped:
                if y > H - margin - 40:
                    new_page()
                draw.text((margin + 10, y), w_line, fill=(25, 25, 25), font=font_body)
                y += 28

    new_page()
    draw.text((margin, y), "BIỂU ĐỒ NỘI LỰC (N, Q, M)", fill=(180, 30, 30), font=font_h2)
    y += 40

    img_keys = ["sodo.png", "lucdoc_N.png", "luccat_Q.png", "momen_M.png"]
    target_w = W - 2 * margin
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

# ==========================================
# 4. SERVERLESS HANDLER CHUẨN CỦA VERCEL
# ==========================================
class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "SBVL AI Bot is running!"}).encode())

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
                        _, images, explanation_text = solve_structure(parsed_model)
                        pdf_bytes = build_solution_pdf(explanation_text, images)

                        client.post(
                            f"{TELEGRAM_API_URL}/sendDocument",
                            data={"chat_id": str(chat_id), "caption": "📄 File PDF thuyết minh lời giải chi tiết & biểu đồ N, Q, M"},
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

                    except Exception as e:
                        client.post(f"{TELEGRAM_API_URL}/sendMessage", json={
                            "chat_id": chat_id,
                            "text": f"❌ Lỗi khi giải bài toán: {str(e)}"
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
