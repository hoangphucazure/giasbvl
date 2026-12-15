def parse_image_with_gemini(img_bytes: bytes) -> dict:
    b64_img = base64.b64encode(img_bytes).decode("utf-8")
    prompt = """
    Bạn là kỹ sư kết cấu chuyên về Sức bền vật liệu.
    Hãy đọc CẨN THẬN từng con số kích thước chiều dài, lực tập trung P, tải phân bố q, momen M trên ảnh và trả về DUY NHẤT một JSON hợp lệ (không markdown) theo đúng cấu trúc:
    {
      "nodes": [{"id": 1, "x": 0.0, "y": 0.0, "label": "A"}],
      "elements": [{"node_start": 1, "node_end": 2, "length": 2.0}],
      "supports": [{"node_id": 1, "type": "fixed"}],
      "point_loads": [{"node_id": 2, "Fx": 0.0, "Fy": -10.0, "Mz": 20.0}],
      "distributed_loads": [{"element_id": 2, "q": -5.0}]
    }
    Quy ước bắt buộc:
    - Đọc chính xác từng số ghi trên đường kích thước (ví dụ: 2m -> 2.0, 1m -> 1.0) và ghi vào "length" của từng phần tử, đồng thời tính tọa độ x cộng dồn chính xác từ trái sang phải bắt đầu từ x = 0.0.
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

    # Tự động chuẩn hóa lại tọa độ x theo đúng "length" nếu là dầm ngang (y == 0) để tránh AI cộng nhầm
    nodes = data.get("nodes", [])
    elements = data.get("elements", [])
    if nodes and elements and all(abs(n.get("y", 0.0)) < 1e-6 for n in nodes):
        node_by_id = {n["id"]: n for n in nodes}
        node_by_id[elements[0]["node_start"]]["x"] = 0.0
        for el in elements:
            L_val = el.get("length")
            if L_val is not None and L_val > 0:
                x_start = node_by_id[el["node_start"]]["x"]
                node_by_id[el["node_end"]]["x"] = round(x_start + float(L_val), 4)
    return data
