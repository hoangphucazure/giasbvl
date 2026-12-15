def generate_explanation_text(model: dict, reactions: list, section_forces: list, preferred_model: str = None) -> str:
    prompt = f"""
    Viết thuyết minh giải bài toán Sức bền vật liệu ngắn gọn, đầy đủ 3 phần theo trình tự giải tay dựa trên số liệu chính xác đã giải:
    1. Phương trình cân bằng tìm phản lực gối tựa (khớp với số liệu phản lực đã cho).
    2. Biểu thức nội lực Q(z), M(z), N(z) trên từng đoạn thanh từ trái sang phải và giá trị tại hai đầu đoạn.
    3. Kết luận |Q|max, |M|max.

    Quy định định dạng:
    - Tiếng Việt có dấu rõ ràng, viết thẳng công thức dạng Q(z) = 20 - 5z, M(z) = -2.5z^2 + 20z - 60 (không dùng LaTeX $, không dùng markdown ** hay #).

    Dữ liệu: {json.dumps(model, ensure_ascii=False)}
    Phản lực: {json.dumps(reactions, ensure_ascii=False)}
    Nội lực đầu-cuối đoạn: {json.dumps(section_forces, ensure_ascii=False)}
    """
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 8192,
            "thinkingConfig": {"thinkingBudget": 0}
        }
    }
    try:
        text, _ = call_gemini(payload, preferred_model=preferred_model)
        return text
    except Exception:
        # Dự phòng nếu model không hỗ trợ tham số thinkingConfig
        payload["generationConfig"].pop("thinkingConfig", None)
        text, _ = call_gemini(payload)
        return text
