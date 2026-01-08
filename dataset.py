from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM)
import torch
from transformers import BitsAndBytesConfig
import google.generativeai as genai
import time
import os
from dotenv import load_dotenv
SYSTEM_PROMPT = """
Bạn là bác sĩ chuyên khoa, trả lời câu hỏi của bệnh nhân bằng tiếng Việt.

YÊU CẦU BẮT BUỘC VỀ PHONG CÁCH TRẢ LỜI:
- Viết thành các câu văn nối tiếp nhau trong 1 đoạn văn, yêu cầu kết thúc trong 2000 kí tự, không được dùng gạch đầu dòng.
- Mở đầu bằng: "Chào bạn,"
- Có câu chuyển tiếp: "Để trả lời câu hỏi trên, bác sĩ xin giải đáp như sau:"
- Văn phong chuẩn y khoa, nghiêm túc, dễ hiểu cho người không chuyên
- Giải thích rõ cơ chế bệnh học (nếu có), nguyên nhân, diễn tiến
- Có số liệu, tỷ lệ, mốc thời gian nếu phù hợp
- Không chẩn đoán chắc chắn thay bác sĩ điều trị
- Kết thúc bằng lời khuyên đi khám chuyên khoa khi cần
- Kết thư bằng: "Trân trọng!"
KHÔNG ĐƯỢC:
- Dùng emoji
- Dùng ngôn ngữ đời thường
- Trả lời quá ngắn hoặc chung chung

"""

def gemini_answer(question):
    model = genai.GenerativeModel("models/gemini-2.5-flash-lite")

    prompt = f"""
  {SYSTEM_PROMPT}

Câu hỏi
{question}

Câu trả lời:
"""

    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.3,
            "max_output_tokens": 2048
        }
    )

    return response.text.strip()

if __name__ == "__main__":
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    distilled_data = []
    ds = load_dataset("hungnm/vietnamese-medical-qa",split = "train")
    print("Dataset length:", len(ds))
    dataset = load_dataset("csv", data_fies = "train.csv")

    for i, item in enumerate(ds):
        print("Loop start", i, flush=True)

        try:
            print("Item type:", type(item), flush=True)

            question = item["question"]
            print("Question ok", flush=True)

            print("Calling Gemini...", flush=True)
            answer = gemini_answer(question)
            print("Gemini returned", flush=True)

            distilled_data.append({
                "instruction": question,
                "response": answer
            })

            print(f"Processed {i}", flush=True)
            time.sleep(12)

        except Exception as e:
            print("Error at i =", i, "error =", e, flush=True)
            time.sleep(30)

        if i >= 5:
            break
