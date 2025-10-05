import os, base64
from io import BytesIO
from PIL import Image
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Gemini SDK
from google import genai
from google.genai import types

load_dotenv()
print("Debugging - GEMINI_API_KEY from env:", os.getenv("GEMINI_API_KEY"))
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in .env")

app = Flask(__name__)
client = genai.Client(api_key=API_KEY)

# Model: native image generation (preview) — requires TEXT+IMAGE response
MODEL_ID = "gemini-2.0-flash-preview-image-generation"

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Prompt is required."}), 400

    try:
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]  # must include IMAGE
            ),
        )

        images_data_uris = []
        notes = []

        # The response is interleaved text + image parts
        for part in resp.candidates[0].content.parts:
            if getattr(part, "text", None):
                notes.append(part.text)
            elif getattr(part, "inline_data", None):
                img_bytes = part.inline_data.data  # raw bytes
                # (Optional) verify it opens
                Image.open(BytesIO(img_bytes))
                b64 = base64.b64encode(img_bytes).decode("utf-8")
                images_data_uris.append(f"data:image/png;base64,{b64}")

        if not images_data_uris:
            return jsonify({"error": "No image returned. Try a clearer prompt like 'Generate an image of ...'"}), 422

        return jsonify({"images": images_data_uris, "notes": notes})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
