
from flask import Flask, render_template, request, jsonify, send_file
import torch
import gc
import io
import os

import fitz
from docx import Document
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


# -----------------------------------------
# MODEL CONFIGURATION
# -----------------------------------------

MODEL_NAMES = {
    "en_indic": "ai4bharat/indictrans2-en-indic-dist-200M",
    "indic_en": "ai4bharat/indictrans2-indic-en-dist-200M",
    "indic_indic": "ai4bharat/indictrans2-indic-indic-dist-320M",
    "nllb": "facebook/nllb-200-distilled-600M"
}

tokenizer = None
model = None
current_model_name = None

ip = IndicProcessor(inference=True)


# -----------------------------------------
# INDIAN LANGUAGE CODES
# -----------------------------------------

LANGUAGES = {
    "en": "eng_Latn",
    "as": "asm_Beng",
    "bn": "ben_Beng",
    "brx": "brx_Deva",
    "doi": "doi_Deva",
    "gom": "gom_Deva",
    "gu": "guj_Gujr",
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "ks": "kas_Arab",
    "mai": "mai_Deva",
    "ml": "mal_Mlym",
    "mni": "mni_Beng",
    "mr": "mar_Deva",
    "ne": "npi_Deva",
    "or": "ory_Orya",
    "pa": "pan_Guru",
    "sa": "san_Deva",
    "sat": "sat_Olck",
    "sd": "snd_Arab",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ur": "urd_Arab"
}


# -----------------------------------------
# INTERNATIONAL LANGUAGE CODES
# -----------------------------------------

INTERNATIONAL_LANGUAGES = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ru": "rus_Cyrl",
    "pt": "por_Latn",
    "zh": "zho_Hans",
    "ar": "arb_Arab"
}


# -----------------------------------------
# LOAD SELECTED MODEL
# -----------------------------------------

def load_translation_model(model_type):

    global tokenizer, model, current_model_name

    model_name = MODEL_NAMES[model_type]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if current_model_name == model_name and model is not None:
        return device

    if model is not None:
        print("\nReleasing previous translation model...")

        del model
        del tokenizer

        model = None
        tokenizer = None
        current_model_name = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nLoading model: {model_name}")
    print("Please wait...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True
    ).to(device)

    model.eval()
    current_model_name = model_name

    print("Model loaded successfully!")

    return device


# -----------------------------------------
# CHECK LANGUAGE SELECTIONS
# -----------------------------------------

def validate_languages(source_language, target_language):

    valid_source = (
        source_language in LANGUAGES
        or source_language in INTERNATIONAL_LANGUAGES
    )

    valid_target = (
        target_language in LANGUAGES
        or target_language in INTERNATIONAL_LANGUAGES
    )

    if not valid_source or not valid_target:
        raise ValueError("Selected language is not supported.")

    source_is_indian = (
        source_language in LANGUAGES and source_language != "en"
    )

    target_is_indian = (
        target_language in LANGUAGES and target_language != "en"
    )

    source_is_international = (
        source_language in INTERNATIONAL_LANGUAGES
        and source_language != "en"
    )

    target_is_international = (
        target_language in INTERNATIONAL_LANGUAGES
        and target_language != "en"
    )

    if (
        (source_is_indian and target_is_international)
        or (source_is_international and target_is_indian)
    ):
        raise ValueError(
            "Indian-to-international translation is not enabled yet. "
            "Please select English as the intermediate language."
        )


# -----------------------------------------
# TRANSLATE TEXT USING AI MODELS
# -----------------------------------------

def translate_text_content(source_text, source_language, target_language):

    validate_languages(source_language, target_language)

    if source_language == target_language:
        return source_text

    print(f"\nTranslating: {source_language} -> {target_language}")

    # INDIC TRANS 2
    if (
        source_language in LANGUAGES
        and target_language in LANGUAGES
    ):

        if source_language == "en":
            model_type = "en_indic"
        elif target_language == "en":
            model_type = "indic_en"
        else:
            model_type = "indic_indic"

        device = load_translation_model(model_type)

        src_lang = LANGUAGES[source_language]
        tgt_lang = LANGUAGES[target_language]

        batch = ip.preprocess_batch(
            [source_text],
            src_lang=src_lang,
            tgt_lang=tgt_lang
        )

        inputs = tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True
        ).to(device)

        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=5,
                num_return_sequences=1
            )

        decoded = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        translations = ip.postprocess_batch(
            decoded,
            lang=tgt_lang
        )

        return translations[0]

    # NLLB INTERNATIONAL TRANSLATION
    device = load_translation_model("nllb")

    src_lang = INTERNATIONAL_LANGUAGES[source_language]
    tgt_lang = INTERNATIONAL_LANGUAGES[target_language]

    tokenizer.src_lang = src_lang

    inputs = tokenizer(
        source_text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(device)

    target_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=target_token_id,
            max_length=256,
            num_beams=4
        )

    return tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]


# -----------------------------------------
# SPLIT LONG DOCUMENTS INTO SMALL CHUNKS
# -----------------------------------------

def split_into_chunks(text, max_chars=350):

    chunks = []

    for paragraph in text.splitlines():

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        while len(paragraph) > max_chars:

            split_position = paragraph.rfind(
                " ", 0, max_chars
            )

            if split_position <= 0:
                split_position = max_chars

            chunks.append(paragraph[:split_position].strip())
            paragraph = paragraph[split_position:].strip()

        if paragraph:
            chunks.append(paragraph)

    return chunks


# -----------------------------------------
# EXTRACT TEXT FROM UPLOADED DOCUMENT
# -----------------------------------------

def extract_document_text(file, extension):

    file_bytes = file.read()

    if extension == ".pdf":

        pdf = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        text = "\n\n".join(
            page.get_text("text") for page in pdf
        )

        pdf.close()
        return text

    elif extension == ".docx":

        document = Document(io.BytesIO(file_bytes))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        return "\n\n".join(paragraphs)

    elif extension == ".txt":

        try:
            return file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            return file_bytes.decode("utf-8", errors="replace")

    raise ValueError("Only PDF, DOCX and TXT files are supported.")


# -----------------------------------------
# HOME PAGE
# -----------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# -----------------------------------------
# DASHBOARD
# -----------------------------------------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# -----------------------------------------
# TEXT TRANSLATOR PAGE
# -----------------------------------------

@app.route("/translator")
def translator():
    return render_template("translator.html")


# -----------------------------------------
# DOCUMENT TRANSLATOR PAGE
# -----------------------------------------

@app.route("/document")
def document_translator():
    return render_template("document.html")


# -----------------------------------------
# SIGN LANGUAGE TRANSLATOR PAGE
# -----------------------------------------

@app.route("/sign-translator")
def sign_translator():
    return render_template("sign_translator.html")


# -----------------------------------------
# TEXT TRANSLATION API
# -----------------------------------------

@app.route("/api/translate", methods=["POST"])
def translate():

    try:

        data = request.get_json(silent=True)

        if not data:
            return jsonify({"error": "No translation data received."}), 400

        source_text = data.get("text", "").strip()
        source_language = data.get("source_language", "")
        target_language = data.get("target_language", "")

        if not source_text:
            return jsonify({"error": "Please enter some text."}), 400

        if len(source_text) > 5000:
            return jsonify({
                "error": "Text must not exceed 5000 characters."
            }), 400

        result = translate_text_content(
            source_text,
            source_language,
            target_language
        )

        print("Translation completed successfully!")

        return jsonify({"translation": result})

    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        print("\nTranslation error:", str(e))
        return jsonify({
            "error": "Translation failed: " + str(e)
        }), 500


# -----------------------------------------
# DOCUMENT TRANSLATION API
# -----------------------------------------

@app.route("/api/translate-document", methods=["POST"])
def translate_document():

    try:

        uploaded_file = request.files.get("document")

        source_language = request.form.get("source_language", "")
        target_language = request.form.get("target_language", "")

        if not uploaded_file or not uploaded_file.filename:
            return jsonify({"error": "Please upload a document."}), 400

        extension = os.path.splitext(uploaded_file.filename)[1].lower()

        if extension not in [".pdf", ".docx", ".txt"]:
            return jsonify({
                "error": "Please upload a PDF, DOCX or TXT file."
            }), 400

        validate_languages(source_language, target_language)

        extracted_text = extract_document_text(
            uploaded_file,
            extension
        )

        if not extracted_text.strip():
            return jsonify({
                "error": "No readable text found. Scanned PDFs need OCR."
            }), 400

        chunks = split_into_chunks(extracted_text)

        if not chunks:
            return jsonify({
                "error": "The uploaded document contains no translatable text."
            }), 400

        translated_chunks = []

        for index, chunk in enumerate(chunks, start=1):

            print(f"Translating document section {index}/{len(chunks)}")

            translated_chunks.append(
                translate_text_content(
                    chunk,
                    source_language,
                    target_language
                )
            )

        translated_text = "\n\n".join(translated_chunks)

        # Create downloadable DOCX output
        output_document = Document()

        for paragraph in translated_text.split("\n\n"):
            if paragraph.strip():
                output_document.add_paragraph(paragraph)

        output_buffer = io.BytesIO()
        output_document.save(output_buffer)
        output_buffer.seek(0)

        original_name = os.path.splitext(
            os.path.basename(uploaded_file.filename)
        )[0]

        download_name = original_name + "_translated.docx"

        print("Document translation completed!")

        return send_file(
            output_buffer,
            as_attachment=True,
            download_name=download_name,
            mimetype=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            )
        )

    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:

        print("\nDocument translation error:", str(e))

        return jsonify({
            "error": "Document translation failed: " + str(e)
        }), 500


# -----------------------------------------
# FILE SIZE ERROR
# -----------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum upload size is 10 MB."
    }), 413


# -----------------------------------------
# RUN APPLICATION
# -----------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True
    )


