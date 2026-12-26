
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("Loading NLLB model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

model.eval()

def translate(text, source_language, target_language):
    tokenizer.src_lang = source_language

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_language),
            max_length=200
        )

    return tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]

result = translate(
    "Hello, how are you?",
    "eng_Latn",
    "zho_Hans"
)

print("English: Hello, how are you?")
print("Chinese:", result)