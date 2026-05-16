"""
=============================================================================
  app.py — Live Gradio Demo for the Fine-Tuned T5-Small QA Model
=============================================================================

This is a standalone inference file.  It does NOT train the model.
It loads the saved tokenizer and model weights from  ./saved_t5_model
and launches a local Gradio web interface for live question answering.

Usage:
    python app.py
=============================================================================
"""

import os
import re
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
import torch
import gradio as gr
from transformers import AutoTokenizer, T5ForConditionalGeneration

# ──────────────────────────────────────────────────────────────────────────────
# 1.  Device Detection
# ──────────────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n{'='*60}")
print(f"  Device selected: {device.upper()}")
if device == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
print(f"{'='*60}\n")

# ──────────────────────────────────────────────────────────────────────────────
# 2.  Load Saved Model & Tokenizer
# ──────────────────────────────────────────────────────────────────────────────
MODEL_DIR = "./results/final/saved_t5_model_100epochs"    #change the model directory to load a different model to test  
print(f"Loading tokenizer and model from  {MODEL_DIR}  …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print(f"Model loaded and moved to {device.upper()}.\n")

DARK_CSS = """
body, .gradio-container {
    background: #0a0a0a !important;
    color: #e5e5e5 !important;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}
.main-wrap {
    max-width: 980px;
    margin: 0 auto;
    padding: 56px 20px;
}
.hero {
    padding: 34px;
    border: 1px solid #262626;
    border-radius: 24px;
    background: linear-gradient(180deg, #141414 0%, #0f0f0f 100%);
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.5);
    border-bottom: 3px solid #f97316;
}
.hero h1 {
    margin: 0 0 10px;
    color: #f97316;
    font-size: 42px;
    letter-spacing: -0.04em;
}
.hero p {
    margin: 0;
    color: #a3a3a3;
    font-size: 16px;
}
.support-card {
    margin-top: 18px;
    padding: 22px;
    border: 1px solid #262626;
    border-radius: 20px;
    background: #141414;
}
textarea, input {
    background: #1a1a1a !important;
    color: #e5e5e5 !important;
    border: 1px solid #333333 !important;
    border-radius: 14px !important;
}
textarea:focus, input:focus {
    border-color: #f97316 !important;
    box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.2) !important;
}
button.primary {
    background: #f97316 !important;
    color: #000000 !important;
    border: 0 !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
}
button.primary:hover {
    background: #fb923c !important;
}
.answer-card {
    min-height: 190px;
    padding: 18px;
    border: 1px solid #262626;
    border-radius: 18px;
    background: #1a1a1a;
}
.answer-card p {
    color: #d4d4d4;
    line-height: 1.65;
}
.answer-card strong {
    color: #f97316;
}
.examples {
    margin-top: 14px;
    color: #f97316;
}
footer {
    display: none !important;
}
"""

# ──────────────────────────────────────────────────────────────────────────────
# 3.  Inference Function
# ──────────────────────────────────────────────────────────────────────────────

def answer_question(question: str) -> str:
    """
    Takes a user question string, tokenizes it with the T5 task prefix,
    moves the tensors to the model's device, generates a response using
    model.generate(), decodes the output, and returns the cleaned string.
    """
    if not question.strip():
        return "Please enter a question."

    input_text = "question: " + question

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=250,      # A high upper limit for safety
            early_stopping=True,     # Stops dynamically when it reaches a natural end
            num_beams=4,             # Explores multiple paths to find the most coherent answer
            repetition_penalty=2.5,  # Prevents infinite word-loops
        )

    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    answer = format_answer(answer)
    return answer


def format_answer(text: str) -> str:
    """
    Post-process model output to add Markdown formatting:
      - Split numbered items (1. 2. 3.) onto separate lines
      - Bold label-like patterns  (e.g. "Product/Service Defect:")
      - Bold quoted terms         (e.g. "Order History" -> **Order History**)
    """
    # Bold patterns like  "Customer Support Hours"  or  "Track Order"
    text = re.sub(r'"([^"]+)"', r'**\1**', text)
    # Bold label patterns like  Product/Service Defect:  or  Shipping Address:
    text = re.sub(
        r'(?<![\w*])([A-Z][A-Za-z]+(?:[\s/][A-Z][A-Za-z]+)+):',
        r'**\1:**',
        text,
    )
    # Split numbered items onto separate lines  (e.g. "1. ... 2. ..." → newlines)
    text = re.sub(r'\s*(\d+)\.\s+', r'\n\n\1. ', text)
    # Split bullet dashes onto separate lines
    text = re.sub(r'\s*-\s+', r'\n\n- ', text)
    return text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Gradio Web UI
# ──────────────────────────────────────────────────────────────────────────────

# Quick sanity check before launching
test_q = "How do I track my order?"
print(f'  Sanity check: "{test_q}"')
print(f'  → "{answer_question(test_q)}"\n')

with gr.Blocks(title="Customer Support", css=DARK_CSS) as demo:
    with gr.Column(elem_classes=["main-wrap"]):
        gr.HTML(
            """
            <section class="hero">
                <h1>Customer Support</h1>
                <p>T5 small Fine-tuned Question Answering Model</p>
            </section>
            """
        )

        with gr.Row(elem_classes=["support-card"]):
            with gr.Column(scale=3):
                question_box = gr.Textbox(
                    lines=5,
                    placeholder="Type your question here...",
                    label="Question",
                )
                submit_btn = gr.Button("Send request", variant="primary", size="lg", elem_classes=["primary"])
            with gr.Column(scale=3):
                answer_box = gr.Markdown(
                    value="Your response will appear here.",
                    label="Response",
                    elem_classes=["answer-card"],
                )

        gr.Markdown("### Common questions", elem_classes=["examples"])
        gr.Examples(
            examples=[
                ["How do I track my order?"],
                ["What is your return policy?"],
                ["How long does shipping take?"],
                ["Can I pay in installments?"],
                ["How do I reset my password?"],
                ["I want to cancel my order"],
                ["Where is my refund?"],
                ["How can I contact customer support?"],
            ],
            inputs=question_box,
        )

        submit_btn.click(fn=answer_question, inputs=question_box, outputs=answer_box)
        question_box.submit(fn=answer_question, inputs=question_box, outputs=answer_box)

print("Launching Gradio interface …\n")
demo.launch(share=False)
