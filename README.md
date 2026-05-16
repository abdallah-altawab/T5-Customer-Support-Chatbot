# E-Commerce Customer Support AI

An end-to-end Deep Learning Question Answering (QA) system fine-tuned on the T5-Small transformer architecture. This AI assistant is designed to answer common e-commerce customer support queries related to shipping, refunds, returns, account management, and order issues.

## Features

* Fine-tuned `t5-small` transformer model (60M parameters)
* Trained on a subset of the Bitext Customer Support dataset
* Evaluated using ROUGE metrics and Cross-Entropy Loss
* Interactive web interface powered by Gradio
* Supports real-time inference for customer support queries

## Project Structure

```text
t5-ecommerce-chatbot/
├── results/                          # Saved model weights (tracked with Git LFS)
│   ├── final/
│   │   ├── saved_t5_model_10epochs/
│   │   └── saved_t5_model_20epochs/
│   └── intermediate/
├── app.py                            # Gradio application for inference
├── model.ipynb                       # Training and evaluation notebook
├── requirements.txt                  # Project dependencies
├── README.md
└── .gitignore
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Mohamedgwad/T5-ecommerce-chatbot
cd T5-ecommerce-chatbot
```

### 2. Install Git LFS

This project stores trained model weights using Git LFS.

Install Git LFS from the official website:

https://git-lfs.com/

Then run:

```bash
git lfs install
git lfs pull
```

## Create a Virtual Environment and Install Dependencies

### Option 1: Using uv (faster)

Install `uv`:

```bash
pip install uv
```

Create a virtual environment:

```bash
uv venv
```

Activate the environment:

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

### Option 2: Using Python venv

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

Linux/macOS:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Launch the Gradio web interface:

```bash
python app.py
```

After running the command, a local Gradio URL will appear in the terminal.

## Model Information

* Base Model: `t5-small`
* Framework: Hugging Face Transformers
* Training Objective: Text-to-text question answering
* Task Domain: E-commerce customer support

## Dataset

This project uses a subset of the Bitext Customer Support dataset for training and evaluation.

## Notes

* Model checkpoints are tracked using Git LFS.
* Make sure Git LFS is installed before cloning large model files.
* It is recommended to use a GPU for training and inference.
