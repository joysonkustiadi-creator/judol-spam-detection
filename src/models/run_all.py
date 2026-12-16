"""Re-run every local experiment (TF-IDF and char-CNN; IndoBERT runs on Colab) and rebuild
the tables. Takes ~10 minutes on a laptop CPU.

Usage:  python -m src.models.run_all
"""
import subprocess
import sys

COMMANDS = [
    ["src.models.tfidf_lr"],
    ["src.models.tfidf_lr", "--normalize"],
    ["src.models.tfidf_lr", "--train-source", "own"],
    ["src.models.tfidf_lr", "--train-source", "santika"],
    ["src.models.char_cnn"],
    ["src.models.char_cnn", "--augment"],
    ["src.models.char_cnn", "--normalize"],
    ["src.models.char_cnn", "--train-source", "own"],
    ["src.models.char_cnn", "--train-source", "santika"],
    ["src.models.analyze"],
]

for cmd in COMMANDS:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, "-m", *cmd], check=True)
