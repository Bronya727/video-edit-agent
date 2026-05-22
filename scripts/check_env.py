import os
import sys

print("Python:", sys.version)
print("Executable:", sys.executable)

packages = [
    "numpy",
    "pandas",
    "sklearn",
    "pydantic",
    "yaml",
    "dotenv",
    "openai",
    "gradio",
    "sentence_transformers",
    "transformers",
    "cv2",
]

for p in packages:
    try:
        __import__(p)
        print(f"{p}: OK")
    except Exception as e:
        print(f"{p}: FAILED -> {repr(e)}")

try:
    import torch
    print("torch:", torch.__version__)
    print("torch cuda:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch check failed:", repr(e))

print("VEA_ROOT:", os.getenv("VEA_ROOT"))
print("VEA_CODE:", os.getenv("VEA_CODE"))
print("VEA_DATA:", os.getenv("VEA_DATA"))
print("VEA_CACHE:", os.getenv("VEA_CACHE"))
print("VEA_ENV:", os.getenv("VEA_ENV"))
print("HF_HOME:", os.getenv("HF_HOME"))
print("TORCH_HOME:", os.getenv("TORCH_HOME"))
print("PIP_CACHE_DIR:", os.getenv("PIP_CACHE_DIR"))
print("CONDA_PKGS_DIRS:", os.getenv("CONDA_PKGS_DIRS"))
