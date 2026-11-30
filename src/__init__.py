import os

if os.name == "nt" and os.path.exists("E:\\"):
    os.environ.setdefault("TORCH_HOME", r"E:\torch-cache")