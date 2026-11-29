import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.pop("STEER_MODEL", None)
os.environ.pop("STEER_TEST_MODEL", None)
