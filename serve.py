"""Start the demo at http://localhost:8010 (python serve.py)."""
import os, uvicorn
os.chdir(os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__": uvicorn.run("backend.main:app", app_dir=".", host="127.0.0.1", port=int(os.environ.get("PORT", 8010)))
