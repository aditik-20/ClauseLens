ClauseLens AI | Local Windows edition
1. Install Python 3.11 x64 including the py launcher, and Ollama for Windows.
2. Extract the entire folder. Open Ollama. Double-click Start.bat. Keep the terminal open.
3. Try the sample agreement and select Governing law, then Inspect contract.
   Look for Delaware on PDF page 2. Effective date is 1 April 2026 on page 1.
4. Next time start the same way. Press Ctrl+C in the terminal to stop Streamlit.

First setup needs internet for packages and Qwen. The first PDF loads BGE.
Optional: before opening a PDF, copy your complete bge-small-en-v1.5 folder
from Drive to models/bge-small-en-v1.5 inside this folder.
No Colab, API key or CUAD files are needed. After a successful first run, try
the sample again offline. Downloads and caches use several GB.
For VS Code, open this folder and run .\Start.bat in PowerShell.
If installation fails check py -3.11 --version and ollama list.
If your Python environment is damaged, rename .venv and restart Start.bat.
Use text-based PDFs under 20 MB, up to 250 pages. OCR is not included.
Your CPU generates quotations locally using Ollama Q4_K_M, a different
quantization from the Colab NF4 version. Evaluate separately before reporting
results. The original BGE token window, overlap and FAISS top-5 are retained.
A text match does not guarantee relevance. Confirm the cited PDF page.
