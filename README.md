# smart.notebook-Ai
# AI Notebook

NotebookLM-style app: Sources, Chat and Studio (audio, slides, video, mind map, reports, flashcards, quiz, infographic).

## Setup

1. Install Python 3.10+.
2. Install libraries:
   ```
   pip install -r requirements.txt
   ```
3. Add your Gemini API key (get one at https://aistudio.google.com/apikey). Pick ONE way:
   - Environment variable: `export GEMINI_API_KEY=your_key` (Windows: `set GEMINI_API_KEY=your_key`)
   - Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put your key in it
   - Paste it in the sidebar when the app opens (kept in session memory only)
4. Run:
   ```
   streamlit run app.py
   ```

## Where data is saved

- `data/notebook.db`: notebooks, sources, chats, Studio entries
- `data/idx/`: FAISS search index for each notebook
- `data/out/`: generated MP3, MP4, PPTX and PNG files

## Notes

- Never commit `secrets.toml` or the `data/` folder to GitHub.
- Video export needs ffmpeg (normally installed automatically with moviepy).
- To use a different Gemini model: `export GEMINI_MODEL=model-name`.
