"""AI Notebook - a NotebookLM-style app. Run: streamlit run app.py"""
import streamlit as st, sqlite3, json, os, io, re, uuid, shutil, textwrap, requests, fitz, docx
from bs4 import BeautifulSoup
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMB = "models/gemini-embedding-001"
D = "data"; OUT = f"{D}/out"; IDX = f"{D}/idx"
for p in (OUT, IDX): os.makedirs(p, exist_ok=True)
st.set_page_config("AI Notebook", "📓", layout="wide")

# ---------- DB ----------
def q(sql, a=()):
    a = tuple(json.dumps(x) if isinstance(x, (list, dict)) else x for x in a)
    with sqlite3.connect(f"{D}/notebook.db") as c:
        c.row_factory = sqlite3.Row
        r = c.execute(sql, a).fetchall(); c.commit(); return r
q("CREATE TABLE IF NOT EXISTS nb(id TEXT PRIMARY KEY, name TEXT)")
q("CREATE TABLE IF NOT EXISTS src(id TEXT PRIMARY KEY, nb TEXT, name TEXT, kind TEXT, pages TEXT)")
q("CREATE TABLE IF NOT EXISTS msg(id INTEGER PRIMARY KEY AUTOINCREMENT, nb TEXT, role TEXT, content TEXT)")
q("CREATE TABLE IF NOT EXISTS out(id TEXT PRIMARY KEY, nb TEXT, kind TEXT, title TEXT, data TEXT, file TEXT, ts DEFAULT CURRENT_TIMESTAMP)")

# ---------- API key (env / secrets / session only; never stored on disk) ----------
def key():
    k = os.getenv("GEMINI_API_KEY") or st.session_state.get("key")
    if not k:
        try: k = st.secrets["GEMINI_API_KEY"]
        except Exception: k = None
    if not k: raise RuntimeError("Gemini API key missing. Set GEMINI_API_KEY or enter it in the sidebar.")
    return k

def llm(prompt, temp=0.3):
    c = ChatGoogleGenerativeAI(model=MODEL, google_api_key=key(), temperature=temp).invoke(prompt).content
    if isinstance(c, list):  # newer models return [{"type":"text","text":...}] blocks
        c = "".join(b if isinstance(b, str) else b.get("text", "") for b in c)
    return c

def jparse(t):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    return json.loads(t)

def ljson(prompt):
    return jparse(llm(prompt + "\nReturn ONLY valid JSON, no commentary."))

def web(query):
    from google import genai
    from google.genai import types
    r = genai.Client(api_key=key()).models.generate_content(
        model=MODEL, contents=query,
        config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]))
    links = []
    try:
        for g in r.candidates[0].grounding_metadata.grounding_chunks:
            links.append((g.web.title, g.web.uri))
    except Exception: pass
    return r.text or "", links

# ---------- sources ----------
def pseudo(t, n=3000):
    t = t.strip(); return [(i // n + 1, t[i:i + n]) for i in range(0, len(t), n)] or [(1, "")]

def read_upload(f):
    n = f.name.lower(); raw = f.read()
    if n.endswith(".pdf"):
        return [(i + 1, p.get_text()) for i, p in enumerate(fitz.open(stream=raw, filetype="pdf"))]
    if n.endswith(".docx"):
        return pseudo("\n".join(p.text for p in docx.Document(io.BytesIO(raw)).paragraphs))
    return pseudo(raw.decode("utf-8", "ignore"))

def read_url(u):
    r = requests.get(u, timeout=20, headers={"User-Agent": "Mozilla/5.0"}); r.raise_for_status()
    s = BeautifulSoup(r.text, "html.parser")
    for t in s(["script", "style", "nav", "footer"]): t.decompose()
    return (s.title.string.strip() if s.title and s.title.string else u), pseudo(s.get_text(" ", strip=True))

def add_src(nb, name, kind, pages):
    q("INSERT INTO src VALUES(?,?,?,?,?)", (uuid.uuid4().hex[:8], nb, name, kind, json.dumps(pages)))
    reindex(nb)

def reindex(nb):
    docs = []
    sp = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    for s in q("SELECT * FROM src WHERE nb=?", (nb,)):
        for p, t in json.loads(s["pages"]):
            for c in sp.split_text(t):
                docs.append(Document(page_content=c, metadata={"source": s["name"], "page": p}))
    path = f"{IDX}/{nb}"; shutil.rmtree(path, ignore_errors=True)
    if docs:
        FAISS.from_documents(docs, GoogleGenerativeAIEmbeddings(model=EMB, google_api_key=key())).save_local(path)

def ctx(nb, limit=60000):
    parts = [f"[{s['name']} p.{p}] {t}" for s in q("SELECT * FROM src WHERE nb=?", (nb,)) for p, t in json.loads(s["pages"])]
    return "\n".join(parts)[:limit]

# ---------- chat ----------
def ask(nb, question, simple):
    hist = "\n".join(f"{m['role']}: {m['content']}" for m in q("SELECT * FROM msg WHERE nb=? ORDER BY id DESC LIMIT 6", (nb,))[::-1])
    path = f"{IDX}/{nb}"
    if not os.path.exists(path):
        if not q("SELECT 1 FROM src WHERE nb=?", (nb,)):
            raise RuntimeError("This notebook has no sources. Go to Sources, choose a file and press 'Add files'.")
        reindex(nb)  # sources exist but index is missing (failed earlier or server restarted): rebuild, real error shows if it fails
    vs = FAISS.load_local(path, GoogleGenerativeAIEmbeddings(model=EMB, google_api_key=key()), allow_dangerous_deserialization=True)
    ctxt = "\n\n".join(f"[{d.metadata['source']}, p.{d.metadata['page']}]\n{d.page_content}" for d in vs.similarity_search(question, k=8))
    style = "Explain in very simple English, short sentences, with an example." if simple else "Be clear and thorough."
    a = llm(f"You are a study assistant. Answer ONLY from the sources. Cite every claim as [Source, p.N]. "
            f"If the answer isn't in the sources, say so. {style}\n\nSources:\n{ctxt}\n\nConversation:\n{hist}\n\nQuestion: {question}")
    q("INSERT INTO msg(nb,role,content) VALUES(?,?,?)", (nb, "user", question))
    q("INSERT INTO msg(nb,role,content) VALUES(?,?,?)", (nb, "assistant", a))
    return a

# ---------- studio helpers ----------
def font(sz):
    for f in ("DejaVuSans.ttf", "Arial.ttf"):
        try: return ImageFont.truetype(f, sz)
        except Exception: pass
    return ImageFont.load_default(size=sz)

def tts_bytes(text, tld="com"):
    b = io.BytesIO(); gTTS(text, lang="en", tld=tld).write_to_fp(b); return b.getvalue()

def slide_img(title, bullets, path):
    im = Image.new("RGB", (1280, 720), "#14213d"); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1280, 14], fill="#fca311"); d.text((60, 50), title[:60], font=font(54), fill="#fca311")
    y = 170
    for b in bullets[:6]:
        for i, l in enumerate(textwrap.wrap(b, 62)):
            d.text((90, y), ("• " if i == 0 else "  ") + l, font=font(34), fill="white"); y += 48
        y += 14
    im.save(path)

def infographic(j, path):
    W = 1080; pts = j.get("key_points", [])[:8]; st_ = j.get("stats", [])[:4]
    H = 300 + (260 if st_ else 0) + len(pts) * 130 + 60
    im = Image.new("RGB", (W, H), "#f8f9fa"); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 200], fill="#3a0ca3")
    d.text((50, 60), "\n".join(textwrap.wrap(j.get("title", ""), 38)[:2]), font=font(50), fill="white")
    y = 230
    if st_:
        w = (W - 100) // len(st_)
        for i, s in enumerate(st_):
            x = 50 + i * w; d.rounded_rectangle([x, y, x + w - 20, y + 200], 20, fill="#4cc9f0")
            d.text((x + 20, y + 30), str(s.get("value", ""))[:10], font=font(52), fill="#03045e")
            d.text((x + 20, y + 120), "\n".join(textwrap.wrap(str(s.get("label", "")), 16)[:2]), font=font(24), fill="#03045e")
        y += 260
    for i, p in enumerate(pts):
        d.ellipse([50, y, 110, y + 60], fill="#f72585"); d.text((72, y + 10), str(i + 1), font=font(34), fill="white")
        d.text((140, y), "\n".join(textwrap.wrap(p, 55)[:3]), font=font(30), fill="#222"); y += 130
    im.save(path)

def mm_dot(tree):
    lines = ["digraph M{rankdir=LR;node[shape=box,style=\"rounded,filled\",fillcolor=\"#e0e7ff\",fontname=Helvetica];"]
    n = [0]
    def w(t, p=None):
        i = n[0]; n[0] += 1; lines.append(f'n{i}[label="{t["name"].replace(chr(34), "")}"];')
        if p is not None: lines.append(f"n{p}->n{i};")
        for c in t.get("children", []): w(c, i)
    w(tree); lines.append("}"); return "".join(lines)

def podcast_script(c, focus):
    return ljson(f"Write an engaging two-host podcast (Alex and Sam) teaching the sources below in simple English. {focus}"
                 f'Format: [{{"speaker":"Alex","text":"..."}}] with 14-20 turns.\n\nSources:\n{c}')

def make_audio(script, path):
    with open(path, "wb") as f:
        for t in script: f.write(tts_bytes(t["text"], "com" if t["speaker"] == "Alex" else "co.uk"))

def gen(kind, nb, focus, opt):
    c = ctx(nb)
    if not c.strip(): raise RuntimeError("Add sources first.")
    f = f"Focus: {focus}. " if focus else ""; oid = uuid.uuid4().hex[:8]; base = f"Use ONLY these sources. {f}"
    if kind == "Reports":
        t = llm(f"{base}Write a {opt} in Markdown with headings, key terms, and page references like [Source p.N].\n\n{c}")
        return opt, t, None
    if kind == "Flashcards":
        return "Flashcards", json.dumps(ljson(f'{base}Create {opt} flashcards: [{{"q":"","a":""}}]\n\n{c}')), None
    if kind == "Quiz":
        j = ljson(f'{base}Create {opt} MCQs: [{{"q":"","options":["A","B","C","D"],"answer":0,"explanation":""}}] (answer = index 0-3)\n\n{c}')
        return "Quiz", json.dumps(j), None
    if kind == "Mind Map":
        j = ljson(f'{base}Create a mind map tree, depth 3, max 6 children per node: {{"name":"","children":[...]}}\n\n{c}')
        return "Mind Map", mm_dot(j), None
    if kind == "Infographic":
        j = ljson(f'{base}Create an infographic: {{"title":"","stats":[{{"value":"","label":""}}],"key_points":["..."]}}\n\n{c}')
        p = f"{OUT}/{oid}.png"; infographic(j, p); return j.get("title", "Infographic"), json.dumps(j), p
    if kind == "Audio Overview":
        s = podcast_script(c, f); p = f"{OUT}/{oid}.mp3"; make_audio(s, p); return "Audio Overview", json.dumps(s), p
    j = ljson(f'{base}Create a {opt} slide presentation: {{"title":"","slides":[{{"title":"","bullets":["",""],"narration":"2-3 sentences"}}]}}\n\n{c}')
    if kind == "Slide Deck":
        pr = Presentation()
        for s in j["slides"]:
            sl = pr.slides.add_slide(pr.slide_layouts[1]); sl.shapes.title.text = s["title"]
            tf = sl.placeholders[1].text_frame; tf.text = s["bullets"][0] if s["bullets"] else ""
            for b in s["bullets"][1:]: tf.add_paragraph().text = b
            sl.notes_slide.notes_text_frame.text = s.get("narration", "")
        p = f"{OUT}/{oid}.pptx"; pr.save(p); return j.get("title", "Slide Deck"), json.dumps(j), p
    if kind == "Video Overview":
        from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips
        clips = []
        for i, s in enumerate(j["slides"][:7]):
            ip, ap = f"{OUT}/{oid}_{i}.png", f"{OUT}/{oid}_{i}.mp3"
            slide_img(s["title"], s["bullets"], ip)
            open(ap, "wb").write(tts_bytes(s.get("narration") or s["title"]))
            a = AudioFileClip(ap); clips.append(ImageClip(ip).set_duration(a.duration + 0.4).set_audio(a))
        p = f"{OUT}/{oid}.mp4"
        concatenate_videoclips(clips, method="compose").write_videofile(p, fps=12, codec="libx264", audio_codec="aac", logger=None)
        return j.get("title", "Video Overview"), json.dumps(j), p

def save_out(nb, kind, title, data, file):
    title = " ".join(map(str, title)) if isinstance(title, list) else str(title)
    q("INSERT INTO out(id,nb,kind,title,data,file) VALUES(?,?,?,?,?,?)", (uuid.uuid4().hex[:8], nb, kind, title, data, file))

def dl(label, data, name, mime, key_):
    st.download_button(label, data, name, mime, key=key_)

def render(o):
    k, d, f, i = o["kind"], o["data"], o["file"], o["id"]
    if k == "Reports":
        st.markdown(d); dl("⬇ Download .md", d, f"{o['title']}.md", "text/markdown", "d" + i)
    elif k == "Flashcards":
        cards = json.loads(d)
        for n, c in enumerate(cards):
            with st.expander(f"{n + 1}. {c['q']}"): st.write(c["a"])
        csv = "question,answer\n" + "\n".join('"%s","%s"' % (c["q"].replace('"', "'"), c["a"].replace('"', "'")) for c in cards)
        dl("⬇ Download CSV", csv, "flashcards.csv", "text/csv", "d" + i)
    elif k == "Quiz":
        qs = json.loads(d); ans = {}
        for n, x in enumerate(qs): ans[n] = st.radio(f"{n + 1}. {x['q']}", x["options"], index=None, key=f"{i}{n}")
        if st.button("Submit quiz", key="s" + i):
            sc = sum(ans[n] == x["options"][x["answer"]] for n, x in enumerate(qs)); st.success(f"Score: {sc}/{len(qs)}")
            for n, x in enumerate(qs):
                st.write(("✅ " if ans[n] == x["options"][x["answer"]] else "❌ ") + f"**{x['q']}** → {x['options'][x['answer']]}. {x.get('explanation', '')}")
        dl("⬇ Download JSON", d, "quiz.json", "application/json", "d" + i)
    elif k == "Mind Map":
        st.graphviz_chart(d); dl("⬇ Download .dot", d, "mindmap.dot", "text/plain", "d" + i)
    elif k == "Infographic":
        st.image(f); dl("⬇ Download PNG", open(f, "rb").read(), "infographic.png", "image/png", "d" + i)
    elif k == "Audio Overview":
        st.audio(f)
        with st.expander("Transcript"):
            for t in json.loads(d): st.write(f"**{t['speaker']}:** {t['text']}")
        dl("⬇ Download MP3", open(f, "rb").read(), "podcast.mp3", "audio/mpeg", "d" + i)
    elif k == "Slide Deck":
        for s in json.loads(d)["slides"]:
            with st.expander(s["title"]): st.write("\n".join("- " + b for b in s["bullets"]))
        dl("⬇ Download PPTX", open(f, "rb").read(), "deck.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", "d" + i)
    elif k == "Video Overview":
        st.video(f); dl("⬇ Download MP4", open(f, "rb").read(), "overview.mp4", "video/mp4", "d" + i)

def guard(fn, msg="Working..."):
    try:
        with st.spinner(msg): return fn()
    except Exception as e:
        st.error(f"⚠️ {type(e).__name__}: {e}")

# ---------- sidebar ----------
sb = st.sidebar; sb.title("📓 AI Notebook")
dark = sb.toggle("Dark theme", True)
st.markdown(f"<style>.stApp{{background:{'#0e1117' if dark else '#ffffff'};color:{'#fafafa' if dark else '#111'}}}"
            f"section[data-testid=stSidebar]{{background:{'#1a1d24' if dark else '#f3f4f6'}}}"
            f".stApp *{{color:inherit}} .stButton button,.stDownloadButton button{{width:100%}}"
            "@media(max-width:640px){.block-container{padding:1rem .6rem}}</style>", unsafe_allow_html=True)
try: key()
except RuntimeError: st.session_state["key"] = sb.text_input("Gemini API key", type="password", help="Kept in session memory only.") or None
if sb.button("＋ New notebook"):
    q("INSERT INTO nb VALUES(?,?)", (uuid.uuid4().hex[:8], f"Notebook {len(q('SELECT 1 FROM nb')) + 1}")); st.rerun()
nbs = q("SELECT * FROM nb")
if not nbs: st.info("Create a notebook from the sidebar to begin."); st.stop()
cur = sb.selectbox("Notebook", [n["id"] for n in nbs], format_func=lambda i: next(n["name"] for n in nbs if n["id"] == i))
nm = sb.text_input("Rename", next(n["name"] for n in nbs if n["id"] == cur), key="rn" + cur)
if sb.button("Save name"): q("UPDATE nb SET name=? WHERE id=?", (nm, cur)); st.rerun()
if sb.button("🗑 Delete notebook"):
    for o in q("SELECT file FROM out WHERE nb=?", (cur,)):
        if o["file"] and os.path.exists(o["file"]): os.remove(o["file"])
    for t in ("nb", "src", "msg", "out"): q(f"DELETE FROM {t} WHERE {'id' if t == 'nb' else 'nb'}=?", (cur,))
    shutil.rmtree(f"{IDX}/{cur}", ignore_errors=True); st.rerun()

t1, t2, t3 = st.tabs(["📚 Sources", "💬 Chat", "🎨 Studio"])

# ---------- Sources ----------
with t1:
    c1, c2 = st.columns(2)
    with c1:
        ups = st.file_uploader("Upload PDF / Word / text", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
        if ups and st.button("Add files"):
            for u in ups: guard(lambda u=u: add_src(cur, u.name, "file", read_upload(u)), f"Reading {u.name}")
            st.rerun()
        url = st.text_input("Website link")
        if url and st.button("Add link"):
            def _a(): n, p = read_url(url); add_src(cur, n, "web", p)
            guard(_a, "Fetching page"); st.rerun()
        st.subheader("📝 New note")
        nt, nbody = st.text_input("Title", key="nt"), st.text_area("Note", key="nb_")
        if st.button("Save note") and nbody:
            guard(lambda: add_src(cur, nt or "Untitled note", "note", pseudo(nbody))); st.rerun()
    with c2:
        st.subheader("🔎 Discover sources")
        qy = st.text_input("Search the web"); mode = st.radio("Mode", ["Fast Research", "Deep Research"], horizontal=True)
        if qy and st.button("Search"):
            def _r():
                if mode.startswith("Fast"): return web(f"Research briefly with sources: {qy}")
                subs = ljson(f'List 4 distinct sub-questions to deeply research: "{qy}". JSON array of strings.')[:4]
                parts, links = [], []
                for s in subs:
                    t, l = web(s); parts.append(f"## {s}\n{t}"); links += l
                return llm(f"Synthesize a thorough, structured research report on '{qy}' from:\n" + "\n".join(parts)), links
            st.session_state["res"] = guard(_r, "Researching...")
        if st.session_state.get("res"):
            txt, links = st.session_state["res"]; st.markdown(txt)
            for tt, uu in dict.fromkeys(links): st.markdown(f"- [{tt}]({uu})")
            if st.button("➕ Add report as source"):
                guard(lambda: add_src(cur, f"Research: {qy}", "research", pseudo(txt))); st.rerun()
    st.subheader("Saved sources & notes")
    for s in q("SELECT * FROM src WHERE nb=?", (cur,)):
        a, b = st.columns([5, 1]); a.write(f"{'📝' if s['kind'] == 'note' else '🌐' if s['kind'] == 'web' else '📄'} {s['name']}")
        if b.button("✖", key="x" + s["id"]): q("DELETE FROM src WHERE id=?", (s["id"],)); guard(lambda: reindex(cur)); st.rerun()

# ---------- Chat ----------
with t2:
    simple = st.toggle("Explain in simple English", True)
    b1, b2, b3, b4 = st.columns(4); quick = None
    if b1.button("Summary"): quick = "Give a concise summary of all sources."
    if b2.button("Detailed notes"): quick = "Write detailed study notes with headings and bullet points."
    if b3.button("Explain every topic"): quick = "List and explain every main topic in the sources, one by one."
    if b4.button("🎙 Podcast"):
        def _p():
            s = podcast_script(ctx(cur), ""); p = f"{OUT}/{uuid.uuid4().hex[:8]}.mp3"; make_audio(s, p)
            save_out(cur, "Audio Overview", "Chat podcast", json.dumps(s), p); return p
        r = guard(_p, "Recording podcast...")
        if r: st.audio(r); st.caption("Saved in Studio too.")
    for m in q("SELECT * FROM msg WHERE nb=? ORDER BY id", (cur,)):
        with st.chat_message(m["role"]): st.markdown(m["content"])
    prompt = st.chat_input("Ask about your sources...") or quick
    if prompt:
        with st.chat_message("user"): st.write(prompt)
        a = guard(lambda: ask(cur, prompt, simple), "Thinking...")
        if a:
            with st.chat_message("assistant"): st.markdown(a)
            st.session_state["last"] = a
    if st.session_state.get("last") and st.button("💾 Save last answer as note"):
        guard(lambda: add_src(cur, "Chat note", "note", pseudo(st.session_state["last"]))); st.success("Saved to sources.")
    if st.button("Clear conversation"): q("DELETE FROM msg WHERE nb=?", (cur,)); st.rerun()

# ---------- Studio ----------
with t3:
    focus = st.text_input("Optional focus (topic, audience, chapter)")
    o1, o2, o3 = st.columns(3)
    rt = o1.selectbox("Report type", ["Study guide", "Detailed report", "Briefing doc"])
    cnt = o2.slider("Cards / questions", 5, 20, 10); ln = o3.selectbox("Deck length", ["6", "8", "10"])
    opts = {"Reports": rt, "Flashcards": cnt, "Quiz": cnt, "Slide Deck": ln, "Video Overview": ln}
    kinds = ["Audio Overview", "Slide Deck", "Video Overview", "Mind Map", "Reports", "Flashcards", "Quiz", "Infographic"]
    icons = dict(zip(kinds, "🎧 📊 🎬 🧠 📄 🗂 ❓ 🖼".split()))
    cols = st.columns(4)
    for n, k in enumerate(kinds):
        if cols[n % 4].button(f"{icons[k]} {k}", key="g" + k):
            r = guard(lambda k=k: gen(k, cur, focus, opts.get(k)), f"Generating {k}...")
            if r: save_out(cur, k, r[0], r[1], r[2]); st.rerun()
    st.subheader("Saved Studio content")
    for o in q("SELECT * FROM out WHERE nb=? ORDER BY ts DESC", (cur,)):
        with st.expander(f"{icons.get(o['kind'], '')} {o['kind']} — {o['title']}  ({o['ts'][:16]})"):
            guard(lambda o=o: render(o))
            if st.button("Delete", key="del" + o["id"]):
                if o["file"] and os.path.exists(o["file"]): os.remove(o["file"])
                q("DELETE FROM out WHERE id=?", (o["id"],)); st.rerun()
