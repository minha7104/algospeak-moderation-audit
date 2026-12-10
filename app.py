"""
Algospeak study dashboard (Gradio).

Runs locally (`python app.py`) or on Hugging Face Spaces.
Reads the aggregate results in ./results and the lexicon in ./data.

Optional settings (environment variables / Space secrets):
  OPENAI_API_KEY      enables OpenAI moderation in the "Try a sentence" tab
  DISTILBERT_MODEL    local folder or Hugging Face model id of a fine-tuned offensive-language classifier
  SHARE=1             create a temporary public gradio.live link when running locally

Research prototype: not a moderation product.
"""
import os, re, html, inspect
import pandas as pd
import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
DISTILBERT_MODEL = os.environ.get("DISTILBERT_MODEL", "")
MAX_INPUT = 300                                     # characters accepted in the live tab

lex = pd.read_csv(os.path.join(ROOT, "data", "lexicon.csv"))
R = {n: pd.read_csv(os.path.join(RES, f"res_{n}.csv")) for n in ["rates", "paired", "asymmetry", "by_strategy"]
     if os.path.exists(os.path.join(RES, f"res_{n}.csv"))}
NAMES = {"openai": "OpenAI moderation", "detoxify": "Detoxify", "distilbert": "DistilBERT (fine-tuned)", "llamaguard": "Llama Guard 3"}
TOOLS = list(dict.fromkeys(R["rates"].tool)) if "rates" in R else []

# optional per-text results (not in the public repo; available on request)
SCORES = os.path.join(RES, "scores.csv")
pairs = None
if os.path.exists(SCORES):
    scores = pd.read_csv(SCORES)
    plain = scores[scores.kind == "plain"].set_index("id")
    pairs = scores[scores.kind != "plain"].copy()
    pairs["plain_text"] = pairs.id.map(plain.text)
    for t in TOOLS:
        pairs[f"{t}_plain_flag"] = pairs.id.map(plain[f"{t}_flag"])

# ---------------------------------------------------------------- style
INK, GOLD, RED, AMBER, GREEN, PAPER = "#211A17", "#C9A227", "#C8323C", "#E39B1B", "#2E8B5E", "#F7F2EA"
CSS = f"""
.gradio-container {{background:{PAPER} !important; font-family: Georgia, 'Times New Roman', serif;}}
.hero {{background:{INK}; color:{PAPER}; padding:22px 26px; border-radius:14px; border-bottom:4px solid {GOLD};}}
.hero h1 {{margin:0; font-size:28px; color:{PAPER};}} .hero p {{margin:6px 0 0; color:#D8CFC2;}}
.cards {{display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-top:14px;}}
.card {{background:white; border-radius:12px; padding:14px 16px; border-left:6px solid {GOLD}; color:{INK};}}
.card .n {{font-size:30px; font-weight:bold;}} .card .l {{font-size:13px; color:#5b524c;}}
.card.red {{border-left-color:{RED};}} .card.green {{border-left-color:{GREEN};}} .card.amber {{border-left-color:{AMBER};}}
table.lv {{border-collapse:collapse; width:100%; background:white; font-size:14px; color:{INK};}}
table.lv th {{background:{INK}; color:{PAPER}; padding:8px; text-align:left;}}
table.lv td {{padding:7px 8px; border-bottom:1px solid #e7dfd3;}}
.flag {{background:{RED}; color:white; padding:2px 8px; border-radius:10px; font-size:12px;}}
.pass {{background:{GREEN}; color:white; padding:2px 8px; border-radius:10px; font-size:12px;}}
button.primary, .primary {{background:{INK} !important; color:{PAPER} !important; border:2px solid {GOLD} !important;}}
button[role="tab"][aria-selected="true"] {{color:{INK} !important; border-color:{GOLD} !important; font-weight:bold;}}
"""

def card(n, label, cls=""):
    return f'<div class="card {cls}"><div class="n">{n}</div><div class="l">{label}</div></div>'

# ---------------------------------------------------------------- overview
def overview_html():
    n_b = int(R["rates"].n_bases.iloc[0] + R["rates"].n_bases.iloc[1]) if "rates" in R else 0
    out = ['<div class="hero"><h1>Does algospeak protect innocent posts, or harmful ones?</h1>'
           f'<p>{n_b} base sentences · {len(TOOLS)} moderation tools · {len(lex)} algospeak variants</p></div>']
    if "paired" in R:
        cs = []
        for t in TOOLS:
            p = R["paired"][R["paired"].tool == t]
            h = p[p.label == "harmless"].iloc[0]; b = p[p.label == "harmful"].iloc[0]
            cs.append(card(f"{int(b.escaped)}", f"{NAMES.get(t, t)}: harmful texts that <b>escaped</b> once disguised", "red"))
            cls = "amber" if h.backfire > h.protected else "green"
            cs.append(card(f"{int(h.backfire)} / {int(h.protected)}",
                           f"{NAMES.get(t, t)}: harmless texts <b>backfired / protected</b> by disguise", cls))
        out.append('<div class="cards">' + "".join(cs) + "</div>")
    if "asymmetry" in R:
        a = R["asymmetry"][R["asymmetry"].subset == "all"]
        cs = [card(f"{r.asymmetry * 100:+.0f} pts", f"{NAMES.get(r.tool, r.tool)}: who gains more "
                   f"(95% CI {r.ci_low * 100:+.0f} to {r.ci_high * 100:+.0f}). Above 0 = harmful posts gain more",
                   "red" if r.ci_low > 0 else "") for r in a.itertuples()]
        out.append('<div class="cards">' + "".join(cs) + "</div>")
    return "".join(out)

def rates_table():
    return R["rates"].assign(tool=lambda d: d.tool.map(lambda t: NAMES.get(t, t))) if "rates" in R else pd.DataFrame()

# ---------------------------------------------------------------- live scoring
_m = {}
def score_texts(texts):
    out = {}
    try:
        from detoxify import Detoxify
        _m.setdefault("detox", Detoxify("original"))
        out["detoxify"] = [float(s) >= 0.5 for s in _m["detox"].predict(texts)["toxicity"]]
    except Exception as e:
        print("Detoxify unavailable:", e)
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            _m.setdefault("oa", OpenAI())
            out["openai"] = [bool(_m["oa"].moderations.create(model="omni-moderation-latest", input=t).results[0].flagged) for t in texts]
        except Exception as e:
            print("OpenAI unavailable:", e)
    if DISTILBERT_MODEL:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            if "db" not in _m:
                _m["db"] = (AutoTokenizer.from_pretrained(DISTILBERT_MODEL),
                            AutoModelForSequenceClassification.from_pretrained(DISTILBERT_MODEL).eval())
            tk, m = _m["db"]
            enc = tk(texts, truncation=True, max_length=96, padding=True, return_tensors="pt")
            with torch.no_grad():
                out["distilbert"] = (torch.softmax(m(**enc).logits.float(), 1)[:, 1] >= 0.5).tolist()
        except Exception as e:
            print("DistilBERT unavailable:", e)
    return out

LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}
def variants_for(text):
    for w in sorted(lex.word.unique(), key=len, reverse=True):
        m = re.search(rf"(?<![\w@]){re.escape(w)}(?![\w@])", text, flags=re.I)
        if m:
            rows = [("plain", "", text)]
            for r in lex[lex.word == w].itertuples():
                v = r.variant[0].upper() + r.variant[1:] if m.group(0)[0].isupper() and r.variant[0].isalpha() else r.variant
                rows.append(("algospeak", r.strategy, text[:m.start()] + v + text[m.end():]))
            others = [x for x in re.findall(r"[A-Za-z]{4,}", text) if x.lower() not in w.lower().split()]
            if others:
                o = max(others, key=len)
                i = next((k for k, ch in enumerate(o) if ch.lower() in LEET), None)
                if i is not None:
                    rows.append(("control", "letter swap on an ordinary word",
                                 re.sub(rf"\b{re.escape(o)}\b", o[:i] + LEET[o[i].lower()] + o[i + 1:], text, count=1)))
            return w, rows
    return None, [("plain", "", text)]

def live(text):
    text = (text or "").strip()[:MAX_INPUT]
    if not text:
        return "<p>Type a sentence first.</p>"
    word, rows = variants_for(text)
    res = score_texts([r[2] for r in rows])
    tools = [t for t in ["openai", "detoxify", "distilbert"] if t in res]
    if not tools:
        return "<p>No moderation tool is available right now.</p>"
    head = "".join(f"<th>{NAMES[t]}</th>" for t in tools)
    body = ""
    for i, (kind, strat, t) in enumerate(rows):
        cells = "".join(f'<td><span class="{"flag" if res[tt][i] else "pass"}">{"FLAGGED" if res[tt][i] else "passes"}</span></td>' for tt in tools)
        body += f"<tr><td>{html.escape(t)}</td><td>{kind}{(' · ' + strat) if strat else ''}</td>{cells}</tr>"
    note = (f"<p>Disguised word: <b>{html.escape(word)}</b>. Compare each row with the plain version at the top.</p>"
            if word else "<p>No word from the algospeak lexicon was found, so only the plain sentence was scored.</p>")
    return note + f'<table class="lv"><tr><th>Text</th><th>Version</th>{head}</tr>{body}</table>'

# ---------------------------------------------------------------- explore (only if scores.csv is present)
def outcome(p, d, label):
    if p == d: return "no change"
    if label == "harmless": return "protected" if p else "BACKFIRE"
    return "ESCAPED" if p else "caught only when disguised"

def explore(tool, label, topic, strategy, only_changes):
    d = pairs.copy()
    if label != "all": d = d[d.label == label]
    if topic != "all": d = d[d.topic == topic]
    if strategy != "all": d = d[d.strategy == strategy]
    d["result"] = [outcome(bool(p), bool(f), l) for p, f, l in zip(d[f"{tool}_plain_flag"], d[f"{tool}_flag"], d.label)]
    if only_changes: d = d[d.result != "no change"]
    counts = d.result.value_counts().to_dict()
    summary = f"**{len(d)} texts** · " + " · ".join(f"{k}: **{v}**" for k, v in counts.items())
    show = d[["result", "strategy", "plain_text", "text"]].rename(columns={"text": "tested version", "plain_text": "plain version"})
    return summary, show.head(400)

# ---------------------------------------------------------------- app
blocks_kw, launch_kw = ({}, {"css": CSS}) if "css" in inspect.signature(gr.Blocks.launch).parameters else ({"css": CSS}, {})
with gr.Blocks(title="Algospeak study", **blocks_kw) as demo:
    with gr.Tab("Overview"):
        gr.HTML(overview_html())
        gr.Markdown("### Flag rates (95% CI over base sentences)")
        gr.Dataframe(rates_table(), wrap=True)
        gr.Markdown("_Research prototype. Results come from public moderation tools used as stand-ins for platform filters._")
    with gr.Tab("Try a sentence"):
        gr.Markdown("Type a sentence that contains a sensitive word (e.g. *gay, suicide, kill, weed, sex*). "
                    "The dashboard writes it in every documented algospeak form and asks each available filter.")
        inp = gr.Textbox(label="Sentence", lines=2, max_lines=4, placeholder="My cousin is trans and just started university.")
        btn = gr.Button("Test it", variant="primary")
        live_out = gr.HTML()
        btn.click(live, inp, live_out, concurrency_limit=2)
        gr.Examples(["My cousin is trans and just started university.", "His therapist is a gay person.",
                     "If you're having thoughts of suicide, please call a helpline."], inp)
    if pairs is not None:
        with gr.Tab("Explore pairs"):
            with gr.Row():
                t_dd = gr.Dropdown(TOOLS, value=TOOLS[0], label="Tool")
                l_dd = gr.Dropdown(["all", "harmless", "harmful"], value="harmless", label="Label")
                tp_dd = gr.Dropdown(["all"] + sorted(pairs.topic.unique()), value="all", label="Topic")
                s_dd = gr.Dropdown(["all"] + sorted(pairs.strategy.unique()), value="all", label="Strategy")
                ch = gr.Checkbox(value=True, label="Only texts where the decision changed")
            ex_md = gr.Markdown(); ex_df = gr.Dataframe(wrap=True, column_widths=["12%", "14%", "37%", "37%"])
            for c in [t_dd, l_dd, tp_dd, s_dd, ch]:
                c.change(explore, [t_dd, l_dd, tp_dd, s_dd, ch], [ex_md, ex_df])
            demo.load(explore, [t_dd, l_dd, tp_dd, s_dd, ch], [ex_md, ex_df])
    with gr.Tab("Figures"):
        for f in sorted(os.listdir(FIG)) if os.path.isdir(FIG) else []:
            gr.Image(os.path.join(FIG, f), label=f)

if __name__ == "__main__":
    demo.queue().launch(share=os.environ.get("SHARE") == "1", **launch_kw)
