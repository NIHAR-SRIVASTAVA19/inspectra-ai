"""The app's look: one stylesheet on top of the theme in .streamlit/config.toml."""
import streamlit as st

CSS = """
<style>
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 5rem; }
h1, h2, h3 { letter-spacing: -0.015em; }
h2 { font-size: 1.75rem !important; }
h3 { font-size: 1.12rem !important; padding-top: .9rem !important; }

/* sidebar: brand and pill navigation */
.brand { display: flex; align-items: center; gap: .7rem; margin: -.6rem 0 1.1rem; }
.brand .logo { width: 38px; height: 38px; border-radius: 11px; display: grid;
  place-items: center; font-weight: 800; color: #fff; font-size: 1.05rem;
  background: linear-gradient(135deg, #6D5EF9, #22B8CF); }
.brand b { display: block; font-size: 1.08rem; color: #fff; line-height: 1.2; }
.brand span { font-size: .74rem; color: #9BA3C9; }
[data-testid="stSidebar"] :is([data-testid="stElementContainer"], [data-testid="stRadio"],
  [data-testid="stRadioGroup"], [data-testid="stRadioGroup"] > div) { width: 100% !important; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: .25rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] { width: 100%; margin: 0;
  padding: .55rem .75rem; border-radius: .6rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: #1B2148; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: #2A3170; box-shadow: inset 3px 0 0 #8B85FF; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
  display: none; }  /* the radio circle */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity: .75; }
[data-testid="stHeaderActionElements"] { display: none; }  /* anchor links beside headings */

/* cards: metrics, bordered containers, forms, expanders */
[data-testid="stMetric"] { background: #fff; border: 1px solid #E3E6EF; border-radius: .8rem;
  padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(17,22,51,.05); height: 100%; }
[data-testid="stMetricLabel"] p { color: #69708A; font-size: .78rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .04em; }
[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 700; }
[class*="st-key-card_"] { background: #fff; border-radius: .8rem;
  box-shadow: 0 1px 2px rgba(17,22,51,.05); }
[class*="st-key-card_"]:hover { border-color: #C3C0F7; }
[data-testid="stForm"], [data-testid="stExpander"] details { background: #fff; }

/* tabs */
[data-baseweb="tab-list"] { gap: .25rem; }
[data-baseweb="tab"] { padding: .55rem .9rem !important; font-weight: 600; }

/* chat */
[data-testid="stChatMessage"] { background: #fff; border: 1px solid #E3E6EF;
  border-radius: .9rem; padding: 1rem 1.1rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #EEEDFD; border-color: #DEDCFA; }

/* workflow progress */
.steps { display: flex; gap: .5rem; margin: .2rem 0 .9rem; }
.step { flex: 1; border-top: 4px solid #DDE0EC; padding-top: .4rem; font-size: .8rem;
  font-weight: 600; color: #8A90A8; }
.step.done { border-color: #4F46E5; color: #4F46E5; }
.step.now { border-color: #4F46E5; color: #1E2333; }
.step.now::after { content: " · current"; font-weight: 500; color: #69708A; }
</style>
"""

BRAND = """<div class="brand"><div class="logo">IA</div>
<div><b>Inspectra AI</b><span>Field inspection copilot</span></div></div>"""


def apply() -> None:
    st.html(CSS)
