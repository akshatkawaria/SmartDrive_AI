"""SmartDrive AI design system: palette, global CSS, HTML building blocks and SVG illustrations.

Every visual element of the dashboard is built from the pieces here, so pages stay consistent.
Provenance tags make clear what a number is: a model output, a held-out evaluation result,
an experimental indicator, display-only GPS, or an illustration.
"""
from __future__ import annotations

import html

import streamlit as st

# ------------------------------------------------------------------------------ palette
BG, BG2 = "#060B16", "#0A1324"
PANEL, PANEL_HI, BORDER = "#0E1729", "#13203A", "#1C2A45"
TEXT, MUTED, FAINT = "#E7EEF9", "#8394B3", "#4A5B7A"
CYAN = "#22D3EE"          # interface accent, sensor signals
NORMAL = "#3B8CF6"        # class Normal (blue)
AGGRESSIVE = "#F5A524"    # class Aggressive (amber)
EXPERIMENTAL = "#A78BFA"  # experimental risk index (purple)
REFERENCE = "#94A3B8"     # GPS-only reference baseline (slate, dashed)
ALERT = "#FB7185"         # out-of-range / refused input
OK = "#34D399"            # validation passed

TAGS = {
    "model": ("Model output", CYAN),
    "heldout": ("Held-out evaluation", NORMAL),
    "experimental": ("Experimental", EXPERIMENTAL),
    "insample": ("In-sample", AGGRESSIVE),
    "illustrative": ("Illustration", REFERENCE),
    "gps": ("GPS · display only", REFERENCE),
    "rule": ("Threshold rule · not the model", REFERENCE),
    "data": ("Dataset facts", OK),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {{ --bg:{BG}; --panel:{PANEL}; --panel-hi:{PANEL_HI}; --border:{BORDER}; --text:{TEXT}; --muted:{MUTED};
        --cyan:{CYAN}; --normal:{NORMAL}; --agg:{AGGRESSIVE}; --exp:{EXPERIMENTAL}; --alert:{ALERT};
        --head: 'Space Grotesk', 'Inter', system-ui, sans-serif; --mono: 'JetBrains Mono', ui-monospace, monospace; }}
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(1200px 600px at 85% -10%, rgba(34,211,238,.10), transparent 60%),
              radial-gradient(900px 500px at -10% 30%, rgba(59,140,246,.08), transparent 60%),
              linear-gradient(180deg, {BG2} 0%, {BG} 100%);
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1360px; }}
.block-container, .block-container p, .block-container li, .block-container label {{ font-family: 'Inter', system-ui, sans-serif; }}
h1, h2, h3, h4 {{ font-family: var(--head) !important; letter-spacing: -.01em; }}
.block-container > div {{ animation: sd-fade .35s ease-out both; }}
@keyframes sd-fade {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes sd-pulse {{ 0%,100% {{ opacity: .55; }} 50% {{ opacity: 1; }} }}

/* ---------- sidebar navigation ---------- */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #08101F 0%, #060B16 100%); border-right: 1px solid {BORDER}; }}
/* Radio options as nav items and pills. Streamlit's markup differs between versions
   (label[data-baseweb="radio"] up to ~1.5x, data-testid="stRadioOption" later), so both are styled,
   and only the parts holding no text (the radio circle) are hidden: never the label itself. */
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] > * {{ width: 100%; margin: 0 !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"], [data-testid="stSidebar"] label[data-baseweb="radio"] {{ padding: 7px 12px; border-radius: 10px; margin: 0; width: 100%; display: flex; align-items: center;
  min-height: 0; border: 1px solid transparent; transition: background .15s, border-color .15s; }}
[data-testid="stRadioOption"] div:not([data-testid]):not(:has(p, span, input, [data-testid])), label[data-baseweb="radio"] div:not([data-testid]):not(:has(p, span, input, [data-testid])) {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover, [data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{ background: rgba(34,211,238,.06); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"], [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {{ background: linear-gradient(90deg, rgba(34,211,238,.16), rgba(34,211,238,.02));
  border-color: rgba(34,211,238,.35); box-shadow: inset 3px 0 0 {CYAN}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p, [data-testid="stSidebar"] label[data-baseweb="radio"] p {{ font-size: .92rem; font-weight: 500; color: {MUTED} !important; visibility: visible; display: block; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p, [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {{ color: {TEXT} !important; }}
[data-testid="stMain"] [data-testid="stRadioOption"], [data-testid="stMain"] label[data-baseweb="radio"] {{ padding: 6px 14px; border-radius: 99px; border: 1px solid {BORDER};
  background: {PANEL}; margin-right: 6px; transition: border-color .15s, background .15s; }}
[data-testid="stMain"] [data-testid="stRadioOption"]:hover, [data-testid="stMain"] label[data-baseweb="radio"]:hover {{ border-color: #2A3D62; }}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"], [data-testid="stMain"] label[data-baseweb="radio"]:has(input:checked) {{ border-color: {CYAN}; background: rgba(34,211,238,.12); }}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] p, [data-testid="stMain"] label[data-baseweb="radio"]:has(input:checked) p {{ color: {CYAN} !important; font-weight: 600; }}

/* ---------- widgets ---------- */
[data-testid="stBaseButton-primary"] {{ background: linear-gradient(135deg, #06B6D4, #3B82F6); border: 0; color: #031018;
  font-weight: 700; box-shadow: 0 6px 24px -8px rgba(34,211,238,.6); transition: transform .15s, box-shadow .15s; }}
[data-testid="stBaseButton-primary"]:hover {{ transform: translateY(-1px); box-shadow: 0 10px 30px -8px rgba(34,211,238,.75); color: #031018; }}
[data-testid="stBaseButton-secondary"] {{ background: {PANEL}; border: 1px solid {BORDER}; transition: border-color .15s, background .15s; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: {CYAN}; color: {CYAN}; background: {PANEL_HI}; }}
[data-testid="stFileUploaderDropzone"] {{ background: linear-gradient(180deg, rgba(34,211,238,.05), rgba(59,140,246,.03));
  border: 1.5px dashed rgba(34,211,238,.45); border-radius: 16px; padding: 26px; transition: border-color .2s, background .2s; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {CYAN}; background: rgba(34,211,238,.08); }}
[data-testid="stPlotlyChart"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 16px; padding: 6px 4px 2px; }}
[data-testid="stExpander"] details {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 12px; overflow: hidden; }}
[data-baseweb="tab-list"] {{ gap: 6px; }}
[data-baseweb="tab"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px 10px 0 0; padding: 6px 14px; }}
[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; padding: 12px 16px; }}

/* ---------- building blocks ---------- */
.sd-head {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; margin: 0 0 18px; flex-wrap: wrap; }}
.sd-kicker {{ font: 600 .72rem var(--mono); letter-spacing: .16em; text-transform: uppercase; color: {CYAN}; }}
.sd-head h1 {{ font-size: 2.05rem; margin: 2px 0 0; padding: 0; line-height: 1.15; }}
.sd-head p {{ color: {MUTED}; margin: 6px 0 0; max-width: 760px; }}
.sd-tag {{ display:inline-flex; align-items:center; gap:6px; padding: 3px 10px; border-radius: 99px; font: 600 .68rem var(--mono);
  letter-spacing: .06em; text-transform: uppercase; white-space: nowrap; }}
.sd-tag::before {{ content:''; width:6px; height:6px; border-radius:50%; background: currentColor; }}
.sd-card {{ background: linear-gradient(180deg, {PANEL_HI} 0%, {PANEL} 100%); border: 1px solid {BORDER}; border-radius: 16px;
  padding: 14px 16px; height: 100%; position: relative; overflow: hidden; transition: border-color .2s, transform .2s; }}
.sd-card:hover {{ border-color: #2A3D62; transform: translateY(-1px); }}
.sd-card .lbl {{ color: {MUTED}; font: 600 .7rem var(--mono); text-transform: uppercase; letter-spacing: .1em; }}
.sd-card .val {{ font: 700 1.9rem var(--mono); margin-top: 6px; line-height: 1.1; }}
.sd-card .sub {{ color: {MUTED}; font-size: .8rem; margin-top: 4px; }}
.sd-card .glow {{ position:absolute; right:-30px; top:-30px; width:110px; height:110px; border-radius:50%; filter: blur(28px); opacity:.22; }}
.sd-card .bar {{ height: 4px; border-radius: 4px; background: {BORDER}; margin-top: 10px; overflow: hidden; }}
.sd-card .bar > span {{ display:block; height:100%; border-radius:4px; }}
.sd-section {{ display:flex; align-items:center; gap:10px; margin: 22px 0 10px; flex-wrap: wrap; }}
.sd-section h3 {{ font-size: 1.08rem; margin: 0; padding: 0; }}
.sd-section .sub {{ color: {MUTED}; font-size: .82rem; }}
.sd-hero {{ position: relative; border: 1px solid {BORDER}; border-radius: 22px; overflow: hidden; padding: 30px 34px;
  background: radial-gradient(600px 300px at 80% 40%, rgba(34,211,238,.13), transparent 70%), linear-gradient(135deg, #0D1A31 0%, #081122 100%);
  display: grid; grid-template-columns: minmax(280px, 1fr) minmax(300px, 1.25fr); gap: 18px; align-items: center; }}
.sd-hero h1 {{ font-size: 2.6rem; line-height: 1.05; margin: 8px 0 10px; padding: 0; }}
.sd-hero [data-testid="stHeaderActionElements"] {{ display: none; }}
.sd-hero .grad {{ background: linear-gradient(90deg, {CYAN}, {NORMAL}); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.sd-hero p {{ color: {MUTED}; font-size: 1rem; margin: 0; }}
.sd-hero svg {{ width: 100%; height: auto; }}
.sd-steps {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; }}
.sd-step {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px; padding: 12px; position: relative; }}
.sd-step .n {{ font: 700 .7rem var(--mono); color: {CYAN}; }}
.sd-step .t {{ font-weight: 600; font-size: .88rem; margin-top: 4px; }}
.sd-step .d {{ color: {MUTED}; font-size: .74rem; margin-top: 2px; }}
.sd-step svg {{ width: 22px; height: 22px; stroke: {CYAN}; }}
.sd-empty {{ border: 1.5px dashed {BORDER}; border-radius: 20px; padding: 40px 24px; text-align: center; background: rgba(14,23,41,.55); }}
.sd-empty svg {{ width: 64px; height: 64px; stroke: {CYAN}; opacity: .85; animation: sd-pulse 2.4s ease-in-out infinite; }}
.sd-empty h3 {{ margin: 12px 0 4px; font-size: 1.15rem; }}
.sd-empty p {{ color: {MUTED}; margin: 0 auto; max-width: 520px; font-size: .9rem; }}
.sd-trip {{ display:flex; align-items:center; gap:12px; flex-wrap:wrap; background: {PANEL}; border: 1px solid {BORDER};
  border-radius: 14px; padding: 10px 14px; margin-bottom: 12px; }}
.sd-trip .name {{ font-weight: 600; }}
.sd-trip .meta {{ color: {MUTED}; font: 500 .78rem var(--mono); }}
.sd-note {{ display:flex; gap:10px; align-items:flex-start; border-radius: 12px; padding: 10px 14px; margin: 6px 0;
  font-size: .86rem; border: 1px solid; }}
.sd-note b {{ font-weight: 700; }}
.sd-list {{ display:flex; flex-direction:column; gap:8px; }}
.sd-row {{ display:grid; grid-template-columns: 74px 1fr auto; gap: 12px; align-items:center; background: {PANEL};
  border: 1px solid {BORDER}; border-radius: 12px; padding: 9px 12px; transition: border-color .15s; }}
.sd-row:hover {{ border-color: #2A3D62; }}
.sd-row .time {{ font: 600 .78rem var(--mono); color: {MUTED}; }}
.sd-row .what {{ font-size: .86rem; }}
.sd-row .what small {{ color: {MUTED}; display:block; font-size: .75rem; }}
.sd-dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; vertical-align: middle; }}
.sd-check {{ display:flex; align-items:center; gap:10px; padding: 7px 0; border-bottom: 1px solid {BORDER}; font-size:.88rem; }}
.sd-check:last-child {{ border-bottom: 0; }}
.sd-check .ic {{ width: 22px; height: 22px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
  font: 700 .75rem var(--mono); flex: none; }}
.sd-ds {{ background: linear-gradient(180deg, {PANEL_HI} 0%, {PANEL} 100%); border: 1px solid {BORDER}; border-radius: 16px;
  padding: 16px; height: 100%; border-top: 3px solid var(--c); }}
.sd-ds h4 {{ margin: 8px 0 4px; font-size: 1.02rem; padding: 0; }}
.sd-ds .cite {{ color: {MUTED}; font-size: .76rem; }}
.sd-ds .stats {{ display:flex; gap:14px; margin-top:12px; flex-wrap: wrap; }}
.sd-ds .stats div {{ font: 700 1.05rem var(--mono); }}
.sd-ds .stats small {{ display:block; font: 500 .66rem 'Inter', sans-serif; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.sd-legend {{ display:flex; gap:16px; flex-wrap:wrap; color:{MUTED}; font-size:.78rem; margin: 2px 0 6px; }}
.sd-legend i {{ display:inline-block; width:18px; height:4px; border-radius:2px; margin-right:6px; vertical-align: middle; }}
.sd-foot {{ color: {FAINT}; font-size: .74rem; margin-top: 26px; border-top: 1px solid {BORDER}; padding-top: 12px; }}
.sd-brand {{ display:flex; align-items:center; gap:10px; margin: 4px 0 2px; }}
.sd-brand b {{ font: 700 1.15rem var(--head); }}
.sd-brand small {{ display:block; color:{MUTED}; font-size:.72rem; }}
.sd-side-trip {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; padding: 10px 12px; font-size: .8rem; }}
.sd-side-trip .v {{ font: 700 1rem var(--mono); }}
@media (max-width: 900px) {{
  .sd-hero {{ grid-template-columns: 1fr; padding: 22px; }}
  .sd-hero h1 {{ font-size: 2rem; }}
  .sd-head h1 {{ font-size: 1.6rem; }}
  .sd-card .val {{ font-size: 1.5rem; }}
  .sd-row {{ grid-template-columns: 60px 1fr; }}
  .sd-row > :last-child {{ grid-column: 1 / -1; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


# ------------------------------------------------------------------------------ building blocks
def tag(kind: str, text: str | None = None) -> str:
    label, color = TAGS[kind]
    return (f'<span class="sd-tag" style="color:{color};background:{color}1f;border:1px solid {color}55">'
            f'{esc(text or label)}</span>')


def page_header(kicker: str, title: str, subtitle: str = "", right: str = "") -> None:
    st.markdown(f'<div class="sd-head"><div><div class="sd-kicker">{esc(kicker)}</div><h1>{esc(title)}</h1>'
                f'{f"<p>{subtitle}</p>" if subtitle else ""}</div><div>{right}</div></div>', unsafe_allow_html=True)


def section(title: str, sub: str = "", tags: str = "") -> None:
    st.markdown(f'<div class="sd-section"><h3>{esc(title)}</h3>{tags}'
                f'{f"<span class=sub>{sub}</span>" if sub else ""}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", color: str = TEXT, fill: float | None = None, tag_kind: str | None = None) -> str:
    bar = (f'<div class="bar"><span style="width:{max(0.0, min(1.0, fill)) * 100:.0f}%;background:{color}"></span></div>'
           if fill is not None else "")
    t = f'<div style="margin-top:8px">{tag(tag_kind)}</div>' if tag_kind else ""
    return (f'<div class="sd-card"><div class="glow" style="background:{color}"></div><div class="lbl">{esc(label)}</div>'
            f'<div class="val" style="color:{color}">{esc(value)}</div><div class="sub">{sub}</div>{bar}{t}</div>')


def kpi_row(cards: list[str]) -> None:
    cols = st.columns(len(cards))
    for c, html_ in zip(cols, cards):
        c.markdown(html_, unsafe_allow_html=True)


def note(text: str, color: str = CYAN, icon: str = "ℹ") -> None:
    st.markdown(f'<div class="sd-note" style="border-color:{color}55;background:{color}12">'
                f'<span style="color:{color};font-weight:700">{icon}</span><div>{text}</div></div>', unsafe_allow_html=True)


def empty_state(title: str, text: str, icon: str = "route") -> None:
    st.markdown(f'<div class="sd-empty">{ICONS[icon]}<h3>{esc(title)}</h3><p>{text}</p></div>', unsafe_allow_html=True)


def legend(items: list[tuple[str, str]]) -> None:
    st.markdown('<div class="sd-legend">' + "".join(f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c in items)
                + "</div>", unsafe_allow_html=True)


def steps(items: list[tuple[str, str, str]]) -> None:
    """Pipeline stepper: (icon key, title, detail)."""
    st.markdown('<div class="sd-steps">' + "".join(
        f'<div class="sd-step">{ICONS[i]}<div class="n">{k + 1:02d}</div><div class="t">{esc(t)}</div><div class="d">{esc(d)}</div></div>'
        for k, (i, t, d) in enumerate(items)) + "</div>", unsafe_allow_html=True)


def footer(text: str) -> None:
    st.markdown(f'<div class="sd-foot">{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------ icons (stroke, 24 px grid)
def _icon(paths: str) -> str:
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')


ICONS = {
    "check": _icon('<path d="M4 12l5 5L20 6"/>'),
    "clean": _icon('<path d="M4 20h16M7 16l9-9 3 3-9 9H7z"/>'),
    "grid": _icon('<path d="M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16"/>'),
    "gravity": _icon('<path d="M12 3v14M6 11l6 6 6-6M5 21h14"/>'),
    "motion": _icon('<path d="M3 12h3l2-6 4 12 3-9 2 3h4"/>'),
    "window": _icon('<path d="M3 6h7v12H3zM14 6h7v12h-7z"/>'),
    "model": _icon('<circle cx="6" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 6l8 5M8 18l8-5"/>'),
    "flag": _icon('<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>'),
    "route": _icon('<circle cx="6" cy="18" r="2.2"/><circle cx="18" cy="6" r="2.2"/><path d="M8 18h6a3 3 0 0 0 0-6h-4a3 3 0 0 1 0-6h6"/>'),
    "upload": _icon('<path d="M12 16V4M7 9l5-5 5 5M4 16v4h16v-4"/>'),
    "phone": _icon('<rect x="7" y="2.5" width="10" height="19" rx="2.5"/><path d="M11 18.5h2"/>'),
    "chart": _icon('<path d="M4 20V4M4 20h16M8 16l4-5 3 3 5-7"/>'),
}

# ------------------------------------------------------------------------------ illustrations (original, decorative)
HERO_SVG = f"""
<svg viewBox="0 0 560 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Illustration: car with a mounted phone sensing motion">
  <defs>
    <linearGradient id="hb" x1="0" x2="1"><stop offset="0" stop-color="{NORMAL}"/><stop offset="1" stop-color="{CYAN}"/></linearGradient>
    <linearGradient id="hf" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#16294A"/><stop offset="1" stop-color="#0B1528"/></linearGradient>
    <linearGradient id="road" x1="0" x2="1"><stop offset="0" stop-color="{CYAN}" stop-opacity="0"/><stop offset=".5" stop-color="{CYAN}" stop-opacity=".5"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></linearGradient>
    <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  </defs>
  <g opacity=".35" stroke="{BORDER}">{''.join(f'<path d="M0 {y}H560"/>' for y in range(20, 300, 28))}</g>
  <path d="M10 82 C70 82 80 50 120 52 S170 96 210 70 S260 24 300 58 S352 98 390 60 S446 40 470 66 S520 82 550 70" fill="none" stroke="{CYAN}" stroke-width="2" opacity=".75" filter="url(#glow)"/>
  <path d="M10 82 C70 82 80 50 120 52 S170 96 210 70" fill="none" stroke="{AGGRESSIVE}" stroke-width="2.4" filter="url(#glow)" opacity=".9" transform="translate(240 -4)"/>
  <g stroke="{FAINT}" stroke-width="2" stroke-linecap="round" opacity=".8"><path d="M18 180h46M8 200h70M26 220h40"/></g>
  <path d="M70 196 C70 176 84 168 106 164 L190 150 C222 126 262 108 312 104 C364 100 410 112 448 140 L500 152 C532 158 548 172 548 192 L548 202 C548 208 544 212 538 212 L510 212 A40 40 0 0 0 430 212 L218 212 A40 40 0 0 0 138 212 L82 212 C75 212 70 208 70 202 Z"
        fill="url(#hf)" stroke="url(#hb)" stroke-width="2.4" filter="url(#glow)"/>
  <path d="M206 152 C236 130 268 118 312 116 C352 114 388 124 418 144 Z" fill="#0A1A30" stroke="{CYAN}" stroke-opacity=".55" stroke-width="1.5"/>
  <path d="M314 116 L310 148" stroke="{CYAN}" stroke-opacity=".45" stroke-width="1.5"/>
  <path d="M500 166 h36" stroke="{AGGRESSIVE}" stroke-width="4" stroke-linecap="round" filter="url(#glow)"/>
  <path d="M76 176 h16" stroke="{ALERT}" stroke-width="4" stroke-linecap="round" opacity=".8"/>
  <g filter="url(#glow)"><circle cx="178" cy="212" r="30" fill="#0A1222" stroke="{CYAN}" stroke-width="2.5"/><circle cx="178" cy="212" r="11" fill="none" stroke="{NORMAL}" stroke-width="2"/>
  <circle cx="470" cy="212" r="30" fill="#0A1222" stroke="{CYAN}" stroke-width="2.5"/><circle cx="470" cy="212" r="11" fill="none" stroke="{NORMAL}" stroke-width="2"/></g>
  <path d="M30 246 H540" stroke="url(#road)" stroke-width="2"/>
  <g stroke="{CYAN}" stroke-width="3" stroke-linecap="round" opacity=".5">{''.join(f'<path d="M{x} 262h28"/>' for x in range(40, 540, 64))}</g>
  <rect x="354" y="120" width="16" height="26" rx="3" fill="#0B1528" stroke="{CYAN}" stroke-width="1.6"/>
  <circle cx="362" cy="133" r="3" fill="{CYAN}" filter="url(#glow)"/>
  <path d="M362 120 C362 96 380 80 404 72" fill="none" stroke="{CYAN}" stroke-dasharray="3 4" stroke-width="1.3" opacity=".8"/>
  <g transform="translate(404 26)">
    <rect width="124" height="58" rx="12" fill="#0B1528" stroke="{BORDER}"/>
    <text x="12" y="20" fill="{MUTED}" font-family="JetBrains Mono, monospace" font-size="9" letter-spacing="1.5">ACC · GYRO</text>
    <path d="M12 42 l10 -8 8 12 10 -16 8 10 10 -4 10 8 10 -12 10 10 10 -6 12 4" fill="none" stroke="{CYAN}" stroke-width="1.8"/>
  </g>
</svg>"""

PHONE_SVG = f"""
<svg viewBox="0 0 320 340" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Illustration: phone sensor axes">
  <defs>
    <filter id="pg" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <marker id="ax" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="context-stroke"/></marker>
    <linearGradient id="scr" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#10223F"/><stop offset="1" stop-color="#091426"/></linearGradient>
  </defs>
  <g transform="translate(160 170) skewY(-8)">
    <rect x="-58" y="-112" width="116" height="224" rx="18" fill="#0B1528" stroke="{CYAN}" stroke-width="2" filter="url(#pg)"/>
    <rect x="-50" y="-100" width="100" height="196" rx="10" fill="url(#scr)"/>
    <path d="M-38 10 l12 -10 10 16 12 -24 12 14 10 -6 12 10" fill="none" stroke="{CYAN}" stroke-width="2"/>
    <path d="M-38 50 l14 4 12 -8 12 6 12 -2 12 6 12 -4" fill="none" stroke="{NORMAL}" stroke-width="2"/>
    <rect x="-14" y="-106" width="28" height="5" rx="2.5" fill="{BORDER}"/>
  </g>
  <g stroke-width="3" fill="none" stroke-linecap="round" filter="url(#pg)">
    <path d="M160 170 H292" stroke="{CYAN}" marker-end="url(#ax)"/>
    <path d="M160 170 V28" stroke="{NORMAL}" marker-end="url(#ax)"/>
    <path d="M160 170 L84 238" stroke="{AGGRESSIVE}" marker-end="url(#ax)"/>
    <path d="M232 296 V328" stroke="{EXPERIMENTAL}" marker-end="url(#ax)" stroke-dasharray="5 4"/>
    <path d="M250 154 a16 16 0 1 1 0 32" stroke="{CYAN}" stroke-width="1.6" stroke-opacity=".7" marker-end="url(#ax)"/>
  </g>
  <g font-family="JetBrains Mono, monospace" font-size="13" font-weight="700">
    <text x="296" y="166" fill="{CYAN}">x</text><text x="168" y="30" fill="{NORMAL}">y</text>
    <text x="68" y="252" fill="{AGGRESSIVE}">z</text><text x="242" y="324" fill="{EXPERIMENTAL}">g</text>
    <text x="272" y="196" fill="{CYAN}" font-size="10" opacity=".8">ωx</text>
  </g>
</svg>"""

# Markdown would treat indented lines as code blocks: keep every SVG on one line.
HERO_SVG = " ".join(HERO_SVG.split())
PHONE_SVG = " ".join(PHONE_SVG.split())
LOGO_SVG = (f'<svg width="34" height="34" viewBox="0 0 34 34"><defs><linearGradient id="lg" x1="0" x2="1" y1="0" y2="1">'
            f'<stop offset="0" stop-color="{CYAN}"/><stop offset="1" stop-color="{NORMAL}"/></linearGradient></defs>'
            f'<rect width="34" height="34" rx="10" fill="url(#lg)"/><path d="M7 21 l5-6 4 4 5-9 6 11" fill="none" stroke="#04121C" '
            f'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
