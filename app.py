"""
Streamlit dashboard for the stock trading RL agent.

Run with:  streamlit run app.py
"""
import json
import os
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from data_fetcher import fetch_data
from evaluate_agent import compute_metrics
from stock_env import StockTradingEnv
from train_agent import TEST_START, train_agent

st.set_page_config(page_title="RL Trading Agent",
                   page_icon=":material/monitoring:", layout="wide")

# --- Palette -----------------------------------------------------------------
# Single palette, not a light/dark pair: .streamlit/config.toml pins theme.base
# to "dark" because Streamlit config has no per-mode scoping, and half-committing
# would mean giving up the color tokens. These values mirror that file.
#
# Two deliberate choices in here:
#   - Agent is the amber accent, Buy & Hold a muted grey. The benchmark is
#     context, not a rival series, so it is subordinate by design rather than a
#     second saturated color competing for the eye.
#   - Buy/sell markers carry status color AND distinct triangle symbols, so the
#     signal survives colorblindness and grayscale printing.
PALETTE = {
    "surface": "#141210", "panel": "#1c1917",
    "grid": "#221f1c", "axis": "#2b2724",
    "primary": "#f2efe9", "secondary": "#a8a29a", "muted": "#6f6a62",
    "agent": "#e8b34a", "hold": "#8a847b", "position": "#4cc9d9",
    "buy": "#4ade80", "sell": "#f87171",
}

UI_FONT = "Inter, system-ui, -apple-system, sans-serif"
MONO_FONT = "JetBrains Mono, ui-monospace, monospace"


def palette():
    """The app is single-theme; kept as a function so call sites stay unchanged."""
    return PALETTE


def style_axes(fig, p, height=380, legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=38, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=UI_FONT, color=p["secondary"], size=12),
        title=dict(font=dict(family=UI_FONT, size=12, color=p["muted"]),
                   x=0, xanchor="left", y=0.97, yanchor="top"),
        hovermode="x unified",
        # Motion that is actually useful: Plotly tweens between states instead of
        # snapping, so a rerun that changes the data reads as the same chart
        # moving rather than a different chart appearing.
        transition=dict(duration=320, easing="cubic-in-out"),
        hoverlabel=dict(bgcolor=p["panel"], bordercolor=p["axis"],
                        font=dict(family=MONO_FONT, size=11, color=p["primary"])),
        showlegend=legend,
        # Title sits top-left, legend top-RIGHT. Both were anchored left, which
        # stacked the legend on top of the title text.
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, bgcolor="rgba(0,0,0,0)",
                    font=dict(family=UI_FONT, size=11)),
    )
    axis = dict(gridcolor=p["grid"], linecolor=p["axis"], zeroline=False,
                tickfont=dict(color=p["muted"], size=11, family=MONO_FONT))
    # Spike line follows the cursor down the plot - ties the hover readout to a
    # position on the x-axis instead of leaving it floating.
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1,
                     spikedash="dot", spikecolor=p["axis"], **axis)
    fig.update_yaxes(**axis)
    return fig


# --- Data / model helpers ----------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(ticker, start, end):
    return fetch_data(ticker, start=start, end=end)


def list_models(save_path="models"):
    """Final checkpoints plus the best-on-validation ones EvalCallback writes."""
    if not os.path.isdir(save_path):
        return []
    found = []
    for entry in os.listdir(save_path):
        full = os.path.join(save_path, entry)
        if entry.endswith(".zip"):
            found.append(full[:-4])
        elif os.path.isdir(full) and os.path.exists(os.path.join(full, "best_model.zip")):
            found.append(os.path.join(full, "best_model"))
    return sorted(found)


def m_is_final(model_path):
    """True for the end-of-training checkpoint, False for the best-on-validation one."""
    return os.path.basename(model_path) != "best_model"


def model_ticker(model_path):
    """Which ticker a checkpoint was trained on: metadata first, filename second."""
    meta_path = f"{model_path}_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f).get("ticker")
    name = os.path.basename(model_path)
    if name == "best_model":
        name = os.path.basename(os.path.dirname(model_path))
    parts = name.split("_")
    return parts[1] if len(parts) > 1 and parts[0] == "ppo" else None


def run_episode(model, data):
    """Roll a trained policy through the data deterministically."""
    env = StockTradingEnv(data)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, truncated, _ = env.step(action)
        if truncated:
            break
    return env, compute_metrics(env.history, env.initial_balance)


def buy_hold_curve(history, initial_balance):
    """Same capital, bought at the first close and held."""
    prices = np.array([h["price"] for h in history], dtype=float)
    return initial_balance * prices / prices[0]


class ProgressCallback(BaseCallback):
    """
    Streams training state into the page from inside PPO's loop.

    SB3 calls _on_step() once per environment step, so anything done here runs
    100k+ times - the bar and chart refresh on strides rather than every call.
    """

    def __init__(self, total_timesteps, bar, label, chart):
        super().__init__()
        self.total = total_timesteps
        self.bar = bar
        self.label = label
        self.chart = chart
        self.curve = []
        self.start = time.time()

    def _on_step(self):
        done = self.num_timesteps >= self.total

        if self.n_calls % 512 == 0 or done:
            # PPO rounds the last rollout up to a multiple of n_steps, so
            # num_timesteps can overshoot the request - clamp what we display.
            shown = min(self.num_timesteps, self.total)
            frac = shown / self.total
            elapsed = time.time() - self.start
            fps = self.num_timesteps / elapsed if elapsed > 0 else 0
            eta = max(self.total - self.num_timesteps, 0) / fps if fps > 0 else 0
            self.bar.progress(frac)
            self.label.caption(
                f"{shown:,} / {self.total:,} timesteps · "
                f"{fps:,.0f} steps/s · {eta:,.0f}s remaining"
            )

        # ep_info_buffer holds the last 100 finished episodes; plotting its mean
        # gives the live learning curve.
        if (self.n_calls % 2048 == 0 or done) and self.model.ep_info_buffer:
            self.curve.append({
                "timesteps": self.num_timesteps,
                "mean episode reward": float(
                    np.mean([e["r"] for e in self.model.ep_info_buffer])),
            })
            if len(self.curve) > 1:
                self.chart.line_chart(
                    pd.DataFrame(self.curve).set_index("timesteps"),
                    height=240)
        return True


# --- Sidebar -----------------------------------------------------------------
st.sidebar.title("Configuration")
ticker = st.sidebar.text_input("Ticker", value="LMT").upper().strip()

st.sidebar.subheader("Date ranges")
train_start = st.sidebar.date_input("Train start", pd.to_datetime("2018-01-01"))
train_end = st.sidebar.date_input("Train end", pd.to_datetime("2023-12-31"))
test_start = st.sidebar.date_input("Test start", pd.to_datetime(TEST_START))
test_end = st.sidebar.date_input("Test end", pd.to_datetime("2025-12-31"))

if str(test_start) <= str(train_end):
    st.sidebar.error(
        f"Test start ({test_start}) is inside the training window "
        f"(ends {train_end}). Results would be in-sample."
    )
else:
    st.sidebar.caption(
        f"Train through {train_end}, test from {test_start}. Move either date — "
        f"the only rule is that they cannot overlap."
    )

st.sidebar.subheader("PPO hyperparameters")
timesteps = st.sidebar.select_slider(
    "Total timesteps", options=[10_000, 25_000, 50_000, 100_000, 200_000, 500_000],
    value=100_000,
)
learning_rate = st.sidebar.select_slider(
    "Learning rate", options=[1e-5, 5e-5, 1e-4, 3e-4, 1e-3], value=1e-4,
    format_func=lambda x: f"{x:.0e}",
)

# --- Chrome ------------------------------------------------------------------
# NOTE ON FRAGILITY: everything below targets Streamlit's internal DOM via
# data-testid attributes. Those are more stable than class names but are still
# not a public API - expect this block, and only this block, to need attention
# after a Streamlit major upgrade. It is isolated here for exactly that reason.
# Nothing in the app's behaviour depends on it; worst case the app looks plain.
st.markdown("""
<style>
  /* Layout ---------------------------------------------------------------- */
  .block-container { padding-top: 1.4rem; padding-bottom: 5rem; max-width: 1320px; }

  /* "Deploy" is Streamlit Cloud upsell, not part of this artifact. The overflow
     menu is left alone - it holds rerun/settings, which are genuinely useful. */
  [data-testid="stAppDeployButton"] { display: none; }

  /* Typography ------------------------------------------------------------ */
  /* Display serifs are drawn for size. At heading scale the default tracking
     is too loose, so it is pulled in - this is the difference between "a serif
     font is applied" and "the type is set". */
  h1, h2, h3 { letter-spacing: -0.02em; }
  h1 { line-height: 1.02; }

  /* Figures are mono and tabular everywhere, so digits align in columns and
     never jitter in width as values animate. */
  [data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.75rem; font-weight: 500; letter-spacing: -0.03em;
  }
  [data-testid="stMetricLabel"] p {
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.09em;
    font-weight: 500; color: #8a847b;
  }
  [data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 0.75rem;
  }

  /* Stat tiles ------------------------------------------------------------ */
  [data-testid="stMetric"] {
    padding: 0.9rem 1rem; background: #1a1715;
    transition: border-color .25s ease, transform .25s ease;
  }
  [data-testid="stMetric"]:hover { border-color: #4a4238; transform: translateY(-2px); }

  /* Tabs ------------------------------------------------------------------ */
  .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid #2b2724; }
  .stTabs [data-baseweb="tab"] {
    font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em;
    font-weight: 500; padding: 0.55rem 0.95rem; transition: color .2s ease;
  }
  .stTabs [data-baseweb="tab-highlight"] { background-color: #e8b34a; height: 2px; }

  /* Bordered containers --------------------------------------------------- */
  [data-testid="stVerticalBlockBorderWrapper"] { transition: border-color .3s ease; }

  /* Sidebar --------------------------------------------------------------- */
  [data-testid="stSidebar"] h1 { font-size: 1.15rem; }
  [data-testid="stSidebar"] h3 {
    font-family: 'Inter', sans-serif; font-size: 0.7rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.1em; color: #8a847b;
    margin-top: 1.4rem;
  }

  /* Buttons --------------------------------------------------------------- */
  .stButton button {
    font-weight: 500; letter-spacing: 0.01em;
    transition: transform .15s ease, filter .15s ease;
  }
  .stButton button:hover { transform: translateY(-1px); filter: brightness(1.08); }
  .stButton button:active { transform: translateY(0); }

  /* Entrance -------------------------------------------------------------- */
  /* Charts and tiles rise in on mount. Kept short (<450ms) and applied only to
     result blocks: Streamlit re-runs the whole script on every widget change,
     so anything animated here replays on each interaction. Long or bouncy
     easing would turn that into a flicker. */
  @keyframes riseIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
  [data-testid="stPlotlyChart"], [data-testid="stMetric"] {
    animation: riseIn .42s cubic-bezier(.22,.61,.36,1) both;
  }
  /* Stagger across the metric row so the four tiles resolve left to right. */
  [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] { animation-delay: .00s; }
  [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { animation-delay: .06s; }
  [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { animation-delay: .12s; }
  [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] { animation-delay: .18s; }

  /* Motion is decoration here, so it is the first thing to go when the OS asks
     for less of it. */
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: .001ms !important; animation-iteration-count: 1 !important;
      transition-duration: .001ms !important;
    }
  }
</style>
""", unsafe_allow_html=True)


def animated_header(symbol):
    """
    Canvas banner: a synthetic price line scrolling continuously under the title.

    Why an idle loop rather than a one-shot draw-in: Streamlit re-runs top to
    bottom on every interaction, which re-mounts this iframe and restarts
    whatever it is doing. A loop with no beginning looks identical at any point
    in its cycle, so a re-mount is invisible. A one-shot entrance animation
    would visibly restart every time a slider moved.

    The iframe does not inherit the parent page's fonts, so the two faces used
    here are re-declared against the same static/ files the theme serves.
    """
    html = """
<style>
  @font-face { font-family:'Instrument Serif'; src:url('/app/static/fonts/instrument-serif-400.woff2') format('woff2'); font-weight:400; }
  @font-face { font-family:'Inter'; src:url('/app/static/fonts/inter-var.woff2') format('woff2'); font-weight:100 900; }
  html,body { margin:0; padding:0; background:#141210; overflow:hidden; }
  #wrap { position:relative; height:230px; width:100%; }
  canvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
  /* Fades the plot into the page edges so the canvas reads as part of the
     background rather than as a boxed-in widget. */
  /* The left stop runs out past the title's right edge (~45% at this size) so
     the line emerges from behind the type instead of crossing through it. */
  #veil { position:absolute; inset:0;
          background:linear-gradient(90deg,#141210 0%,#141210 26%,rgba(20,18,16,0) 52%,rgba(20,18,16,0) 82%,#141210 100%),
                     linear-gradient(180deg,rgba(20,18,16,.55) 0%,rgba(20,18,16,0) 45%); }
  #copy { position:absolute; left:0; bottom:26px; }
  .eyebrow { font-family:'Inter',sans-serif; font-size:.68rem; font-weight:500;
             text-transform:uppercase; letter-spacing:.16em; color:#e8b34a;
             display:flex; align-items:center; gap:.5rem; margin-bottom:.55rem; }
  .dot { width:5px; height:5px; border-radius:50%; background:#e8b34a;
         animation:pulse 2.4s ease-in-out infinite; }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1);} 50%{opacity:.35;transform:scale(.8);} }
  h1 { font-family:'Instrument Serif',Georgia,serif; font-weight:400;
       font-size:3.15rem; line-height:1.0; letter-spacing:-.025em;
       color:#f2efe9; margin:0; }
  h1 em { font-style:italic; color:#e8b34a; }
  @media (prefers-reduced-motion: reduce) { .dot { animation:none; } }
</style>
<div id="wrap"><canvas id="c"></canvas><div id="veil"></div>
  <div id="copy">
    <div class="eyebrow"><span class="dot"></span>PPO · __SYMBOL__ · out-of-sample</div>
    <h1>Reinforcement learning<br>trading <em>agent</em></h1>
  </div>
</div>
<script>
const cv=document.getElementById('c'), ctx=cv.getContext('2d');
let W=0,H=0,pts=[],off=0;
const STEP=7, AMP=26;

function size(){
  const r=window.devicePixelRatio||1;
  W=cv.clientWidth; H=cv.clientHeight;
  cv.width=W*r; cv.height=H*r; ctx.setTransform(r,0,0,r,0,0);
  const need=Math.ceil(W/STEP)+3;
  while(pts.length<need) pts.push(next());
}
// Random walk with mild mean reversion, so the line wanders without drifting
// off the canvas and never needs clamping.
let v=0;
function next(){
  const last=pts.length?pts[pts.length-1]:0;
  v=v*0.86+(Math.random()-0.5)*2.4;
  return last*0.97+v;
}
function draw(){
  ctx.clearRect(0,0,W,H);
  const mid=H*0.56;
  // Scrolling vertical rules, spaced well apart - texture, not a grid to read.
  ctx.strokeStyle='#221f1c'; ctx.lineWidth=1;
  for(let x=-(off%84); x<W; x+=84){
    ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke();
  }
  const y=i=>mid-Math.max(-AMP*2,Math.min(AMP*2,pts[i]))*(AMP/18);
  // Area fill first, line over it.
  const g=ctx.createLinearGradient(0,mid-60,0,H);
  g.addColorStop(0,'rgba(232,179,74,.20)'); g.addColorStop(1,'rgba(232,179,74,0)');
  ctx.beginPath(); ctx.moveTo(-STEP,H);
  for(let i=0;i<pts.length;i++) ctx.lineTo(i*STEP-(off%STEP),y(i));
  ctx.lineTo(W+STEP,H); ctx.closePath(); ctx.fillStyle=g; ctx.fill();

  ctx.beginPath();
  for(let i=0;i<pts.length;i++){
    const px=i*STEP-(off%STEP);
    i?ctx.lineTo(px,y(i)):ctx.moveTo(px,y(i));
  }
  ctx.strokeStyle='#e8b34a'; ctx.lineWidth=1.6;
  ctx.lineJoin='round'; ctx.lineCap='round'; ctx.stroke();
}
function frame(){
  draw();
  off+=0.45;
  if(off>=STEP){ off-=STEP; pts.shift(); pts.push(next()); }
  requestAnimationFrame(frame);
}
// Honour the OS setting: draw a single static frame instead of looping.
const still=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
window.addEventListener('resize',function(){ size(); if(still) draw(); });
size();
still ? draw() : requestAnimationFrame(frame);
</script>
"""
    components.html(html.replace("__SYMBOL__", symbol or "—"), height=230, scrolling=False)


animated_header(ticker)
st.caption(
    f"PPO agent trained on **{ticker}** price history, benchmarked against buy & hold "
    f"on data it has never seen."
)

tab_train, tab_eval, tab_data = st.tabs(["Train", "Evaluate", "Data"])

# --- Train tab ---------------------------------------------------------------
with tab_train:
    st.subheader("Train a new agent")
    st.caption(
        f"The agent only sees data up to **{train_end}**. Everything from "
        f"**{test_start}** onward is held back for out-of-sample evaluation."
    )

    if st.button("Start training", type="primary"):
        bar = st.progress(0.0)
        label = st.empty()
        st.caption("Live learning curve — mean reward over the last 100 episodes")
        chart = st.empty()
        try:
            progress = ProgressCallback(int(timesteps), bar, label, chart)
            model, model_path = train_agent(
                ticker=ticker,
                start_date=str(train_start),
                end_date=str(train_end),
                total_timesteps=int(timesteps),
                learning_rate=float(learning_rate),
                extra_callbacks=[progress],
                test_start=str(test_start),
            )
            bar.progress(1.0)
            st.success(f"Training complete — saved to `{model_path}`")
            st.session_state["last_model"] = model_path
            st.session_state["last_curve"] = progress.curve
        except ValueError as e:
            bar.empty()
            label.empty()
            st.error(str(e))
        except Exception as e:
            bar.empty()
            label.empty()
            st.error(f"Training failed: {e}")

    st.divider()
    st.subheader("Saved models")
    models = list_models()
    if not models:
        st.info("No trained models yet.")
    else:
        rows = []
        for m in models:
            meta_path = f"{m}_meta.json"
            meta = {}
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
            rows.append({
                "Model": os.path.relpath(m, "models"),
                "Ticker": model_ticker(m) or "—",
                "Trained on": (f"{meta['train_start']} → {meta['train_end']}"
                               if meta else "unknown"),
                "Timesteps": f"{meta['total_timesteps']:,}" if meta else "—",
            })
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

# --- Evaluate tab ------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluate on unseen data")
    models = list_models()
    if not models:
        st.info("Train a model first.")
    else:
        # Default to a model trained on the ticker being evaluated, preferring the
        # final checkpoint over the best-on-validation one. "Best" is chosen on the
        # validation split, which in a flat or falling window rewards holding cash -
        # it is frequently a do-nothing policy, and a poor first impression.
        default_idx = 0
        if st.session_state.get("last_model") in models:
            default_idx = models.index(st.session_state["last_model"])
        else:
            matching = [i for i, m in enumerate(models) if model_ticker(m) == ticker]
            finals = [i for i in matching if m_is_final(models[i])]
            if finals:
                default_idx = finals[0]
            elif matching:
                default_idx = matching[0]

        def _label(m):
            owner = model_ticker(m)
            name = os.path.relpath(m, "models")
            return f"{name}  ({owner})" if owner else name

        chosen = st.selectbox("Model", models, index=default_idx, format_func=_label)
        st.caption(
            "`_final` is the end-of-training policy. `best_model` is whichever "
            "checkpoint scored highest on the validation split — often a do-nothing "
            "policy, since holding cash wins in a flat or falling window."
        )

        owner = model_ticker(chosen)
        if owner and owner != ticker:
            st.warning(
                f"This model was trained on **{owner}**, but you are evaluating on "
                f"**{ticker}**. Features are scale-free so it will run, but the result "
                f"measures transfer to a different symbol, not this model's own skill."
            )

        meta_path = f"{chosen}_meta.json"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            if str(test_start) <= meta["train_end"]:
                st.warning(
                    f"This model trained through **{meta['train_end']}**, but you are "
                    f"evaluating from **{test_start}**. The overlap makes these numbers "
                    f"in-sample and optimistic."
                )
        else:
            st.info("No training metadata for this model — leakage can't be verified.")

        if st.button("Run evaluation", type="primary"):
            with st.spinner("Running policy…"):
                data = load_data(ticker, str(test_start), str(test_end))
                model = PPO.load(chosen)
                env, metrics = run_episode(model, data)
            st.session_state["eval"] = {
                "history": env.history,
                "metrics": metrics,
                "initial": env.initial_balance,
            }

    if "eval" in st.session_state:
        p = palette()
        hist = st.session_state["eval"]["history"]
        metrics = st.session_state["eval"]["metrics"]
        initial = st.session_state["eval"]["initial"]

        hdf = pd.DataFrame(hist)
        hdf["date"] = pd.to_datetime(hdf["date"])
        hold = buy_hold_curve(hist, initial)
        hold_roi = (hold[-1] - initial) / initial * 100

        # Verdict line — the one sentence a reader actually wants, stated before
        # the charts rather than left to be inferred from them.
        beat = metrics["roi"] - hold_roi
        st.markdown(
            f"### {ticker} · {hdf['date'].min():%b %Y} – {hdf['date'].max():%b %Y}\n"
            f"The agent returned **{metrics['roi']:.2f}%** against "
            f"**{hold_roi:.2f}%** for buy & hold — "
            + (f"an edge of **{beat:.2f}%**." if beat >= 0
               else f"**{abs(beat):.2f}%** behind.")
        )
        if metrics["trade_count"] <= 5:
            st.caption(
                f"Only {metrics['trade_count']} executed "
                f"{'trade' if metrics['trade_count'] == 1 else 'trades'} in "
                f"{metrics['steps']:,} steps — the policy is close to buy & hold, "
                f"so this margin is entry timing rather than strategy."
            )

        # Stat tiles: the headline numbers are single values, so they are figures,
        # not charts. Delta on ROI compares against the buy & hold baseline; the
        # sparkline gives each figure its shape without needing a second chart.
        c1, c2, c3, c4 = st.columns(4)
        # No chart_data on this tile: Streamlit colors the built-in sparkline from
        # the delta's sign, so a losing run painted a saturated red trace that
        # fought the palette AND made this tile taller than the other three,
        # breaking the row. The equity curve directly below shows the same series
        # properly, so the tile is just the figure.
        c1.metric("Agent ROI", f"{metrics['roi']:.2f}%",
                  f"{beat:+.2f}% vs Buy & Hold", border=True)
        c2.metric("Sharpe (annualized)", f"{metrics['sharpe']:.2f}", border=True,
                  help="Return per unit of volatility, annualized. Above 1 is strong.")
        c3.metric("Max drawdown", f"{metrics['max_drawdown']:.2f}%", border=True,
                  help="Worst peak-to-trough fall in portfolio value.")
        c4.metric("Trades executed", f"{metrics['trade_count']:,}",
                  f"{metrics['buys']} buys / {metrics['sells']} sells",
                  delta_color="off", border=True,
                  help="Steps where shares actually changed hands.")

        # Equity curve — two strategies on ONE dollar axis, never a second y-scale.
        fig = go.Figure()
        # Baseline is drawn first and thinner, so the agent reads as the subject
        # and buy & hold as the reference it is measured against.
        fig.add_trace(go.Scatter(
            x=hdf["date"], y=hold, name="Buy & Hold",
            line=dict(color=p["hold"], width=1.5, dash="dot"),
            hovertemplate="Buy & Hold $%{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=hdf["date"], y=hdf["net_worth"], name="Agent",
            # Linear, never spline: this is a real portfolio value at each step
            # and a smoothed curve would draw values that never happened.
            line=dict(color=p["agent"], width=2.4),
            hovertemplate="Agent $%{y:,.0f}<extra></extra>"))
        fig.add_hline(y=initial, line=dict(color=p["axis"], width=1, dash="dot"))
        fig.update_layout(title="Portfolio value")
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        with st.container(border=True):
            st.plotly_chart(style_axes(fig, p, 400))
            st.caption(f"Dotted line marks the ${initial:,.0f} starting capital.")

        # Price with trade markers. Shape (▲/▼) carries buy/sell as well as color.
        # Keyed off shares_traded so the chart shows fills, not unfilled intents.
        buys = hdf[hdf["shares_traded"] > 0]
        sells = hdf[hdf["shares_traded"] < 0]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=hdf["date"], y=hdf["price"], name=f"{ticker} close",
            line=dict(color=p["muted"], width=2),
            hovertemplate="$%{y:,.2f}<extra></extra>"))
        if not buys.empty:
            fig2.add_trace(go.Scatter(
                x=buys["date"], y=buys["price"], name="Buy", mode="markers",
                marker=dict(symbol="triangle-up", size=9, color=p["buy"],
                            line=dict(color=p["surface"], width=1)),
                hovertemplate="Buy @ $%{y:,.2f}<extra></extra>"))
        if not sells.empty:
            fig2.add_trace(go.Scatter(
                x=sells["date"], y=sells["price"], name="Sell", mode="markers",
                marker=dict(symbol="triangle-down", size=9, color=p["sell"],
                            line=dict(color=p["surface"], width=1)),
                hovertemplate="Sell @ $%{y:,.2f}<extra></extra>"))
        fig2.update_layout(title="Price and trading actions")
        fig2.update_yaxes(tickprefix="$", tickformat=",.2f")
        with st.container(border=True):
            st.plotly_chart(style_axes(fig2, p, 340))
            st.caption("Markers show executed fills, not requested actions.")

        # Single series — the title names it, so no legend box.
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=hdf["date"], y=hdf["shares_held"], mode="lines",
            line=dict(color=p["position"], width=2), fill="tozeroy",
            fillcolor="rgba(76,201,217,0.10)",
            hovertemplate="%{y:.0f} shares<extra></extra>"))
        fig3.update_layout(title="Shares held")
        # A near-constant position otherwise pins the line to the very top edge of
        # the plot, where it reads as a border rather than as data.
        _peak = float(hdf["shares_held"].max() or 1)
        fig3.update_yaxes(range=[0, _peak * 1.25])
        with st.container(border=True):
            st.plotly_chart(style_axes(fig3, p, 260, legend=False))

        with st.expander("Table view"):
            st.dataframe(hdf, width='stretch', hide_index=True)
            st.download_button(
                "Download CSV", hdf.to_csv(index=False),
                file_name=f"{ticker}_evaluation.csv", mime="text/csv")

# --- Data tab ----------------------------------------------------------------
with tab_data:
    st.subheader("Market data and indicators")
    if st.button("Load data", type="primary"):
        st.session_state["data"] = load_data(ticker, str(train_start), str(test_end))

    if "data" in st.session_state:
        p = palette()
        df = st.session_state["data"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close",
                                 line=dict(color=p["agent"], width=2)))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA_20"], name="SMA 20",
                                 line=dict(color=p["hold"], width=2)))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA_50"], name="SMA 50",
                                 line=dict(color=p["position"], width=2)))
        # Shade the reserved test window so the split is visible, not just stated.
        fig.add_vrect(x0=str(test_start), x1=str(test_end),
                      fillcolor=p["muted"], opacity=0.08, line_width=0,
                      annotation_text="held out", annotation_position="top left",
                      annotation_font_color=p["muted"])
        fig.update_layout(title=f"{ticker} close and moving averages")
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(style_axes(fig, p, 400))

        st.caption(f"{len(df):,} trading days · "
                   f"{df['Date'].min().date()} → {df['Date'].max().date()}")
        st.dataframe(df.tail(200), width='stretch', hide_index=True)
