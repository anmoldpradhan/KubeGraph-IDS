import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import random
import datetime
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils.constants   import RED, GREEN, ORANGE, PURPLE, TEAL, DARK_BG, CARD_BG, BORDER, TEXT
from utils.data_loader import load_graph_index, load_graph
from utils.classifier  import extract_features, train_classifier, predict

st.set_page_config(page_title="SOC Simulation", page_icon="🚨", layout="wide")

# ── Load shared state ──────────────────────────────────────────────────────
if "df" not in st.session_state:
    df = load_graph_index()
    X, y = extract_features(df)
    clf, clf_metrics = train_classifier(X, y)
    st.session_state.update(df=df, X=X, y=y, clf=clf, clf_metrics=clf_metrics)

df  = st.session_state["df"]
clf = st.session_state["clf"]

# ── Session state init ─────────────────────────────────────────────────────
defaults = {
    "sim_running":  False,
    "sim_step":     0,
    "sim_alerts":   [],          # list of dicts
    "sim_tp": 0, "sim_fp": 0,
    "sim_tn": 0, "sim_fn": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.title("🚨 SOC Live Simulation")
st.markdown(
    "Simulates a Security Operations Centre dashboard. "
    "The system cycles through graphs, runs inference, and populates an alert feed in real time."
)

# ── Control panel ───────────────────────────────────────────────────────────
ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1, 1, 1.2, 1, 2])
with ctrl1:
    start_btn = st.button("▶ Start", use_container_width=True,
                          type="primary" if not st.session_state["sim_running"] else "secondary")
with ctrl2:
    stop_btn  = st.button("⏹ Stop",  use_container_width=True)
with ctrl3:
    speed     = st.select_slider("Speed", options=[0.5, 1, 2, 3, 5], value=2,
                                 format_func=lambda v: f"{v}s / graph")
with ctrl4:
    thresh    = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
with ctrl5:
    reset_btn = st.button("🔄 Reset", use_container_width=True)

if start_btn: st.session_state["sim_running"] = True
if stop_btn:  st.session_state["sim_running"] = False
if reset_btn:
    for k, v in defaults.items():
        st.session_state[k] = v
    st.rerun()

running = st.session_state["sim_running"]

# ── Status indicator ────────────────────────────────────────────────────────
status_color = GREEN if running else "#45475a"
status_text  = "● LIVE" if running else "○ STOPPED"
st.markdown(
    f"<div style='text-align:center;font-size:1rem;color:{status_color};"
    f"font-weight:700;margin-bottom:8px'>{status_text}</div>",
    unsafe_allow_html=True,
)

st.markdown("---")

# ── If simulation is running, process one graph ─────────────────────────────
if running:
    all_files = df["pickle_path"].tolist()
    all_labels = df["label"].tolist()

    idx = st.session_state["sim_step"] % len(all_files)
    row = df.iloc[idx]

    try:
        G   = load_graph(row["pickle_path"])
        res = predict(clf, G, threshold=thresh)
    except Exception:
        res = {"prediction": 0, "label": "BENIGN", "attack_prob": 0.0, "confidence": 1.0}

    true_label = int(row["label"])
    correct    = res["prediction"] == true_label
    pred_label = res["prediction"]

    if   pred_label == 1 and true_label == 1: st.session_state["sim_tp"] += 1
    elif pred_label == 1 and true_label == 0: st.session_state["sim_fp"] += 1
    elif pred_label == 0 and true_label == 0: st.session_state["sim_tn"] += 1
    else:                                      st.session_state["sim_fn"] += 1

    alert = {
        "time":       datetime.datetime.now().strftime("%H:%M:%S"),
        "graph":      row["filename"][-20:],
        "prediction": res["label"],
        "prob":       f"{res['attack_prob']*100:.1f}%",
        "truth":      "Attack" if true_label == 1 else "Benign",
        "correct":    "✅" if correct else "❌",
    }
    st.session_state["sim_alerts"].insert(0, alert)
    if len(st.session_state["sim_alerts"]) > 100:
        st.session_state["sim_alerts"] = st.session_state["sim_alerts"][:100]

    st.session_state["sim_step"] += 1

# ── Statistics row ──────────────────────────────────────────────────────────
tp = st.session_state["sim_tp"]
fp = st.session_state["sim_fp"]
tn = st.session_state["sim_tn"]
fn = st.session_state["sim_fn"]
total = tp + fp + tn + fn

acc  = (tp + tn) / total if total else 0
prec = tp / (tp + fp)    if (tp + fp) else 0
rec  = tp / (tp + fn)    if (tp + fn) else 0
f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
for col, (lbl, val, col_clr) in zip(
    [m1, m2, m3, m4, m5, m6, m7],
    [
        ("Graphs Processed", total,      TEXT),
        ("True Positives",   tp,         GREEN),
        ("False Positives",  fp,         RED),
        ("True Negatives",   tn,         TEAL),
        ("False Negatives",  fn,         ORANGE),
        ("Live Precision",   f"{prec:.2f}", PURPLE),
        ("Live Recall",      f"{rec:.2f}",  GREEN),
    ],
):
    col.markdown(
        f"<div style='background:{CARD_BG};border:1px solid {BORDER};border-radius:6px;"
        f"padding:10px;text-align:center'>"
        f"<div style='font-size:1.4rem;font-weight:700;color:{col_clr}'>{val}</div>"
        f"<div style='font-size:0.75rem;color:#a6adc8'>{lbl}</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("---")

# ── Live gauge + detection timeline ────────────────────────────────────────
col_gauge, col_timeline = st.columns([1, 2])

with col_gauge:
    alerts = st.session_state["sim_alerts"]
    last_prob = float(alerts[0]["prob"].replace("%", "")) / 100 if alerts else 0.0
    last_pred = alerts[0]["prediction"] if alerts else "—"

    fig_g = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=last_prob * 100,
        delta={"reference": 50, "increasing": {"color": RED}, "decreasing": {"color": GREEN}},
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"Last: {last_pred}", "font": {"color": "#cdd6f4", "size": 14}},
        number={"suffix": "%", "font": {"color": "#cdd6f4"}},
        gauge={
            "axis":  {"range": [0, 100], "tickcolor": "#cdd6f4"},
            "bar":   {"color": RED if last_prob > thresh else GREEN},
            "bgcolor":    "#313244",
            "borderwidth": 2, "bordercolor": "#45475a",
            "steps": [
                {"range": [0,         thresh * 100], "color": "#1e1e2e"},
                {"range": [thresh*100, 100],          "color": "#2e1e2e"},
            ],
            "threshold": {"line": {"color": PURPLE, "width": 3},
                          "thickness": 0.75, "value": thresh * 100},
        },
    ))
    fig_g.update_layout(
        paper_bgcolor=DARK_BG, font=dict(color="#cdd6f4"),
        height=280, margin=dict(l=20, r=20, t=40, b=10),
    )
    st.plotly_chart(fig_g, use_container_width=True)

    # Live precision/recall bars
    st.markdown("**Session Metrics**")
    for metric, val, color in [
        ("Precision", prec, PURPLE),
        ("Recall",    rec,  GREEN),
        ("F1-Score",  f1,   TEAL),
        ("Accuracy",  acc,  ORANGE),
    ]:
        st.markdown(
            f"<div style='margin:4px 0'>"
            f"<div style='display:flex;justify-content:space-between;font-size:0.8rem'>"
            f"<span>{metric}</span><span style='color:{color}'>{val:.3f}</span></div>"
            f"<div style='background:#313244;border-radius:4px;height:6px'>"
            f"<div style='background:{color};width:{val*100:.0f}%;height:6px;border-radius:4px'></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

with col_timeline:
    st.markdown("**Detection Timeline (last 60 events)**")
    if alerts:
        # build timeline scatter plot
        timeline_data = alerts[:60][::-1]  # chronological order
        x_labels = [a["time"] for a in timeline_data]
        y_vals   = [float(a["prob"].replace("%","")) / 100 for a in timeline_data]
        colors   = [RED if a["prediction"] == "ATTACK" else GREEN for a in timeline_data]
        symbols  = ["circle" if a["correct"] == "✅" else "x" for a in timeline_data]
        hover    = [
            f"Graph: {a['graph']}<br>Pred: {a['prediction']}<br>"
            f"Prob: {a['prob']}<br>Truth: {a['truth']}<br>{a['correct']}"
            for a in timeline_data
        ]
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(
            x=list(range(len(timeline_data))), y=y_vals,
            mode="markers+lines",
            marker=dict(color=colors, size=9, symbol=symbols,
                        line=dict(width=1, color="#45475a")),
            hovertext=hover, hoverinfo="text",
            line=dict(color="#45475a", width=1),
            name="Detection",
        ))
        fig_t.add_hline(
            y=thresh, line=dict(color=PURPLE, dash="dash", width=1.5),
            annotation_text="Threshold", annotation_font_color=PURPLE,
        )
        fig_t.update_layout(
            paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
            font=dict(color=TEXT), height=280,
            xaxis_title="Event Index",
            yaxis_title="Attack Probability",
            yaxis=dict(range=[0, 1.05]),
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False,
        )
        st.plotly_chart(fig_t, use_container_width=True)
    else:
        st.info("Start the simulation to see live detections.")

# ── Alert feed table ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("**Alert Feed (latest 30)**")
if alerts:
    feed_df = pd.DataFrame(alerts[:30])
    feed_df.columns = ["Time", "Graph", "Prediction", "Prob", "Ground Truth", "Correct"]
    # colour rows in attack vs benign
    def row_style(row):
        if row["Prediction"] == "ATTACK" and row["Correct"] == "✅":
            return ["color: #f38ba8"] * len(row)
        elif row["Prediction"] == "ATTACK" and row["Correct"] == "❌":
            return ["color: #fab387"] * len(row)
        elif row["Prediction"] == "BENIGN" and row["Correct"] == "✅":
            return ["color: #a6e3a1"] * len(row)
        return [""] * len(row)
    st.dataframe(feed_df.style.apply(row_style, axis=1),
                 use_container_width=True, hide_index=True, height=340)
else:
    st.info("No alerts yet. Press **▶ Start** to begin.")

# ── Auto-advance ─────────────────────────────────────────────────────────────
if running:
    time.sleep(speed)
    st.rerun()
