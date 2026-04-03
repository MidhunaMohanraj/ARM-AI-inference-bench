"""
app.py — ARM CPU vs GPU AI Inference Dashboard
Visualizes Ampere Computing's key value proposition:
better tokens/watt, lower cost/token, linear core scaling
"""

import sys
import json
import random
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from benchmark import (
    HARDWARE_PROFILES, MODEL_PROFILES, QUANT_CONFIG,
    simulate_inference, run_full_benchmark, BenchmarkResult,
)
from dataclasses import asdict

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ARM vs GPU AI Inference Benchmarker",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #07090f; }
  .hero {
    background: linear-gradient(135deg,#07090f 0%,#0a0e1a 50%,#0a0e0a 100%);
    border:1px solid #1a2030; border-radius:16px;
    padding:32px 40px; text-align:center; margin-bottom:24px;
  }
  .hero h1 { font-size:38px; font-weight:700; color:#fff; margin:0 0 6px; }
  .hero p  { color:#64748b; font-size:14px; margin:0; }
  .stat-card {
    background:#0a0d18; border:1px solid #1a2030;
    border-radius:10px; padding:16px; text-align:center;
  }
  .stat-val   { font-size:24px; font-weight:700; font-family:'JetBrains Mono',monospace; }
  .stat-label { font-size:10px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; margin-top:3px; }
  .ampere-highlight {
    background:#051a05; border:1px solid #166534; border-left:4px solid #22c55e;
    border-radius:0 10px 10px 0; padding:14px 18px;
    font-size:13px; color:#86efac; margin:8px 0; line-height:1.7;
  }
  .hw-chip {
    display:inline-block; padding:4px 12px; border-radius:20px;
    font-size:11px; font-weight:700; margin:2px;
  }
  div.stButton > button {
    background:linear-gradient(135deg,#065f46,#059669);
    color:white; font-weight:700; border:none; border-radius:10px;
    padding:12px 28px; font-size:15px; width:100%;
  }
  div.stButton > button:hover { opacity:0.85; }
</style>
""", unsafe_allow_html=True)

# ── Color map ──────────────────────────────────────────────────────────────────
CAT_COLORS = {
    "Ampere ARM": "#22c55e",
    "NVIDIA GPU": "#60a5fa",
    "x86 CPU":    "#f59e0b",
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Benchmark Config")
    st.markdown("---")

    st.markdown("### 🤖 Model")
    model_id  = st.selectbox("Model", list(MODEL_PROFILES.keys()),
                              format_func=lambda x: MODEL_PROFILES[x]["name"], index=2)

    st.markdown("### 🖥️ Hardware")
    hw_options = {k: v["name"] for k, v in HARDWARE_PROFILES.items()}
    selected_hw = st.multiselect(
        "Select hardware to compare",
        list(hw_options.keys()),
        default=list(hw_options.keys()),
        format_func=lambda x: hw_options[x],
    )

    st.markdown("### 🔢 Quantization")
    quants = st.multiselect(
        "Quantization levels",
        list(QUANT_CONFIG.keys()),
        default=["fp16", "int8", "int4"],
        format_func=lambda x: QUANT_CONFIG[x]["label"],
    )

    st.markdown("### ⚙️ Workload")
    concurrent_users = st.select_slider(
        "Concurrent inference sessions",
        options=[1, 5, 10, 25, 50, 100, 200],
        value=10,
        help="Ampere CPUs scale better with many small concurrent requests",
    )
    batch_size = st.slider("Batch size", 1, 64, 8)

    run_clicked = st.button("⚡ Run Benchmark")

# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>⚡ ARM CPU vs GPU — AI Inference Efficiency</h1>
  <p>Ampere AmpereOne · NVIDIA A100/H100 · x86 Xeon/EPYC — tokens/watt · cost/token · CO₂/token · scalability</p>
</div>
""", unsafe_allow_html=True)

# ── Key insight banner ─────────────────────────────────────────────────────────
st.markdown("""
<div class="ampere-highlight">
  💡 <b>Ampere's value proposition:</b> ARM CPUs deliver <b>3-5x better tokens/watt</b> and
  <b>2-4x lower cost per inference session</b> vs NVIDIA GPUs for latency-tolerant LLM workloads —
  especially at high concurrency with quantized models. AmpereOne M (192 cores + BF16 + DDR5)
  is purpose-built for dense LLM serving.
</div>
""", unsafe_allow_html=True)

if run_clicked or True:  # auto-run on load
    if not selected_hw or not quants:
        st.warning("Select at least one hardware and quantization level.")
        st.stop()

    with st.spinner("Running benchmark simulation..."):
        results = run_full_benchmark(
            hardware_ids=selected_hw,
            model_id=model_id,
            quantizations=quants,
            batch_sizes=[batch_size],
            concurrent_users_list=[concurrent_users],
        )

    df = pd.DataFrame([asdict(r) for r in results])
    model_name = MODEL_PROFILES[model_id]["name"]

    # ── Top metrics ────────────────────────────────────────────────────────────
    best_tpw    = df.loc[df["tokens_per_watt"].idxmax()]
    cheapest    = df.loc[df["cost_per_1m_tokens"].idxmin()]
    fastest     = df.loc[df["tokens_per_sec"].idxmax()]
    greenest    = df.loc[df["co2_per_1m_tokens"].idxmin()]

    c1,c2,c3,c4 = st.columns(4)
    kpi_data = [
        (f"{best_tpw['tokens_per_watt']:.2f}", "Best Tokens/Watt",    best_tpw['hardware_name'].split()[0], "#22c55e"),
        (f"${cheapest['cost_per_1m_tokens']:.3f}", "Min $/1M Tokens", cheapest['hardware_name'].split()[0], "#f59e0b"),
        (f"{fastest['tokens_per_sec']:.0f}",  "Peak Tokens/Sec",     fastest['hardware_name'].split()[0],  "#60a5fa"),
        (f"{greenest['co2_per_1m_tokens']:.0f}g", "Min CO₂/1M Tok",  greenest['hardware_name'].split()[0], "#a78bfa"),
    ]
    for col, (val, label, hw_name, color) in zip([c1,c2,c3,c4], kpi_data):
        with col:
            st.markdown(f'<div class="stat-card"><div class="stat-val" style="color:{color};">{val}</div><div class="stat-label">{label}</div><div style="font-size:10px;color:#334155;margin-top:2px;">{hw_name}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "⚡ Efficiency (tokens/watt)", "💸 Cost Analysis", "🌿 Sustainability",
        "📈 Scalability", "📊 Full Comparison"
    ])

    def hw_color(row):
        return CAT_COLORS.get(row["hardware_category"], "#94a3b8")

    # Group by hardware + quant for cleaner charts
    agg = df.groupby(["hardware_name","hardware_category","quantization"]).agg({
        "tokens_per_sec": "mean",
        "tokens_per_watt": "mean",
        "cost_per_1m_tokens": "mean",
        "co2_per_1m_tokens": "mean",
        "latency_ms": "mean",
        "memory_fits": "all",
    }).reset_index()

    with tab1:
        st.markdown(f"### ⚡ Tokens per Watt — {model_name} | {concurrent_users} concurrent users")
        st.caption("Higher = more energy efficient. Ampere's primary advantage.")

        fig = go.Figure()
        for cat, color in CAT_COLORS.items():
            sub = agg[agg["hardware_category"] == cat]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                fig.add_trace(go.Bar(
                    name=f"{row['hardware_name']} ({row['quantization']})",
                    x=[f"{row['hardware_name']}<br>{row['quantization']}"],
                    y=[row["tokens_per_watt"]],
                    marker_color=color,
                    showlegend=False,
                ))

        # Add category legend
        for cat, color in CAT_COLORS.items():
            fig.add_trace(go.Bar(name=cat, x=[""], y=[0], marker_color=color, showlegend=True))

        fig.update_layout(
            paper_bgcolor="#07090f", plot_bgcolor="#07090f", font_color="#94a3b8",
            yaxis=dict(title="Tokens / Second / Watt", gridcolor="#1a2030"),
            height=420, margin=dict(t=20,b=20,l=10,r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            barmode="group",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Efficiency ratio table
        best_gpu_tpw = agg[agg["hardware_category"]=="NVIDIA GPU"]["tokens_per_watt"].max() or 1
        ampere_rows  = agg[agg["hardware_category"]=="Ampere ARM"].copy()
        if not ampere_rows.empty:
            ampere_rows["vs_best_gpu"] = (ampere_rows["tokens_per_watt"] / best_gpu_tpw).round(2)
            st.markdown("### Ampere vs Best GPU (tokens/watt ratio)")
            display = ampere_rows[["hardware_name","quantization","tokens_per_watt","vs_best_gpu"]].copy()
            display.columns = ["Hardware","Quant","Tokens/Watt","vs Best GPU"]
            st.dataframe(display.sort_values("Tokens/Watt", ascending=False), use_container_width=True, hide_index=True)

    with tab2:
        st.markdown(f"### 💸 Cost per 1M Tokens — {model_name}")
        st.caption("Lower = cheaper inference. Includes hardware rental cost.")

        cost_sorted = agg.sort_values("cost_per_1m_tokens")
        colors_list = [CAT_COLORS.get(c,"#94a3b8") for c in cost_sorted["hardware_category"]]

        fig2 = go.Figure(go.Bar(
            y=cost_sorted["hardware_name"] + " | " + cost_sorted["quantization"],
            x=cost_sorted["cost_per_1m_tokens"],
            orientation="h",
            marker_color=colors_list,
            text=("$" + cost_sorted["cost_per_1m_tokens"].map("{:.4f}".format)),
            textposition="outside",
        ))
        fig2.update_layout(
            paper_bgcolor="#07090f", plot_bgcolor="#07090f", font_color="#94a3b8",
            xaxis=dict(title="$ per 1M tokens (lower is better)", gridcolor="#1a2030"),
            height=max(350, 40 * len(cost_sorted) + 80),
            margin=dict(t=20,b=20,l=10,r=10),
            title=f"Cost Efficiency — {model_name}",
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Scatter: throughput vs cost
        fig3 = go.Figure()
        for cat, color in CAT_COLORS.items():
            sub = agg[agg["hardware_category"]==cat]
            if sub.empty: continue
            fig3.add_trace(go.Scatter(
                x=sub["cost_per_1m_tokens"], y=sub["tokens_per_sec"],
                mode="markers+text",
                name=cat,
                marker=dict(size=14, color=color, opacity=0.85),
                text=sub["hardware_name"].str.split().str[0],
                textposition="top center",
                textfont=dict(size=10),
            ))
        fig3.update_layout(
            paper_bgcolor="#07090f", plot_bgcolor="#07090f", font_color="#94a3b8",
            xaxis=dict(title="$ per 1M tokens (lower is better)", gridcolor="#1a2030"),
            yaxis=dict(title="Tokens/sec (higher is better)", gridcolor="#1a2030"),
            height=380, margin=dict(t=30,b=20,l=10,r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            title="Sweet Spot: Low Cost + High Throughput",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        st.markdown(f"### 🌿 CO₂ per 1M Tokens — {model_name}")
        st.caption("Based on US grid average (0.4 kg CO₂/kWh). Ampere's TDP-efficiency advantage compounds here.")

        co2_sorted = agg.sort_values("co2_per_1m_tokens")
        fig4 = go.Figure(go.Bar(
            y=co2_sorted["hardware_name"] + " | " + co2_sorted["quantization"],
            x=co2_sorted["co2_per_1m_tokens"],
            orientation="h",
            marker_color=[CAT_COLORS.get(c,"#94a3b8") for c in co2_sorted["hardware_category"]],
            text=(co2_sorted["co2_per_1m_tokens"].round(0).astype(int).astype(str) + "g"),
            textposition="outside",
        ))
        fig4.update_layout(
            paper_bgcolor="#07090f", plot_bgcolor="#07090f", font_color="#94a3b8",
            xaxis=dict(title="Grams CO₂ per 1M tokens (lower = greener)", gridcolor="#1a2030"),
            height=max(350, 40*len(co2_sorted)+80),
            margin=dict(t=20,b=20,l=10,r=10),
        )
        st.plotly_chart(fig4, use_container_width=True)

        # Annual CO2 projection
        st.markdown("### 📅 Annual CO₂ Projection")
        rps = st.slider("Requests per second (avg)", 1, 500, 50)
        tok_per_req = st.slider("Tokens per request", 100, 2000, 500)

        annual_tokens = rps * tok_per_req * 3600 * 24 * 365 / 1_000_000  # in millions
        co2_proj = co2_sorted[["hardware_name","hardware_category","quantization","co2_per_1m_tokens"]].copy()
        co2_proj["Annual CO₂ (kg)"] = (co2_proj["co2_per_1m_tokens"] * annual_tokens / 1000).round(0).astype(int)
        co2_proj["vs Best"] = (co2_proj["Annual CO₂ (kg)"] / co2_proj["Annual CO₂ (kg)"].min()).round(1).astype(str) + "x"
        co2_proj.columns = ["Hardware","Category","Quant","CO₂/1M tok (g)","Annual CO₂ (kg)","vs Best"]
        st.dataframe(co2_proj.drop("Category",axis=1).sort_values("Annual CO₂ (kg)"), use_container_width=True, hide_index=True)

    with tab4:
        st.markdown(f"### 📈 Scalability — Concurrent Users")
        st.caption("Ampere CPUs scale linearly with concurrent small requests. GPUs favor large batches.")

        concurrency_range = [1, 5, 10, 25, 50, 100, 200]
        scale_data = []
        for hw_id in selected_hw[:5]:  # limit for performance
            hw   = HARDWARE_PROFILES[hw_id]
            quant = "int8" if quant in quants else quants[0]
            for cu in concurrency_range:
                r = simulate_inference(hw_id, model_id, "int8" if "int8" in quants else quants[0],
                                       batch_size=4, concurrent_users=cu)
                scale_data.append({"hw": hw["name"], "category": hw["category"],
                                    "concurrent": cu, "tps": r.throughput_total,
                                    "tpw": r.tokens_per_watt, "cost": r.cost_per_1m_tokens})
        scale_df = pd.DataFrame(scale_data)

        fig5 = go.Figure()
        for hw_name in scale_df["hw"].unique():
            sub = scale_df[scale_df["hw"]==hw_name]
            cat = sub["category"].iloc[0]
            fig5.add_trace(go.Scatter(
                x=sub["concurrent"], y=sub["tps"],
                name=hw_name.split(" (")[0],
                mode="lines+markers",
                line=dict(color=CAT_COLORS.get(cat,"#94a3b8"), width=2),
                marker=dict(size=7),
            ))
        fig5.update_layout(
            paper_bgcolor="#07090f", plot_bgcolor="#07090f", font_color="#94a3b8",
            xaxis=dict(title="Concurrent inference sessions", gridcolor="#1a2030"),
            yaxis=dict(title="Total throughput (tokens/sec)", gridcolor="#1a2030"),
            height=360, margin=dict(t=20,b=20,l=10,r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            title="Throughput Scaling with Concurrent Users (INT8)",
        )
        st.plotly_chart(fig5, use_container_width=True)

        st.markdown("""
<div class="ampere-highlight">
📐 <b>Why Ampere scales better at high concurrency:</b><br>
Ampere's single-threaded core design means each core handles one inference request independently.
192 cores = 192 parallel inference streams with no GPU scheduling overhead.
At 50+ concurrent users, CPU-based inference often beats GPU on total throughput per dollar.
</div>
""", unsafe_allow_html=True)

    with tab5:
        st.markdown(f"### 📊 Full Results Table — {model_name}")
        display_cols = ["hardware_name","hardware_category","quantization","batch_size",
                        "tokens_per_sec","tokens_per_watt","cost_per_1m_tokens",
                        "co2_per_1m_tokens","latency_ms","memory_used_gb","memory_fits"]
        show_df = df[display_cols].copy().sort_values("tokens_per_watt", ascending=False)
        show_df.columns = ["Hardware","Category","Quant","Batch","t/s","t/s/W","$/1M","CO₂g/1M","TTFT ms","Mem GB","Fits?"]
        show_df["t/s"]   = show_df["t/s"].round(0)
        show_df["t/s/W"] = show_df["t/s/W"].round(3)
        show_df["$/1M"]  = show_df["$/1M"].round(4).apply(lambda x: f"${x:.4f}")
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download Full Results (.json)",
            data=df.to_json(indent=2),
            file_name=f"arm_gpu_benchmark_{model_id}_{concurrent_users}users.json",
            mime="application/json",
        )
