import json
from data_pipeline import load_and_embed_data
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="DiCE — t-SNE Comparison",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        #MainMenu, header, footer { visibility: hidden; }
        .block-container { padding: 0rem !important; max-width: 100% !important; }
        iframe { display: block; border: none; }
    </style>
""",
    unsafe_allow_html=True,
)

df, base_metrics = load_and_embed_data()

st.sidebar.header("t-SNE Hyperparameters")
perplexity = st.sidebar.slider("Perplexity", min_value=5, max_value=50, value=30, step=5)


@st.cache_data(show_spinner="Computing t-SNE manifold...")
def get_tsne_view(raw_df, perp):
  exclude_cols = {
      "Year",
      "year",
      "ID",
      "id",
      "Code",
      "ISO",
      "PC1",
      "PC2",
      "TSNE1",
      "TSNE2",
  }
  feature_cols = [
      col
      for col in raw_df.select_dtypes(include=[np.number]).columns
      if col not in exclude_cols and raw_df[col].notna().any()
  ]
  X_imp = SimpleImputer(strategy="median").fit_transform(raw_df[feature_cols])
  X_scaled = StandardScaler().fit_transform(X_imp)

  tsne = TSNE(
      n_components=2,
      perplexity=perp,
      learning_rate="auto",
      init="pca",
      max_iter=1000,
      random_state=42,
  )
  coords = tsne.fit_transform(X_scaled)
  tw = trustworthiness(X_scaled, coords, n_neighbors=15)
  corr = np.corrcoef(
      pairwise_distances(X_scaled).ravel(),
      pairwise_distances(coords).ravel(),
  )[0, 1]
  return coords[:, 0], coords[:, 1], tw, corr


plot_df = df.copy()
if perplexity == 30:
  tw_tsne, corr_tsne = base_metrics["tw_tsne"], base_metrics["corr_tsne"]
else:
  t1, t2, tw_tsne, corr_tsne = get_tsne_view(df, perplexity)
  plot_df["TSNE1"], plot_df["TSNE2"] = t1, t2

keep_cols = ["Country", "region", "PC1", "PC2", "TSNE1", "TSNE2"]
for optional_col in ["Year", "temperature_celsius", "pm25_ugm3", "heat_related_admissions"]:
  if optional_col in plot_df.columns:
    keep_cols.append(optional_col)

records_json = plot_df[keep_cols].dropna(subset=["TSNE1", "PC1"]).to_json(orient="records")

html_code = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:wght@600;700&display=swap" rel="stylesheet">
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <style>
    body {{ background-color: #FAF8F5; color: #0F172A; font-family: 'Inter', sans-serif; }}
    .editorial-title {{ font-family: 'Newsreader', Georgia, serif; letter-spacing: -0.02em; }}
    .editorial-card {{
      background: #FFFFFF;
      border: 1px solid #E2E8F0;
      box-shadow: 0 4px 20px -4px rgba(15, 23, 42, 0.06);
    }}
    .dot {{ transition: opacity 0.15s; }}
    .dot.dimmed {{ opacity: 0.12; }}
    .selection {{ fill: #D95F02; fill-opacity: 0.14; stroke: #D95F02; stroke-dasharray: 4,3; }}
  </style>
</head>
<body class="p-6 max-w-7xl mx-auto space-y-6">

  <div id="tooltip" class="fixed pointer-events-none z-50 opacity-0 bg-white/95 border border-slate-200 rounded-xl px-3.5 py-2.5 text-xs shadow-xl text-slate-700"></div>

  <!-- Header -->
  <header class="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-slate-200">
    <div>
      <div class="text-xs font-mono font-semibold uppercase tracking-wider text-[#D95F02]">DiCE Dimension Reduction • Method 2</div>
      <h1 class="editorial-title text-3xl font-bold text-slate-900 mt-1">t-SNE Manifold Learning vs. Global PCA Geometry</h1>
      <p class="text-sm text-slate-600 mt-1">Comparing local neighborhood preservation (perplexity = {perplexity}) against linear macro-distance structure.</p>
    </div>
    <button id="resetBtn" class="px-3.5 py-2 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-700 transition">Reset Linked Brush</button>
  </header>

  <!-- Quantitative Comparison KPIs -->
  <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#3B6998]">
      <div class="text-xs text-slate-500 font-medium">PCA Trustworthiness (k=15)</div>
      <div class="text-2xl font-mono font-bold text-[#3B6998] mt-1">{base_metrics['tw_pca']:.4f}</div>
      <div class="text-[11px] text-slate-500 mt-0.5">Linear local neighborhood fidelity</div>
    </div>
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#D95F02]">
      <div class="text-xs text-slate-500 font-medium">t-SNE Trustworthiness (k=15)</div>
      <div class="text-2xl font-mono font-bold text-[#D95F02] mt-1">{tw_tsne:.4f}</div>
      <div class="text-[11px] text-[#0F766E] font-medium mt-0.5">{tw_tsne - base_metrics['tw_pca']:+.4f} vs. PCA</div>
    </div>
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#0F766E]">
      <div class="text-xs text-slate-500 font-medium">PCA Distance Correlation</div>
      <div class="text-2xl font-mono font-bold text-[#0F766E] mt-1">{base_metrics['corr_pca']:.4f}</div>
      <div class="text-[11px] text-slate-500 mt-0.5">Global pairwise distance preservation</div>
    </div>
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#E69F00]">
      <div class="text-xs text-slate-500 font-medium">t-SNE Distance Correlation</div>
      <div class="text-2xl font-mono font-bold text-[#B45309] mt-1">{corr_tsne:.4f}</div>
      <div class="text-[11px] text-slate-500 mt-0.5">{corr_tsne - base_metrics['corr_pca']:+.4f} vs. PCA</div>
    </div>
  </div>

  <!-- Legend -->
  <div id="legend" class="flex flex-wrap gap-4 px-4 py-2.5 rounded-xl bg-white border border-slate-200 text-xs"></div>

  <!-- Linked Dual Scatter Plots -->
  <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
    <div class="editorial-card rounded-2xl p-5">
      <h2 class="font-semibold text-slate-900 text-base">t-SNE Non-Linear Manifold (Perplexity = {perplexity})</h2>
      <p class="text-xs text-slate-500 mb-3">Drag box over any local cluster to highlight where those countries fall in PCA space</p>
      <div id="tsneScatter" class="w-full h-96"></div>
    </div>

    <div class="editorial-card rounded-2xl p-5">
      <h2 class="font-semibold text-slate-900 text-base">Linked Global Position in PCA Space</h2>
      <p class="text-xs text-slate-500 mb-3">Corresponding global variance coordinates (drag here to brush back to t-SNE)</p>
      <div id="pcaLinkedScatter" class="w-full h-96"></div>
    </div>
  </div>

  <script>
    const data = ({records_json}).map((d, i) => ({{ ...d, _id: i }}));
    const regions = Array.from(new Set(data.map(d => d.region).filter(Boolean))).sort();
    const palette = d3.scaleOrdinal()
      .domain(regions)
      .range(["#D95F02", "#0F766E", "#3B6998", "#E69F00", "#6D597A", "#2A9D8F", "#B45309"]);

    let selectedRegion = "ALL";
    let brushedIds = null;

    const legend = d3.select("#legend");
    regions.forEach(r => {{
      const item = legend.append("div").attr("class", "flex items-center gap-1.5 cursor-pointer")
        .on("click", () => {{
          selectedRegion = selectedRegion === r ? "ALL" : r;
          syncHighlight();
        }});
      item.append("span").attr("class", "w-2.5 h-2.5 rounded-full").style("background", palette(r));
      item.append("span").attr("class", "text-slate-700 font-medium").text(r);
    }});

    const tooltip = d3.select("#tooltip");

    function createLinkedScatter(selector, xKey, yKey, xLabel, yLabel) {{
      const w = 520, h = 360, m = {{ top: 18, right: 20, bottom: 40, left: 48 }};
      const iw = w - m.left - m.right, ih = h - m.top - m.bottom;

      const svg = d3.select(selector).append("svg")
        .attr("viewBox", `0 0 ${{w}} ${{h}}`).attr("width", "100%").attr("height", "100%")
        .append("g").attr("transform", `translate(${{m.left}},${{m.top}})`);

      const x = d3.scaleLinear().domain(d3.extent(data, d => d[xKey])).nice().range([0, iw]);
      const y = d3.scaleLinear().domain(d3.extent(data, d => d[yKey])).nice().range([ih, 0]);

      svg.append("g").call(d3.axisLeft(y).ticks(5).tickSize(-iw))
        .call(g => g.select(".domain").remove())
        .call(g => g.selectAll("line").attr("stroke", "#E2E8F0"))
        .call(g => g.selectAll("text").attr("fill", "#64748B").attr("font-size", "10px"));

      svg.append("g").attr("transform", `translate(0,${{ih}})`).call(d3.axisBottom(x).ticks(5))
        .call(g => g.select(".domain").attr("stroke", "#CBD5E1"))
        .call(g => g.selectAll("text").attr("fill", "#64748B").attr("font-size", "10px"));

      svg.append("text").attr("x", iw/2).attr("y", ih+32).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", "11px").text(xLabel);
      svg.append("text").attr("transform", "rotate(-90)").attr("x", -ih/2).attr("y", -34).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", "11px").text(yLabel);

      const brush = d3.brush().extent([[0, 0], [iw, ih]]).on("brush end", (event) => {{
        if (!event.sourceEvent) return;
        if (!event.selection) {{
          brushedIds = null;
        }} else {{
          const [[x0, y0], [x1, y1]] = event.selection;
          brushedIds = new Set(data.filter(d => {{
            const cx = x(d[xKey]), cy = y(d[yKey]);
            return cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1;
          }}).map(d => d._id));
        }}
        syncHighlight();
      }});

      const brushG = svg.append("g").call(brush);

      svg.append("g").selectAll("circle").data(data).enter().append("circle")
        .attr("class", "dot")
        .attr("cx", d => x(d[xKey])).attr("cy", d => y(d[yKey])).attr("r", 4.5)
        .attr("fill", d => palette(d.region)).attr("fill-opacity", 0.85)
        .attr("stroke", "#FFFFFF").attr("stroke-width", 0.9)
        .on("mousemove", (event, d) => {{
          tooltip.style("opacity", 1).style("left", `${{event.clientX + 12}}px`).style("top", `${{event.clientY - 20}}px`)
            .html(`<div class="font-bold text-slate-900">${{d.Country}} ${{d.Year ? '('+d.Year+')' : ''}}</div>
                   <div class="text-[11px] font-semibold" style="color:${{palette(d.region)}}">${{d.region}}</div>
                   <div class="font-mono mt-1">t-SNE: (${{d.TSNE1.toFixed(1)}}, ${{d.TSNE2.toFixed(1)}})</div>
                   <div class="font-mono">PCA: (${{d.PC1.toFixed(2)}}, ${{d.PC2.toFixed(2)}})</div>`);
        }})
        .on("mouseleave", () => tooltip.style("opacity", 0));

      return {{ brushG, brush }};
    }}

    const tsnePlot = createLinkedScatter("#tsneScatter", "TSNE1", "TSNE2", "t-SNE Dimension 1", "t-SNE Dimension 2");
    const pcaPlot = createLinkedScatter("#pcaLinkedScatter", "PC1", "PC2", "PC1 ({base_metrics['pca_var'][0]:.1%} var)", "PC2 ({base_metrics['pca_var'][1]:.1%} var)");

    function syncHighlight() {{
      const isFiltering = selectedRegion !== "ALL" || brushedIds !== null;
      d3.selectAll(".dot").classed("dimmed", d => {{
        const match = (selectedRegion === "ALL" || d.region === selectedRegion) && (!brushedIds || brushedIds.has(d._id));
        return isFiltering && !match;
      }});
    }}

    d3.select("#resetBtn").on("click", () => {{
      brushedIds = null;
      selectedRegion = "ALL";
      tsnePlot.brushG.call(tsnePlot.brush.move, null);
      pcaPlot.brushG.call(pcaPlot.brush.move, null);
      syncHighlight();
    }});
  </script>
</body>
</html>
"""

components.html(html_code, height=960, scrolling=True)