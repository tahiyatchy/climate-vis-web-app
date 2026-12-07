import json
from data_pipeline import load_and_embed_data
import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(
    page_title="DiCE — PCA Exploration",
    page_icon="📊",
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

df, metrics = load_and_embed_data()

story_features = [
    "temperature_celsius",
    "heat_related_admissions",
    "heat_wave_days",
    "pm25_ugm3",
    "respiratory_disease_rate",
    "gdp_per_capita_usd",
]
keep_cols = ["Country", "region", "PC1", "PC2"] + [
    c for c in story_features if c in df.columns
]
if "Year" in df.columns:
  keep_cols.append("Year")

records_json = df[keep_cols].dropna(subset=["PC1", "PC2"]).to_json(orient="records")
var1_pct = f"{metrics['pca_var'][0]:.1%}"
var2_pct = f"{metrics['pca_var'][1]:.1%}"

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
    .par-line {{ fill: none; stroke-width: 1.3px; opacity: 0.25; transition: opacity 0.15s; }}
    .par-line.dimmed {{ opacity: 0.03; }}
    .par-line.active {{ opacity: 0.85; stroke-width: 1.9px; }}
    .dot {{ transition: opacity 0.15s; }}
    .dot.dimmed {{ opacity: 0.12; }}
    .selection {{ fill: #0F766E; fill-opacity: 0.14; stroke: #0F766E; stroke-dasharray: 4,3; }}
  </style>
</head>
<body class="p-6 max-w-7xl mx-auto space-y-6">

  <div id="tooltip" class="fixed pointer-events-none z-50 opacity-0 bg-white/95 border border-slate-200 rounded-xl px-3.5 py-2.5 text-xs shadow-xl text-slate-700"></div>

  <!-- Header -->
  <header class="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-slate-200">
    <div>
      <div class="text-xs font-mono font-semibold uppercase tracking-wider text-[#0F766E]">DiCE Dimension Reduction • Method 1</div>
      <h1 class="editorial-title text-3xl font-bold text-slate-900 mt-1">Principal Component Analysis (PCA) &amp; Original Feature Space</h1>
      <p class="text-sm text-slate-600 mt-1">Linear projection maximizing global variance across 30 standardized climate-health indicators (564 observations).</p>
    </div>
    <div class="flex items-center gap-3 bg-white px-3.5 py-2 rounded-xl border border-slate-200">
      <label class="text-xs font-mono font-semibold text-slate-500 uppercase">Region:</label>
      <select id="regionFilter" class="bg-[#FAF8F5] border border-slate-300 rounded-lg px-2.5 py-1 text-xs font-medium text-slate-900">
        <option value="ALL">All Regions</option>
      </select>
      <button id="resetBtn" class="px-2.5 py-1 rounded-lg bg-slate-900 text-white text-xs font-semibold hover:bg-slate-700 transition">Reset Brush</button>
    </div>
  </header>

  <!-- KPI Strip -->
  <div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#0F766E]">
      <div class="text-xs text-slate-500 font-medium">PC1 Explained Variance</div>
      <div class="text-2xl font-mono font-bold text-[#0F766E] mt-1">{var1_pct}</div>
      <div class="text-[11px] text-slate-500 mt-0.5">Primary thermal &amp; seasonal gradient</div>
    </div>
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#3B6998]">
      <div class="text-xs text-slate-500 font-medium">PC2 Explained Variance</div>
      <div class="text-2xl font-mono font-bold text-[#3B6998] mt-1">{var2_pct}</div>
      <div class="text-[11px] text-slate-500 mt-0.5">Air quality &amp; clinical strain axis</div>
    </div>
    <div class="editorial-card rounded-2xl p-4 border-t-2 border-t-[#D95F02]">
      <div class="text-xs text-slate-500 font-medium">Active Selection</div>
      <div id="activeCount" class="text-2xl font-mono font-bold text-[#D95F02] mt-1">—</div>
      <div class="text-[11px] text-slate-500 mt-0.5">Drag a box on PCA plot to filter polylines</div>
    </div>
  </div>

  <!-- Legend -->
  <div id="legend" class="flex flex-wrap gap-4 px-4 py-2.5 rounded-xl bg-white border border-slate-200 text-xs"></div>

  <!-- Charts -->
  <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
    <div class="lg:col-span-5 editorial-card rounded-2xl p-5">
      <h2 class="font-semibold text-slate-900 text-base">2D Linear Projection (PC1 vs. PC2)</h2>
      <p class="text-xs text-slate-500 mb-3">Drag across points to highlight corresponding feature profiles</p>
      <div id="pcaScatter" class="w-full h-80"></div>
    </div>

    <div class="lg:col-span-7 editorial-card rounded-2xl p-5">
      <h2 class="font-semibold text-slate-900 text-base">Original High-Dimensional Space (Parallel Coordinates)</h2>
      <p class="text-xs text-slate-500 mb-3">Min-Max normalized [0, 1] across key climate, pollution, health, and economic drivers</p>
      <div id="parCoords" class="w-full h-80"></div>
    </div>
  </div>

  <script>
    const rawData = {records_json};
    const data = rawData.map((d, i) => ({{ ...d, _id: i }}));
    const features = [
      {{ key: "temperature_celsius", label: "Temp (°C)" }},
      {{ key: "heat_wave_days", label: "Heatwave Days" }},
      {{ key: "heat_related_admissions", label: "Heat Adm." }},
      {{ key: "pm25_ugm3", label: "PM2.5" }},
      {{ key: "respiratory_disease_rate", label: "Resp. Rate" }},
      {{ key: "gdp_per_capita_usd", label: "GDP/Cap" }}
    ].filter(f => data.some(d => d[f.key] !== undefined));

    const regions = Array.from(new Set(data.map(d => d.region).filter(Boolean))).sort();
    const palette = d3.scaleOrdinal()
      .domain(regions)
      .range(["#D95F02", "#0F766E", "#3B6998", "#E69F00", "#6D597A", "#2A9D8F", "#B45309"]);

    const select = d3.select("#regionFilter");
    regions.forEach(r => select.append("option").attr("value", r).text(r));

    const legend = d3.select("#legend");
    regions.forEach(r => {{
      const item = legend.append("div").attr("class", "flex items-center gap-1.5 cursor-pointer")
        .on("click", () => {{
          select.property("value", select.property("value") === r ? "ALL" : r);
          updateFilter();
        }});
      item.append("span").attr("class", "w-2.5 h-2.5 rounded-full").style("background", palette(r));
      item.append("span").attr("class", "text-slate-700 font-medium").text(r);
    }});

    const tooltip = d3.select("#tooltip");

    // 1. PCA Scatter
    const scW = 420, scH = 310, scM = {{ top: 16, right: 16, bottom: 38, left: 44 }};
    const iW = scW - scM.left - scM.right, iH = scH - scM.top - scM.bottom;

    const svgSc = d3.select("#pcaScatter").append("svg")
      .attr("viewBox", `0 0 ${{scW}} ${{scH}}`).attr("width", "100%").attr("height", "100%")
      .append("g").attr("transform", `translate(${{scM.left}},${{scM.top}})`);

    const xSc = d3.scaleLinear().domain(d3.extent(data, d => d.PC1)).nice().range([0, iW]);
    const ySc = d3.scaleLinear().domain(d3.extent(data, d => d.PC2)).nice().range([iH, 0]);

    svgSc.append("g").call(d3.axisLeft(ySc).ticks(5).tickSize(-iW))
      .call(g => g.select(".domain").remove())
      .call(g => g.selectAll("line").attr("stroke", "#E2E8F0"))
      .call(g => g.selectAll("text").attr("fill", "#64748B").attr("font-size", "10px"));

    svgSc.append("g").attr("transform", `translate(0,${{iH}})`).call(d3.axisBottom(xSc).ticks(5))
      .call(g => g.select(".domain").attr("stroke", "#CBD5E1"))
      .call(g => g.selectAll("text").attr("fill", "#64748B").attr("font-size", "10px"));

    svgSc.append("text").attr("x", iW/2).attr("y", iH+30).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", "10px").text("PC1 ({var1_pct} variance)");
    svgSc.append("text").attr("transform", "rotate(-90)").attr("x", -iH/2).attr("y", -32).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", "10px").text("PC2 ({var2_pct} variance)");

    let brushedIds = null;
    const brush = d3.brush().extent([[0, 0], [iW, iH]]).on("brush end", (event) => {{
      if (!event.selection) {{
        brushedIds = null;
      }} else {{
        const [[x0, y0], [x1, y1]] = event.selection;
        brushedIds = new Set(data.filter(d => {{
          const cx = xSc(d.PC1), cy = ySc(d.PC2);
          return cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1;
        }}).map(d => d._id));
      }}
      updateFilter();
    }});

    const brushG = svgSc.append("g").call(brush);

    const dots = svgSc.append("g").selectAll("circle").data(data).enter().append("circle")
      .attr("class", "dot")
      .attr("cx", d => xSc(d.PC1)).attr("cy", d => ySc(d.PC2)).attr("r", 4.2)
      .attr("fill", d => palette(d.region)).attr("fill-opacity", 0.85)
      .attr("stroke", "#FFFFFF").attr("stroke-width", 0.8)
      .on("mousemove", (event, d) => {{
        tooltip.style("opacity", 1).style("left", `${{event.clientX + 12}}px`).style("top", `${{event.clientY - 20}}px`)
          .html(`<div class="font-bold text-slate-900">${{d.Country}} ${{d.Year ? '('+d.Year+')' : ''}}</div>
                 <div class="text-[11px] font-semibold" style="color:${{palette(d.region)}}">${{d.region}}</div>
                 <div class="font-mono mt-1">PC1: ${{d.PC1.toFixed(2)}} | PC2: ${{d.PC2.toFixed(2)}}</div>`);
      }})
      .on("mouseleave", () => tooltip.style("opacity", 0));

    // 2. Parallel Coordinates
    const pW = 620, pH = 310, pM = {{ top: 28, right: 28, bottom: 20, left: 28 }};
    const piW = pW - pM.left - pM.right, piH = pH - pM.top - pM.bottom;

    const svgPar = d3.select("#parCoords").append("svg")
      .attr("viewBox", `0 0 ${{pW}} ${{pH}}`).attr("width", "100%").attr("height", "100%")
      .append("g").attr("transform", `translate(${{pM.left}},${{pM.top}})`);

    const xPar = d3.scalePoint().domain(features.map(f => f.key)).range([0, piW]).padding(0.08);
    const yParScales = {{}};
    features.forEach(f => {{
      yParScales[f.key] = d3.scaleLinear().domain(d3.extent(data, d => +d[f.key])).range([piH, 0]);
    }});

    const lineGen = d3.line();
    const lines = svgPar.append("g").selectAll("path").data(data).enter().append("path")
      .attr("class", "par-line")
      .attr("stroke", d => palette(d.region))
      .attr("d", d => lineGen(features.map(f => [xPar(f.key), yParScales[f.key](+d[f.key])])));

    features.forEach(f => {{
      const gAxis = svgPar.append("g").attr("transform", `translate(${{xPar(f.key)}},0)`)
        .call(d3.axisLeft(yParScales[f.key]).ticks(4));
      gAxis.selectAll("text").attr("fill", "#64748B").attr("font-size", "9px");
      gAxis.selectAll("line, path").attr("stroke", "#CBD5E1");
      gAxis.append("text").attr("y", -12).attr("text-anchor", "middle").attr("fill", "#0F172A").attr("font-size", "10.5px").attr("font-weight", "600").text(f.label);
    }});

    function updateFilter() {{
      const reg = select.property("value");
      const isFiltering = reg !== "ALL" || brushedIds !== null;
      let count = 0;

      dots.classed("dimmed", d => {{
        const match = (reg === "ALL" || d.region === reg) && (!brushedIds || brushedIds.has(d._id));
        if (match) count++;
        return isFiltering && !match;
      }});

      lines.classed("dimmed", d => {{
        const match = (reg === "ALL" || d.region === reg) && (!brushedIds || brushedIds.has(d._id));
        return isFiltering && !match;
      }}).classed("active", d => {{
        const match = (reg === "ALL" || d.region === reg) && (!brushedIds || brushedIds.has(d._id));
        return isFiltering && match;
      }});

      d3.select("#activeCount").text(`${{count}} / ${{data.length}}`);
    }}

    select.on("change", updateFilter);
    d3.select("#resetBtn").on("click", () => {{
      brushedIds = null;
      select.property("value", "ALL");
      brushG.call(brush.move, null);
      updateFilter();
    }});
    updateFilter();
  </script>
</body>
</html>
"""

components.html(html_code, height=920, scrolling=True)