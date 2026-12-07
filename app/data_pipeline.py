import glob
import os
import kagglehub
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


@st.cache_data(show_spinner="Downloading and processing climate-health data...")
def load_and_embed_data():
  berkeley_dir = kagglehub.dataset_download(
      "berkeleyearth/climate-change-earth-surface-temperature-data"
  )
  health_dir = kagglehub.dataset_download(
      "sohumgokhale/global-climate-health-impact-tracker-2015-2025"
  )

  temp_csv_path = glob.glob(
      os.path.join(berkeley_dir, "**", "*Country*.csv"), recursive=True
  )[0]
  health_csv_path = glob.glob(
      os.path.join(health_dir, "**", "*.csv"), recursive=True
  )[0]

  # 1. Post-1990 Berkeley Earth summary
  temp_df = pd.read_csv(temp_csv_path)
  temp_df["Year"] = pd.to_datetime(temp_df["dt"]).dt.year
  recent_temp = temp_df[temp_df["Year"] >= 1990].dropna(
      subset=["AverageTemperature"]
  )
  country_temp_summary = (
      recent_temp.groupby("Country")
      .agg(
          Hist_Mean_Temp=("AverageTemperature", "mean"),
          Hist_Temp_Std=("AverageTemperature", "std"),
          Hist_Temp_Uncertainty=("AverageTemperatureUncertainty", "mean"),
          Hist_Max_Temp=("AverageTemperature", "max"),
          Hist_Min_Temp=("AverageTemperature", "min"),
      )
      .reset_index()
  )
  country_temp_summary["Hist_Temp_Range"] = (
      country_temp_summary["Hist_Max_Temp"]
      - country_temp_summary["Hist_Min_Temp"]
  )

  # 2. Harmonize & merge
  health_df = pd.read_csv(health_csv_path)
  country_candidates = [
      c
      for c in health_df.columns
      if any(k in c.lower() for k in ["country", "nation", "location", "entity"])
  ]
  country_col = (
      country_candidates[0]
      if country_candidates
      else health_df.select_dtypes(include="object").columns[0]
  )

  name_map = {
      "USA": "United States",
      "United States of America": "United States",
      "UK": "United Kingdom",
      "Russia": "Russia",
      "Russian Federation": "Russia",
      "South Korea": "South Korea",
      "Korea, Rep.": "South Korea",
      "Iran, Islamic Rep.": "Iran",
      "Egypt, Arab Rep.": "Egypt",
      "Venezuela, RB": "Venezuela",
      "Turkiye": "Turkey",
  }
  health_df["_merge_country"] = (
      health_df[country_col].astype(str).str.strip().replace(name_map)
  )
  country_temp_summary["_merge_country"] = (
      country_temp_summary["Country"].astype(str).str.strip()
  )

  merged_df = pd.merge(
      health_df,
      country_temp_summary.drop(columns=["Country"]),
      on="_merge_country",
      how="inner",
  ).rename(columns={"_merge_country": "Country"})

  # 3. Impute & Standardize
  exclude_cols = {"Year", "year", "ID", "id", "Code", "ISO"}
  feature_cols = [
      col
      for col in merged_df.select_dtypes(include=[np.number]).columns
      if col not in exclude_cols and merged_df[col].notna().any()
  ]
  X_imputed = SimpleImputer(strategy="median").fit_transform(
      merged_df[feature_cols]
  )
  X_scaled = StandardScaler().fit_transform(X_imputed)

  # 4. PCA & t-SNE
  pca = PCA(n_components=2, random_state=42)
  pca_coords = pca.fit_transform(X_scaled)

  tsne = TSNE(
      n_components=2,
      perplexity=30,
      learning_rate="auto",
      init="pca",
      max_iter=1000,
      random_state=42,
  )
  tsne_coords = tsne.fit_transform(X_scaled)

  dr_df = merged_df.copy()
  dr_df["PC1"], dr_df["PC2"] = pca_coords[:, 0], pca_coords[:, 1]
  dr_df["TSNE1"], dr_df["TSNE2"] = tsne_coords[:, 0], tsne_coords[:, 1]

  metrics = {
      "pca_var": pca.explained_variance_ratio_,
      "tw_pca": trustworthiness(X_scaled, pca_coords, n_neighbors=15),
      "tw_tsne": trustworthiness(X_scaled, tsne_coords, n_neighbors=15),
      "corr_pca": np.corrcoef(
          pairwise_distances(X_scaled).ravel(),
          pairwise_distances(pca_coords).ravel(),
      )[0, 1],
      "corr_tsne": np.corrcoef(
          pairwise_distances(X_scaled).ravel(),
          pairwise_distances(tsne_coords).ravel(),
      )[0, 1],
  }
  return dr_df, metrics