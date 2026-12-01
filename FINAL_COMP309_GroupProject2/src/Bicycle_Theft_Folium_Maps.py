# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Bicycle Theft in Toronto
INTERACTIVE FOLIUM MAPS (Anthony; Reinaldo built a similar heatmap and status map)

QUESTION: Where are bikes stolen, and where are they recovered?
Folium builds interactive street maps (Leaflet) from Python. The maps are saved as HTML in
outputs/maps/. The web app shows them in the Map tab, and you can also double-click a file to open it.
    map1_theft_heatmap.html     - where thefts are most concentrated (red = most thefts)
    map2_recovered_bikes.html   - every recovered bike, grouped into clusters; click a dot for details
    map3_neighbourhoods.html    - one circle per neighbourhood: size = thefts, colour = recovery rate
The maps load their street tiles from OpenStreetMap, so they need an internet connection.

HOW TO RUN:  uv run src/Bicycle_Theft_Folium_Maps.py   (about 15 seconds)
"""
import os
import sys

import numpy as np
import pandas as pd
import folium
from folium.plugins import HeatMap, MarkerCluster

try:
    FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    FOLDER = os.getcwd()
sys.path.insert(0, os.path.join(FOLDER, "src"))
import team_modelling as tm

MAP_DIR = os.path.join(FOLDER, "outputs", "maps")
os.makedirs(MAP_DIR, exist_ok=True)
TORONTO = [43.70, -79.40]
BIKE_NAMES = {"BM": "BMX", "EL": "Electric", "FO": "Folding", "MT": "Mountain", "OT": "Other", "RC": "Racer",
              "RE": "Recumbent", "RG": "Regular", "SC": "Scooter", "TA": "Tandem", "TO": "Touring",
              "TR": "Tricycle", "UN": "Unicycle"}

# %% 1. Load the data (2014 onwards, valid Toronto coordinates only)
df = pd.read_csv(tm.find_csv(FOLDER), low_memory=False)
df.columns = df.columns.str.strip().str.upper()
df = df[df["OCC_YEAR"] >= 2014]
df["RECOVERED"] = (df["STATUS"].astype(str).str.upper() == "RECOVERED").astype(int)
geo = df[df["LAT_WGS84"].between(43.5, 44) & df["LONG_WGS84"].between(-79.7, -79.0)].copy()
HOOD = "NEIGHBOURHOOD_158" if "NEIGHBOURHOOD_158" in geo.columns else "NEIGHBOURHOOD_140"
print(f"{len(geo):,} thefts with a valid location ({len(df) - len(geo):,} without one are left off the maps)")


def add_title(m, text):
    """Put a title banner at the top of a folium map."""
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:white;"
        "padding:6px 12px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);"
        f"font:bold 14px Arial'>{text}</div>"))


def save_map(m, name):
    path = os.path.join(MAP_DIR, name + ".html")
    m.save(path)
    print("Saved map:", os.path.relpath(path, FOLDER))


# %% 2. Map 1 - heatmap of all thefts
# Police snap every theft to the nearest intersection, so one intersection near Yonge & Dundas has
# 270+ thefts and would wash out the rest of the map. Fix: count thefts per intersection and cap
# each intersection's weight at the 99th percentile.
spots = geo.groupby(["LAT_WGS84", "LONG_WGS84"]).size().reset_index(name="thefts")
cap = spots["thefts"].quantile(0.99)
spots["weight"] = spots["thefts"].clip(upper=cap) / cap
m1 = folium.Map(location=[43.665, -79.39], zoom_start=13, tiles="OpenStreetMap")
HeatMap(spots[["LAT_WGS84", "LONG_WGS84", "weight"]].values.tolist(), radius=14, blur=18,
        min_opacity=0.3, max_zoom=13).add_to(m1)
add_title(m1, f"Heatmap of {len(geo):,} bicycle thefts (2014-2026)")
save_map(m1, "map1_theft_heatmap")

# %% 3. Map 2 - every recovered bike, clustered, with a popup for each
m2 = folium.Map(location=TORONTO, zoom_start=11, tiles="OpenStreetMap")
cluster = MarkerCluster(name="Recovered bikes").add_to(m2)
for _, r in geo[geo["RECOVERED"] == 1].iterrows():
    cost = "unknown" if pd.isna(r["BIKE_COST"]) or r["BIKE_COST"] <= 0 else f"${r['BIKE_COST']:,.0f}"
    popup = (f"<b>Recovered bike</b><br>Date: {str(r['OCC_DATE'])[:10]}<br>"
             f"Premises: {r['PREMISES_TYPE']}<br>Bike type: {BIKE_NAMES.get(r['BIKE_TYPE'], r['BIKE_TYPE'])}<br>"
             f"Cost: {cost}<br>Neighbourhood: {r[HOOD]}")
    folium.CircleMarker([r["LAT_WGS84"], r["LONG_WGS84"]], radius=6, color="#1e9e57", fill=True,
                        fill_opacity=0.8, popup=folium.Popup(popup, max_width=260)).add_to(cluster)
add_title(m2, f"{int(geo['RECOVERED'].sum())} recovered bikes - click a cluster to zoom, a dot for details")
save_map(m2, "map2_recovered_bikes")

# %% 4. Map 3 - neighbourhoods: circle size = thefts, colour = recovery rate
hood = geo.groupby(HOOD).agg(thefts=("RECOVERED", "size"), recovered=("RECOVERED", "sum"),
                             lat=("LAT_WGS84", "median"), lon=("LONG_WGS84", "median"))
hood["rate"] = hood["recovered"] / hood["thefts"] * 100
hood = hood[hood["thefts"] >= 30]                     # skip tiny neighbourhoods (noisy rates)
colormap = folium.LinearColormap(["#c0392b", "#f1c40f", "#1e9e57"], vmin=0, vmax=hood["rate"].quantile(0.95),
                                 caption="Recovery rate (%) - green = more bikes recovered")
m3 = folium.Map(location=TORONTO, zoom_start=11, tiles="OpenStreetMap")
for name, r in hood.iterrows():
    folium.CircleMarker(
        [r["lat"], r["lon"]], radius=4 + np.sqrt(r["thefts"]) / 3, color="white", weight=1, fill=True,
        fill_color=colormap(min(r["rate"], colormap.vmax)), fill_opacity=0.85,
        tooltip=f"<b>{name}</b><br>{int(r['thefts']):,} thefts<br>{int(r['recovered'])} recovered ({r['rate']:.2f}%)",
    ).add_to(m3)
colormap.add_to(m3)
add_title(m3, "Neighbourhoods: circle size = thefts, colour = recovery rate (hover for details)")
save_map(m3, "map3_neighbourhoods")

print("\nNeighbourhoods with the highest recovery rate (at least 30 thefts):")
print(hood.sort_values("rate", ascending=False).head(5)[["thefts", "recovered", "rate"]].round(2))
