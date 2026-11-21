"""COMP309: interactive maps of Toronto bicycle theft records.

This is descriptive exploration, separate from the machine-learning experiment.
Run in the existing comp309 environment. Outputs go only into maps/;
the report and README receive a clearly marked, repeatable map section.
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import folium
from branca.element import MacroElement, Template
from folium.elements import JSCSSMixin
from folium.plugins import HeatMap, MarkerCluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MAPS = HERE / "maps"
# A broad Toronto plausibility screen, not an exact municipal boundary.
SOUTH, NORTH, WEST, EAST = 43.55, 43.90, -79.65, -79.10
GRID_SIZE = 0.005  # Approximately 0.56 km north-south and 0.40 km east-west.
STATUS_COLORS = {"STOLEN": "#b34434", "RECOVERED": "#007c91"}
TPS_SOURCE = "https://services.arcgis.com/S9th0jAJ7bqgIRjw/ArcGIS/rest/services/Bicycle_Thefts_Open_Data/FeatureServer/0"
BEGIN, END = "<!-- REINALDO_MAPS_START -->", "<!-- REINALDO_MAPS_END -->"
BASEMAP_STYLE = "https://tiles.openfreemap.org/styles/positron"
BASEMAP_CREDIT = ('<a href="https://openfreemap.org/">OpenFreeMap</a> '
                  '&copy; <a href="https://openmaptiles.org/">OpenMapTiles</a> '
                  'Data from <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>')


class OpenFreeMapBasemap(JSCSSMixin, MacroElement):
    """Use a permitted no-key vector basemap beneath the existing Leaflet overlays.

    MapLibre GL Leaflet is the integration recommended by OpenFreeMap.
    Versions are pinned to the compatible classic-script releases.
    """
    default_js = [
        ("maplibre_gl", "https://unpkg.com/maplibre-gl@5.6.2/dist/maplibre-gl.js"),
        ("maplibre_leaflet", "https://unpkg.com/@maplibre/maplibre-gl-leaflet@0.1.3/leaflet-maplibre-gl.js"),
    ]
    default_css = [("maplibre_gl_css", "https://unpkg.com/maplibre-gl@5.6.2/dist/maplibre-gl.css")]
    _template = Template("""
    {% macro script(this, kwargs) %}
    {{ this._parent.get_name() }}.attributionControl.addAttribution({{ this.credit | tojson }});
    try {
      var {{ this.get_name() }} = L.maplibreGL({
        style: {{ this.style | tojson }},
        attributionControl: false,
        interactive: false
      }).addTo({{ this._parent.get_name() }});
      {{ this.get_name() }}.getMaplibreMap().on('error', function(event) {
        console.error('OpenFreeMap basemap resource failed:', event.error);
        document.getElementById('basemap-warning').hidden = false;
      });
    } catch (error) {
      console.error('OpenFreeMap basemap initialization failed:', error);
      document.getElementById('basemap-warning').hidden = false;
    }
    {% endmacro %}
    """)

    def __init__(self):
        super().__init__()
        self._name = "OpenFreeMapBasemap"
        self.style = BASEMAP_STYLE
        self.credit = BASEMAP_CREDIT


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_preserved_files():
    """Verify the exact included dataset snapshot without machine-specific manifests."""
    path = HERE / "data" / "Bicycle_Thefts_Open_Data.csv"
    expected = "0f3f225bf9407b23063bf4e59a11389e82b3809c3626f999f16a3fe623e7f988"
    if digest(path) != expected:
        raise AssertionError("Bundled dataset changed; this package documents one fixed snapshot.")
    return 1


def validate_coordinates(raw):
    """Give every row one reason; keep only finite, plausible Toronto points."""
    lat = pd.to_numeric(raw["LAT_WGS84"], errors="coerce")
    lon = pd.to_numeric(raw["LONG_WGS84"], errors="coerce")
    reason = pd.Series("valid", index=raw.index, dtype=object)
    missing = lat.isna() | lon.isna()
    reason.loc[missing] = "missing_or_non_numeric"
    nonfinite = ~missing & (~np.isfinite(lat) | ~np.isfinite(lon))
    reason.loc[nonfinite] = "non_finite"
    world = lat.between(-90, 90) & lon.between(-180, 180)
    reason.loc[(reason == "valid") & ~world] = "outside_world_ranges"
    reason.loc[(reason == "valid") & ((lat == 0) | (lon == 0))] = "zero_coordinate"
    toronto = lat.between(SOUTH, NORTH) & lon.between(WEST, EAST)
    reason.loc[(reason == "valid") & ~toronto] = "outside_toronto_screen"
    audit = pd.DataFrame({"source_row_0_based": raw.index,
                          "LAT_WGS84": lat, "LONG_WGS84": lon,
                          "STATUS": raw.STATUS.astype("string").str.strip().str.upper(),
                          "coordinate_check": reason})
    valid = raw.loc[reason == "valid"].copy()
    valid["LAT_WGS84"] = lat.loc[valid.index]
    valid["LONG_WGS84"] = lon.loc[valid.index]
    valid["STATUS"] = audit.loc[valid.index, "STATUS"]
    if valid.empty:
        raise ValueError("No usable Toronto coordinates remain after validation.")
    return valid, audit


def aggregate_grid(data, by_status=False):
    """Assign points to fixed cells; count bicycle rows, not unique events."""
    work = data.copy()
    work["lat_cell"] = np.floor((work.LAT_WGS84 - SOUTH) / GRID_SIZE).astype(int)
    work["lon_cell"] = np.floor((work.LONG_WGS84 - WEST) / GRID_SIZE).astype(int)
    # Include points exactly on the north/east screen edges in the last cell.
    work["lat_cell"] = work.lat_cell.clip(0, round((NORTH - SOUTH) / GRID_SIZE) - 1)
    work["lon_cell"] = work.lon_cell.clip(0, round((EAST - WEST) / GRID_SIZE) - 1)
    keys = (["STATUS"] if by_status else []) + ["lat_cell", "lon_cell"]
    counts = work.groupby(keys).size().rename("records").reset_index()
    counts["latitude"] = SOUTH + (counts.lat_cell + 0.5) * GRID_SIZE
    counts["longitude"] = WEST + (counts.lon_cell + 0.5) * GRID_SIZE
    assert counts.records.sum() == len(data)
    return counts


def make_base_map(title, subtitle, details, stats):
    m = folium.Map(location=[43.70, -79.38], zoom_start=11,
                   min_zoom=9, max_zoom=16, tiles=None,
                   control_scale=True, prefer_canvas=True)
    # With tiles=None, Folium does not infer Leaflet's limits from a TileLayer.
    # MarkerCluster requires an explicit finite map maxZoom.
    m.options["minZoom"] = 9
    m.options["maxZoom"] = 16
    OpenFreeMapBasemap().add_to(m)
    m.fit_bounds([[43.58, -79.63], [43.85, -79.11]], padding=(5, 5))
    # These short HTML panels provide context that remains visible while panning.
    panel = f"""
    <style>
      body {{ font-family: Arial, sans-serif; }}
      .map-heading {{position:fixed;top:18px;left:60px;z-index:999;
        width:410px;max-width:calc(100vw - 150px);background:rgba(255,255,255,.96);
        border:1px solid #dde4e7;border-radius:12px;padding:17px 20px;
        box-shadow:0 3px 16px #102b3a20;color:#17323d;}}
      .map-heading h1 {{font-size:23px;margin:7px 0 6px;font-weight:700;}}
      .map-heading p {{font-size:13px;line-height:1.5;margin:5px 0;}}
      .map-kicker {{font-size:10px;font-weight:700;letter-spacing:1.7px;color:#007c91;}}
      .map-note {{position:fixed;bottom:28px;left:18px;z-index:999;
        width:390px;max-width:calc(100vw - 70px);background:rgba(255,255,255,.95);
        padding:12px 15px;border-radius:9px;border:1px solid #dde4e7;
        color:#24414e;font-size:11px;line-height:1.5;}}
      .record-badge {{box-sizing:border-box;display:flex;align-items:center;
        justify-content:center;border:2px solid white;border-radius:50%;
        color:white;font:bold 11px Arial;box-shadow:0 1px 4px #0006;}}
      .record-icon {{background:transparent;border:0;}}
      .leaflet-control-layers {{font:12px Arial;line-height:1.8;padding:10px;}}
      .map-heading a,.map-note a {{color:#007c91;}}
      .map-note summary {{cursor:pointer;color:#007c91;margin-top:4px;}}
      @media (max-width:600px) {{
        .map-heading {{left:52px;top:10px;width:calc(100vw - 65px);max-width:none;
          box-sizing:border-box;padding:10px 12px;}}
        .map-heading h1 {{font-size:19px;margin:5px 0;}}
        .map-heading p {{font-size:11px;line-height:1.4;margin:4px 0;}}
        .map-note {{left:8px;bottom:24px;width:calc(100vw - 16px);max-width:none;
          box-sizing:border-box;padding:8px 10px;font-size:10px;}}
        .leaflet-top.leaflet-right {{top:225px;}}
        .heat-legend {{bottom:120px!important;right:8px!important;
          width:180px!important;padding:10px!important;font-size:10px!important;}}
      }}
    </style>
    <section class="map-heading">
      <div class="map-kicker">COMP309 / REINALDO / TORONTO</div>
      <h1>{title}</h1><p>{subtitle}</p><p>{details}</p>
      <p style="font-size:11px"><a href="index.html">Map guide</a> &nbsp;·&nbsp;
        <a href="bicycle_theft_heatmap.html">Heatmap</a> &nbsp;·&nbsp;
        <a href="recovery_status_map.html">Status map</a></p>
    </section>
    <aside class="map-note"><b>Approximate, privacy-protected locations.</b><br>
      Reported counts do not measure theft risk or recovery probability.
      <details><summary>Privacy, status and source notes</summary>
      Police coordinates are deliberately offset to nearby road intersections for privacy.
      Records with RECOVERED status show theft occurrence locations, not necessarily recovery locations.<br>
      Data: <a href="{TPS_SOURCE}" target="_blank" rel="noopener">Toronto Police Service Open Data</a>.
      All years in the source snapshot. Internet is needed for map assets and basemap tiles.
      </details></aside>
    <div id="basemap-warning" hidden style="position:fixed;top:8px;right:8px;
      z-index:1100;background:#fff0d8;border:1px solid #bb7919;padding:10px;
      max-width:300px;font:12px Arial;">Basemap unavailable: check internet/WebGL.
      The offline presentation PNGs are available in the Map guide.</div>
    <script type="application/json" id="map-data-summary">{json.dumps(stats)}</script>
    """
    m.get_root().html.add_child(folium.Element(panel))
    return m


def build_heatmap(locations, stats):
    count = int(locations.records.sum())
    m = make_base_map(
        "Bicycle theft heatmap",
        f"{count:,} valid reported bicycle records · all recovery statuses",
        f"{len(locations):,} public coordinate pairs, weighted by their record counts.<br>"
        "Drag to explore; use + / − to zoom. No records were sampled.", stats)
    HeatMap(locations[["LAT_WGS84", "LONG_WGS84", "records"]].values.tolist(),
            name="Reported bicycle record density", radius=19, blur=16,
            max_zoom=11, min_opacity=0.20,
            max=float(locations.records.max()),
            gradient={0.15: "#2c7bb6", 0.4: "#abd9e9", 0.6: "#ffffbf",
                      0.8: "#fdae61", 1.0: "#d7191c"}).add_to(m)
    legend = """<div class="heat-legend" style="position:fixed;right:18px;bottom:120px;z-index:999;
      background:white;padding:14px 18px;border-radius:9px;box-shadow:0 2px 10px #0002;
      font:12px Arial;color:#17323d;width:220px;">
      <b>RELATIVE REPORTED DENSITY</b><div style="margin:9px 0 5px;height:11px;
      background:linear-gradient(to right,#2c7bb6,#abd9e9,#ffffbf,#fdae61,#d7191c);"></div>
      <span>Lower</span><span style="float:right">Higher</span><br>
      <small>Smoothed intensity changes with zoom.</small></div>"""
    m.get_root().html.add_child(folium.Element(legend))
    m.save(MAPS / "bicycle_theft_heatmap.html")


def cluster_icon(color):
    # Sum recordCount, so cluster numbers mean bicycle records, not grid cells.
    return """function(cluster) {
      var total = 0;
      cluster.getAllChildMarkers().forEach(function(marker) {
        total += marker.options.recordCount;
      });
      return L.divIcon({
        html: '<div class="record-badge" style="width:48px;height:48px;background:COLOR">'
              + total.toLocaleString() + '</div>',
        className: 'record-icon', iconSize: [48,48], iconAnchor: [24,24]
      });
    }""".replace("COLOR", color)


def build_status_map(grid, stats):
    total = int(grid.records.sum())
    m = make_base_map(
        "Recovery status map",
        f"{total:,} valid STOLEN / RECOVERED records · {stats['valid_unknown']:,} UNKNOWN omitted",
        "Two colour-coded layers; toggle either in the top-right corner.<br>"
        "Numbers = bicycle records. Click clusters to zoom; click cells for counts.<br>"
        "Cells are 0.005° (about 0.40 × 0.56 km), shown at their centres.", stats)
    for status, color in STATUS_COLORS.items():
        part = grid.loc[grid.STATUS == status]
        label = f'<span style="color:{color};font-weight:bold">{status} — {part.records.sum():,} records</span>'
        cluster = MarkerCluster(name=label, icon_create_function=cluster_icon(color),
                                options={"chunkedLoading": True, "maxClusterRadius": 45,
                                         "disableClusteringAtZoom": 15,
                                         "showCoverageOnHover": False}).add_to(m)
        for row in part.itertuples(index=False):
            size = min(40, int(24 + 2 * math.log1p(row.records)))
            # Different anchors keep the two status badges side by side at a shared cell.
            anchor_x = size if status == "STOLEN" else 0
            icon = folium.DivIcon(
                html=f'<div class="record-badge" style="background:{color};width:{size}px;height:{size}px">{row.records}</div>',
                class_name="record-icon", icon_size=(size, size), icon_anchor=(anchor_x, size // 2))
            popup = (f"<b>{status}</b><br>{row.records:,} reported bicycle records in this cell.<br>"
                     f"Cell centre: {row.latitude:.4f}, {row.longitude:.4f}<br>"
                     "Display is aggregated, not a precise incident address.<br>"
                     "RECOVERED refers to record status, not the recovery location.")
            folium.Marker([row.latitude, row.longitude], icon=icon,
                          popup=folium.Popup(popup, max_width=300),
                          tooltip=f"{status}: {row.records:,} records in cell",
                          **{"recordCount": int(row.records)}).add_to(cluster)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(MAPS / "recovery_status_map.html")


def grid_image_data(grid):
    nlat = int(round((NORTH - SOUTH) / GRID_SIZE))
    nlon = int(round((EAST - WEST) / GRID_SIZE))
    image = np.zeros((nlat, nlon))
    for row in grid.itertuples(index=False):
        if 0 <= row.lat_cell < nlat and 0 <= row.lon_cell < nlon:
            image[row.lat_cell, row.lon_cell] += row.records
    assert int(image.sum()) == int(grid.records.sum())
    return np.ma.masked_equal(image, 0)


def draw_grid(ax, grid, cmap):
    data = grid_image_data(grid)
    artist = ax.imshow(data, origin="lower", extent=(WEST, EAST, SOUTH, NORTH),
                       cmap=cmap, norm=LogNorm(vmin=1, vmax=max(2, int(data.max()))),
                       interpolation="nearest", aspect=1 / math.cos(math.radians(43.7)))
    ax.set(xlabel="Longitude (WGS84)", ylabel="Latitude (WGS84)")
    ax.grid(alpha=0.15)
    ax.set_facecolor("#f1f4f6")
    return artist


def save_presentation_images(all_grid, status_grid, stats):
    """Static geographic summaries, clearly labelled; these are not HTML screenshots."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(11, 7.4))
    artist = draw_grid(ax, all_grid, "YlOrRd")
    fig.colorbar(artist, ax=ax, shrink=0.8, label="Reported bicycle records per 0.005° cell (log colour scale)")
    ax.set_title(f"Bicycle theft records in Toronto\n{stats['valid_rows']:,} valid records · all statuses", pad=13)
    fig.text(0.06, 0.025,
             "Static grid summary, without a street basemap. Approximate privacy-protected police locations.\n"
             "Counts are records, not exposure-adjusted theft risk. Data: Toronto Police Service Open Data.", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(MAPS / "bicycle_theft_heatmap_presentation.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, status, cmap in zip(axes, STATUS_COLORS, ["Reds", "Blues"]):
        part = status_grid.loc[status_grid.STATUS == status]
        artist = draw_grid(ax, part, cmap)
        ax.set_title(f"{status}: {int(part.records.sum()):,} records")
        fig.colorbar(artist, ax=ax, shrink=0.72, label="Records per cell (log scale)")
    fig.suptitle("Theft occurrence locations by recovery status", fontsize=17)
    fig.text(0.04, 0.025,
             "Static summaries; panels have separate count scales. 0.005° cells; no sampling.\n"
             "RECOVERED is status, not recovery location. Approximate TPS coordinates. Density does not measure risk or recovery probability.", fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(MAPS / "recovery_status_presentation.png", dpi=250)
    plt.close(fig)


def update_section(path, section):
    text = path.read_text(encoding="utf-8")
    block = f"{BEGIN}\n{section.strip()}\n{END}"
    if BEGIN in text:
        before, rest = text.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def write_documentation(stats, valid):
    top = valid.NEIGHBOURHOOD_158.value_counts().head(3)
    examples = "; ".join(f"{name}: {int(count):,}" for name, count in top.items())
    section = f"""## Interactive geographic visualization with Folium

The separate `Reinaldo_Folium_Maps.py` script uses `LAT_WGS84` and `LONG_WGS84` from the same original CSV. It is descriptive exploration of the complete source snapshot, independent of model training, thresholds and testing. The previous Python files, machine-learning results, predictions and eleven PNG charts remain unchanged.

**Coordinate validation.** Values are converted to numeric and checked for missing/non-numeric values, non-finite numbers, world latitude/longitude ranges, zero coordinates and a broad Toronto plausibility box (latitude {SOUTH}–{NORTH}, longitude {WEST}–{EAST}). This box is not an exact city-boundary polygon. Of {stats['source_rows']:,} source records, **{stats['excluded_rows']:,} are excluded**, all with (0, 0); there are no missing/non-numeric/non-finite values in this file. **{stats['valid_rows']:,} records remain: {stats['valid_stolen']:,} STOLEN, {stats['valid_recovered']:,} RECOVERED and {stats['valid_unknown']:,} UNKNOWN.** Excluded records comprise 348 STOLEN, 5 RECOVERED and 16 UNKNOWN. These geographic exclusions do not change the existing classification dataset or scores.

**Bicycle Theft Heatmap.** `maps/bicycle_theft_heatmap.html` includes every valid record, including UNKNOWN because its purpose is reported-theft distribution. Identical public coordinates are grouped into **{stats['heatmap_locations']:,} locations**, weighted by record counts. There is no sampling. HeatMap smoothing provides relative density; colour depends on zoom, radius and smoothing and is not an absolute risk scale. Each bicycle row contributes once; multiple bicycles from one police event can contribute several records.

**Recovery Status Map.** `maps/recovery_status_map.html` displays **{stats['status_rows']:,} STOLEN/RECOVERED records** in separate red and teal layers. The {stats['valid_unknown']:,} valid UNKNOWN records are omitted only from this status comparison. Fixed 0.005° cells (about 0.56 km north-south × 0.40 km east-west near Toronto) reduce the display to **{stats['status_grid_markers']:,} status/cell markers**. MarkerCluster combines nearby cells while zoomed out. Its custom labels sum bicycle record counts, rather than counting cells. Clicking a cell shows its status and count. Cell markers appear at cell centres, not exact addresses. Both status layers can be toggled; no class balancing or sampling is applied.

**Interpretation.** Using the source's neighbourhood labels after coordinate filtering, the three largest reported-record counts are {examples}. These are descriptive counts for this snapshot. STOLEN dominates the status map because recorded recovery is rare. RECOVERED points show the **theft occurrence locations of records marked recovered**, not necessarily where police found the bicycles. Neither concentrations nor recovered-marker counts establish higher theft risk or a higher probability of recovery. Bicycle exposure, parking/use, reporting practices, years covered and outcome follow-up differ; no exposure denominator or causal analysis is available.

**Privacy and source caveat.** [Toronto Police Service's official bicycle-theft layer documentation]({TPS_SOURCE}) explains that locations are deliberately moved to nearby road intersections to protect privacy. They are approximate and must not be attributed to a specific address or person. Aggregation adds further display generalization. [Folium HeatMap](https://python-visualization.github.io/folium/latest/user_guide/plugins/heatmap.html) and [MarkerCluster](https://python-visualization.github.io/folium/latest/user_guide/plugins/marker_cluster.html) documentation describe the mapping tools used.

**Presentation and reproduction.** Open `maps/index.html` in a browser. The two `*_presentation.png` images are representative static grid summaries without a street basemap, not screenshots of the interactive maps. Each status PNG panel has its own labelled count scale. HTML maps need internet for Leaflet/plugin assets and basemap tiles; PNG summaries work offline. Run the map script using the existing comp309 interpreter. It writes an audit summary, rejected-coordinate rows and aggregate count CSVs, checks count conservation and verifies the included dataset hash. No model is refitted. If the original analysis script later regenerates this report, rerun the map script to restore this section.

**Basemap repair.** The former `tile.openstreetmap.org` raster layer displayed HTTP 403 Access Blocked in Microsoft Edge when opened as a local file. It has been replaced with **OpenFreeMap Positron**, using the provider's documented MapLibre/Leaflet integration. [OpenFreeMap](https://openfreemap.org/) permits public-instance use without registration or API keys, with visible OpenMapTiles/OpenStreetMap attribution. [CARTO's current terms](https://www.carto.com/legal/basemap-terms/) require a key, so keyless CARTO was not used. No request headers are spoofed, and no proxies or access-control workarounds are used. The basemap needs internet and WebGL; the provider offers no uptime guarantee. All original map counts, heat weights, overlay colours, cluster behaviour, legends and privacy notices are retained.

**Short map presentation script.** “I added two Folium maps to my independent contribution. I removed 369 invalid zero-coordinate records. The heatmap uses all 41,042 valid bicycle records. The status map separates stolen and recovered records, using grid aggregation and weighted clusters to keep the display responsive. Police locations are approximate and privacy-protected. These maps describe reported records; they do not directly measure theft risk or the chance of recovery.”
"""
    (MAPS / "Map_Methodology.md").write_text(section, encoding="utf-8")
    update_section(HERE / "Reinaldo_Model_Report.md", section)



def write_index(stats):
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Reinaldo — COMP309 bicycle theft maps</title>
    <style>body{{margin:0;background:#f1f5f7;color:#193743;font:16px/1.6 Arial}}
    main{{max-width:980px;margin:50px auto;padding:0 24px}}h1{{font-size:36px;line-height:1.2}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:22px}}
    article{{background:white;padding:25px;border-radius:14px;border:1px solid #d8e2e7}}
    a{{color:#007c91}}.button{{display:inline-block;color:white;background:#007c91;
    border-radius:7px;padding:10px 16px;text-decoration:none}}img{{width:100%;border-radius:8px}}
    small{{color:#526c76}}.kicker{{color:#007c91;letter-spacing:2px;font-size:12px}}</style></head>
    <body><main><div class="kicker">COMP309 · GROUP PROJECT #2 · REINALDO</div>
    <h1>Toronto bicycle theft maps</h1>
    <p>Explore the geographic distribution of reported bicycle records and their recovery status.</p>
    <p><b>Basemap: OpenFreeMap Positron.</b> Properly attributed vector maps; no API key.
    Internet and WebGL required. The blocked OpenStreetMap public tile endpoint is no longer used.</p>
    <p><b>{stats['valid_rows']:,}</b> valid geographic records · <b>{stats['excluded_rows']:,}</b> excluded zero-coordinate records · all years in source snapshot</p>
    <div class="cards"><article><h2>Bicycle theft heatmap</h2>
    <p>All valid records, including UNKNOWN status. Weighted locations show relative reported density.</p>
    <a class="button" href="bicycle_theft_heatmap.html">Open interactive heatmap →</a>
    <p><a href="bicycle_theft_heatmap_presentation.png">Presentation PNG</a></p>
    <p><a href="package_heatmap_preview.jpg">Packaged map browser preview</a></p>
    <img src="bicycle_theft_heatmap_presentation.png" alt="Static grid density summary"></article>
    <article><h2>Recovery status map</h2><p>STOLEN and RECOVERED layers with record-weighted clusters and aggregated cell counts.</p>
    <a class="button" href="recovery_status_map.html">Open interactive status map →</a>
    <p><a href="recovery_status_presentation.png">Presentation PNG</a></p>
    <p><a href="package_status_preview.jpg">Packaged map browser preview</a></p>
    <img src="recovery_status_presentation.png" alt="Static status grid summaries"></article></div>
    <h2>Read the maps carefully</h2><p>Police coordinates are approximate and deliberately displaced for privacy.
    Dense reporting does not automatically mean greater theft risk or recovery probability.
    RECOVERED points refer to theft occurrence locations, not necessarily recovery locations.</p>
    <p>These are bicycle-record counts, not unique event counts. No records are sampled.
    HTML maps require internet for map assets and basemap tiles. PNG summaries work offline.</p>
    <small>Data: <a href="{TPS_SOURCE}">Toronto Police Service Open Data</a>.
    Methodology and measured exclusions: <a href="Map_Methodology.md">Map_Methodology.md</a>.</small>
    </main></body></html>"""
    (MAPS / "index.html").write_text(page, encoding="utf-8")


def main(dataset=None):
    MAPS.mkdir(exist_ok=True)
    protected = verify_preserved_files()
    if dataset is None:
        files = sorted((HERE / "data").glob("Bicycle_Thefts_Open_Data*.csv"))
        if len(files) != 1:
            raise FileNotFoundError("Expected one bicycle CSV; supply --dataset explicitly.")
        dataset = files[0]
    raw = pd.read_csv(dataset, low_memory=False)
    valid, audit = validate_coordinates(raw)
    audit[audit.coordinate_check != "valid"].to_csv(MAPS / "excluded_coordinates.csv", index=False)
    validation_counts = audit.groupby(["coordinate_check", "STATUS"]).size().rename("records").reset_index()
    validation_counts.to_csv(MAPS / "coordinate_validation_counts.csv", index=False)
    locations = valid.groupby(["LAT_WGS84", "LONG_WGS84"]).size().rename("records").reset_index()
    binary = valid[valid.STATUS.isin(STATUS_COLORS)].copy()
    grid = aggregate_grid(binary, by_status=True)
    all_grid = aggregate_grid(valid)
    assert locations.records.sum() == len(valid)
    locations.to_csv(MAPS / "heatmap_locations.csv", index=False)
    grid.to_csv(MAPS / "status_grid_counts.csv", index=False)
    all_grid.to_csv(MAPS / "all_status_grid_counts.csv", index=False)
    stats = {"source_rows": len(raw), "valid_rows": len(valid), "excluded_rows": len(raw) - len(valid),
             "valid_stolen": int((valid.STATUS == "STOLEN").sum()),
             "valid_recovered": int((valid.STATUS == "RECOVERED").sum()),
             "valid_unknown": int((valid.STATUS == "UNKNOWN").sum()),
             "heatmap_locations": len(locations), "status_rows": len(binary),
             "status_grid_markers": len(grid), "all_status_grid_cells": len(all_grid),
             "validation_reasons": audit.coordinate_check.value_counts().to_dict(),
             "bbox": {"south": SOUTH, "north": NORTH, "west": WEST, "east": EAST},
             "grid_degrees": GRID_SIZE, "sampled": False,
             "count_unit": "bicycle dataset rows, not unique events",
             "dataset": "data/" + Path(dataset).name, "dataset_sha256": digest(Path(dataset)),
             "folium_version": folium.__version__,
             "basemap_provider": "OpenFreeMap Positron", "basemap_style": BASEMAP_STYLE,
             "created_at_local": datetime.now().astimezone().isoformat(), "tps_documentation": TPS_SOURCE}
    write_json(MAPS / "map_summary.json", stats)
    build_heatmap(locations, stats)
    build_status_map(grid, stats)
    save_presentation_images(all_grid, grid, stats)
    write_documentation(stats, valid)
    write_index(stats)
    verify_preserved_files()
    write_json(MAPS / "preservation_check.json", {"passed": True, "protected_files_checked": protected,
               "dataset_unchanged": True, "models_refitted": False,
               "intentional_updates": ["Reinaldo_Model_Report.md"]})
    message = (f"Python: active Python environment\nFolium: {folium.__version__}\n"
               f"Source: {len(raw):,}; valid: {len(valid):,}; excluded: {len(raw)-len(valid):,}\n"
               f"Heatmap: {len(locations):,} weighted locations; status map: {len(grid):,} grid/status markers\n"
               f"Preserved original files: {protected}\nMaps and presentation PNGs saved in: maps/\n")
    (MAPS / "map_execution_log.txt").write_text(message, encoding="utf-8")
    print(message)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Optional original CSV path")
    main(parser.parse_args().dataset)
