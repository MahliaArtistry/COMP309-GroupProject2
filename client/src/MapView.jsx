import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { Loader, Card, fmt } from "./components.jsx";
import { dash } from "./api.js";

const GREY = "#7f8c8d";
const RECOVERED = "#eb6834";   // recovered bikes in orange, as in the pipeline/ maps

function TheftMap({ pts }) {
  const el = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  const [showAll, setShowAll] = useState(true);
  const years = [...new Set(pts.year)].sort();
  const [year, setYear] = useState("all");

  // Create the map once
  useEffect(() => {
    const map = L.map(el.current, { preferCanvas: true }).setView([43.7, -79.4], 11);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors", maxZoom: 19,
    }).addTo(map);
    mapRef.current = map;
    return () => map.remove();
  }, []);

  // (Re)draw the dots whenever the filter changes. Points are sorted so recovered ones are drawn last.
  useEffect(() => {
    const map = mapRef.current;
    if (layerRef.current) layerRef.current.remove();
    const canvas = L.canvas({ padding: 0.3 });
    const group = L.layerGroup();
    for (let i = 0; i < pts.lat.length; i++) {
      const rec = pts.recovered[i] === 1;
      if (!rec && !showAll) continue;
      if (year !== "all" && pts.year[i] !== Number(year)) continue;
      const m = L.circleMarker([pts.lat[i], pts.lon[i]], {
        renderer: canvas, radius: rec ? 5 : 2.5, stroke: false,
        fillColor: rec ? RECOVERED : GREY, fillOpacity: rec ? 0.9 : 0.35,
      });
      m.on("click", () =>
        L.popup().setLatLng([pts.lat[i], pts.lon[i]]).setContent(
          `<b>${pts.hood[i]}</b><br/>${pts.premises[i]} · ${pts.type[i]}<br/>` +
          `Stolen in ${pts.year[i]}<br/>` +
          `<b style="color:${rec ? RECOVERED : GREY}">${rec ? "Recovered" : "Not recovered"}</b>`
        ).openOn(map));
      group.addLayer(m);
    }
    group.addTo(map);
    layerRef.current = group;
  }, [pts, showAll, year]);

  return (
    <>
      <div className="toolbar">
        <label>Year{" "}
          <select value={year} onChange={(e) => setYear(e.target.value)}>
            <option value="all">All years</option>
            {years.map((y) => <option key={y}>{y}</option>)}
          </select>
        </label>
        <label><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> Show not-recovered bikes</label>
        <span className="legend"><i style={{ background: GREY }} /> Not recovered</span>
        <span className="legend"><i style={{ background: RECOVERED }} /> Recovered</span>
      </div>
      <div ref={el} className="map" />
    </>
  );
}

// The three Folium maps made by the pipeline/ pipeline (steps 1, 7 and 8), served by Flask at /maps/<name>
const FOLIUM = [
  ["Thefts and recoveries", "thefts", "Heat map of thefts, neighbourhood circles and every recovered bike (step 1)."],
  ["Predicted recovery chance", "recovery", "The model's average predicted chance of recovery per neighbourhood, on the sealed test bikes (step 7)."],
  ["Hotspot forecast", "hotspots", "Next month's forecast number of thefts per neighbourhood (step 8, Poisson model)."],
];

function FoliumMaps() {
  const [i, setI] = useState(0);
  return (
    <Card wide title="Folium maps" note={FOLIUM[i][2] + " Made in Python with Folium; also saved in pipeline/outputs/maps/."}>
      <div className="toolbar">
        {FOLIUM.map(([label], k) => (
          <button key={label} className={"chip" + (k === i ? " active" : "")} onClick={() => setI(k)}>{label}</button>
        ))}
      </div>
      <iframe key={FOLIUM[i][1]} title={FOLIUM[i][0]} src={`/maps/${FOLIUM[i][1]}`} className="map folium" />
    </Card>
  );
}

export default function MapPage() {
  return (
    <div className="grid">
      <Loader path={dash("map")}>
        {(pts) => (
          <Card wide title={`Map of ${fmt(pts.lat.length)} bicycle thefts in Toronto (victim theft reports, 2014 to Aug 2026)`}
                note="Zoom, pan and click a dot to see its neighbourhood, premises, bike type, year and outcome. Police moved each location to the nearest intersection for privacy, which is why dots line up along streets.">
            <TheftMap pts={pts} />
          </Card>
        )}
      </Loader>
      <FoliumMaps />
    </div>
  );
}
