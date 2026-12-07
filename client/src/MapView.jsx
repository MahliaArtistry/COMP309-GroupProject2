import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { Loader, Card, fmt } from "./components.jsx";

const GREY = "#7f8c8d";
const GREEN = "#1e9e57";

function TheftMap({ pts }) {
  const el = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  const [showAll, setShowAll] = useState(true);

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
      const m = L.circleMarker([pts.lat[i], pts.lon[i]], {
        renderer: canvas, radius: rec ? 5 : 2.5, stroke: false,
        fillColor: rec ? GREEN : GREY, fillOpacity: rec ? 0.9 : 0.35,
      });
      m.on("click", () =>
        L.popup().setLatLng([pts.lat[i], pts.lon[i]]).setContent(
          `<b>${pts.hood[i]}</b><br/>${pts.premises[i]} · ${pts.bike_type[i]}<br/>` +
          `Cost: ${pts.cost[i] == null ? "unknown" : "$" + fmt(pts.cost[i])}<br/>` +
          `${pts.year[i]}, ${pts.hour[i]}:00<br/>` +
          `<b style="color:${rec ? GREEN : GREY}">${rec ? "Recovered" : "Not recovered"}</b>`
        ).openOn(map));
      group.addLayer(m);
    }
    group.addTo(map);
    layerRef.current = group;
  }, [pts, showAll]);

  return (
    <>
      <div className="toolbar">
        <label><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> Show not-recovered bikes</label>
        <span className="legend"><i style={{ background: GREY }} /> Not recovered</span>
        <span className="legend"><i style={{ background: GREEN }} /> Recovered</span>
      </div>
      <div ref={el} className="map" />
    </>
  );
}

// The three Folium maps made by src/Bicycle_Theft_Folium_Maps.py, served by Flask at /maps/...
const FOLIUM = [
  ["Theft heatmap", "map1_theft_heatmap.html", "Where thefts are most concentrated (red = most thefts)."],
  ["Recovered bikes", "map2_recovered_bikes.html", "Every recovered bike, grouped into clusters - click a cluster to zoom, a dot for details."],
  ["Neighbourhoods", "map3_neighbourhoods.html", "One circle per neighbourhood: size = number of thefts, colour = recovery rate (hover for details)."],
];

function FoliumMaps() {
  const [i, setI] = useState(0);
  return (
    <Card wide title="Folium maps" note={FOLIUM[i][2] + " Made in Python with Folium; also saved in outputs/maps/."}>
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
      <Loader path="/api/map">
        {(pts) => (
          <Card wide title={`Map of ${fmt(pts.lat.length)} bicycle thefts in Toronto`}
                note="Zoom, pan and click a dot to see its neighbourhood, premises, bike type, cost and outcome. Police moved each location to the nearest intersection for privacy, which is why dots line up along streets.">
            <TheftMap pts={pts} />
          </Card>
        )}
      </Loader>
      <FoliumMaps />
    </div>
  );
}
