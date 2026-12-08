import React, { useState } from "react";
import { Overview, When, Where, Bikes, Recovery } from "./pages.jsx";
import MapPage from "./MapView.jsx";
import Models from "./Models.jsx";
import Predict from "./Predict.jsx";
import Hotspots from "./Hotspots.jsx";
import Team from "./Team.jsx";

const TABS = [
  ["Overview", Overview], ["When", When], ["Where", Where], ["Map", MapPage], ["Bikes", Bikes],
  ["Recovery", Recovery], ["Models", Models], ["Team & leakage", Team], ["Predict", Predict], ["Hotspots", Hotspots],
];

export default function App() {
  // Open the tab named in the URL (e.g. /#Models), else the last tab used, else Overview
  const [tab, setTab] = useState(() => {
    const fromUrl = decodeURIComponent(window.location.hash.slice(1));
    const saved = localStorage.getItem("tab");
    const known = (t) => TABS.some(([n]) => n === t);
    return known(fromUrl) ? fromUrl : known(saved) ? saved : "Overview";
  });
  const choose = (t) => { setTab(t); localStorage.setItem("tab", t); window.location.hash = t; };
  const Page = (TABS.find(([name]) => name === tab) ?? TABS[0])[1];

  return (
    <>
      <header>
        <h1>Toronto Bicycle Theft Explorer</h1>
        <p>
          Will a stolen bike be recovered, and where will bikes be stolen next month? Leak-free data, model results
          and live predictions from the Flask API.
        </p>
        <nav>
          {TABS.map(([name]) => (
            <button key={name} className={name === tab ? "active" : ""} onClick={() => choose(name)}>{name}</button>
          ))}
        </nav>
      </header>
      <main><Page /></main>
    </>
  );
}
