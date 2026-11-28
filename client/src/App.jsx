import React, { useState } from "react";
import { Overview, When, Where, Bikes, Recovery } from "./pages.jsx";
import { Cleaning, Statistics } from "./analysis.jsx";
import MapPage from "./MapView.jsx";
import Models from "./Models.jsx";
import Experiments from "./Experiments.jsx";
import Predict from "./Predict.jsx";

// Tabs follow the order of the analysis: data -> cleaning -> exploration -> statistics -> models -> app
const TABS = [
  ["Overview", Overview], ["Cleaning", Cleaning], ["When", When], ["Where", Where], ["Map", MapPage],
  ["Bikes", Bikes], ["Recovery", Recovery], ["Statistics", Statistics], ["Models", Models],
  ["Experiments", Experiments], ["Predict", Predict],
];

function readTab() {
  const fromUrl = decodeURIComponent(window.location.hash.slice(1));
  if (TABS.some(([n]) => n === fromUrl)) return fromUrl;
  try { return localStorage.getItem("tab") || "Overview"; } catch { return "Overview"; }
}

export default function App() {
  // Open the tab named in the URL (e.g. /#Models), else the last tab used, else Overview
  const [tab, setTab] = useState(readTab);
  const choose = (t) => {
    setTab(t);
    try { localStorage.setItem("tab", t); } catch { /* storage blocked: still works */ }
    window.location.hash = t;
  };
  const Page = (TABS.find(([name]) => name === tab) ?? TABS[0])[1];

  return (
    <>
      <header>
        <h1>Toronto Bicycle Theft Explorer</h1>
        <p>Will a stolen bike be recovered? Cleaned data, statistics, every model we tested and a live prediction.</p>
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
