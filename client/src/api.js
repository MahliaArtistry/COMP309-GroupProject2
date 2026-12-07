// Every number in the app comes from the Flask API, which serves what the Python scripts calculated.
import { useEffect, useState } from "react";

// Download one endpoint once and keep the result, so switching tabs does not download it again.
const cache = {};

export function useApi(path) {
  const [state, setState] = useState({ data: cache[path] ?? null, error: null });

  useEffect(() => {
    if (cache[path]) return;
    let live = true;
    fetch(path)
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body.error || `Request failed (${r.status})`);
        return body;
      })
      .then((data) => {
        cache[path] = data;
        if (live) setState({ data, error: null });
      })
      .catch((e) => live && setState({ data: null, error: e.message }));
    return () => {
      live = false;
    };
  }, [path]);

  return state;
}

export async function predict(features) {
  const r = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(features),
  });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || "Prediction failed");
  return body;
}
