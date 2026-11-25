# Package verification

## Portable execution

The staged portable copies of both `Reinaldo_ML_Analysis.py` and `Reinaldo_Folium_Maps.py` were actually executed using Python 3.12.16 in the existing comp309 environment. The full thirteen-candidate experiment completed. Independently compared model comparison tables, standard-threshold tables, saved test predictions and split assignments matched the original measured values (tolerance 1e-10 relative / 1e-12 absolute). The shared split remains 24,480 training / 8,154 validation / 8,123 test rows, including 75 recovered test bicycles.

The delivery retains the original saved result CSVs and all eleven original evaluation PNGs. Portability edits concern bundled input lookup, immutable-input checks, sanitized metadata, and package documentation/map preview links. Feature preparation, event splitting, estimators, parameters, thresholds, heat weights, marker colours and clustering options were not changed.

## Extracted maps and relative links

A preliminary ZIP was created and extracted to a separate folder. Its actual extracted files were served through a temporary local HTTP server and opened in a browser. The following were observed:

- The map guide loaded with its local presentation images.
- Its heatmap link opened the extracted heatmap. OpenFreeMap Positron's Toronto basemap and weighted heat overlay both rendered, without the previous 403 tile images.
- Heatmap zoom worked.
- The map's relative link opened the extracted recovery-status map. Both STOLEN and RECOVERED cluster layers rendered on the basemap, with both layer checkboxes selected.
- The relative return link opened the map guide, and the packaged status-preview link opened its local 1280 × 720 JPEG.
- No browser JavaScript errors were recorded during these two map loads.

The previews `maps/package_heatmap_preview.jpg` and `maps/package_status_preview.jpg` are actual screenshots of those extracted maps. They omit browser headers containing local file paths. The presentation PNGs remain separate static grid summaries. The maps were unchanged during final archive assembly; only the verification records, listing and checksums were added.

## Independent output audit

`verify_package.py` recomputes metrics from saved scores, checks the included dataset hash and row counts, event separation, geographic aggregation/HTML weights, OpenFreeMap configuration and finite zoom limits, local HTML links, images, portable text and absence of caches. Its actual pass/fail results are in `package_validation.json`. It can be rerun without fitting models.

`SHA256SUMS.txt` covers delivered files except itself and the timestamped `package_validation.json`, allowing the verifier to update that report. `PACKAGE_CONTENTS.txt` lists every ZIP member. ZIP CRC integrity and extraction are checked separately during packaging. The original project files and source dataset are also hash-checked outside this shared deliverable; they were not edited or deleted.

## Limits

External map assets, internet access and WebGL are required; OpenFreeMap availability is not guaranteed. The included snapshot is needed for exact reproduction. The models remain a college research experiment with low recovered-class precision/recall and limited positive examples; there is no serialized deployment model and no production-readiness claim.
