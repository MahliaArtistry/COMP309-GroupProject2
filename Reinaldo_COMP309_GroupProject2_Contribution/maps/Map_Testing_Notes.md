# Mapping validation included in this package

The final HTMLs use OpenFreeMap Positron through MapLibre GL/Leaflet, with explicit map zoom limits 9–16 required by MarkerCluster. OpenStreetMap public raster tiles are not requested.

The project repair was visually exercised in actual Microsoft Edge using local HTML files. The Toronto basemap and heatmap overlay rendered, and zooming/panning were observed. Both status colours rendered; toggling STOLEN hid/restored red clusters, and clicking the recovered cluster expanded it to finer detail. Older Edge captures are omitted from the shared ZIP because their browser headers contain local paths. Fresh previews of the extracted package are included as `package_heatmap_preview.jpg` and `package_status_preview.jpg`.

For this package, the data and overlay weights, finite map zoom limits, local links, HTML provider configuration and PNGs are independently checked by `verify_package.py`. Browser verification of the extracted package is recorded separately in `PACKAGE_VERIFICATION.md`. HTML requires internet/WebGL; static presentation PNGs do not use a basemap and work offline.
