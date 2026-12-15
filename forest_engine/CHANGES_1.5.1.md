# Forest engine 1.5.1: changes from 1.5.0

Engine 1.5.1 is engine 1.5.0 with the corrections below, made after the
review of the plugin candidate 1.5.0. Only files of `plugin_ready/` changed.
The tree segmentation code (`port/`), its licences and the model files are
those of 1.5.0, byte for byte. Tree numbers, stems, diameters, heights,
crowns, rasters and stand figures of a run are those of 1.5.0, apart from the
corrections said here.

| Finding | What was wrong in 1.5.0 | What 1.5.1 does | File |
|---|---|---|---|
| FE01 | Adding the three result fields to the input made laspy copy the points through their scaled values. A scaled 64-bit extra field lost its last digits above 2^53 (9007199254740993 became 9007199254740992), in the result point cloud and in the caller's point cloud. | The result point cloud gets a copy of the header; every point field is copied as stored, chunk by chunk, and the three fields are added to the copy only. The caller's point cloud is not changed, also when the run is cancelled. | `forest_tools.py` `_write_laz` |
| FE02 | The records stored after the points of a LAS 1.4 file (EVLR) were not written, so a CRS stored there was lost. | They are written after the points, unchanged. | `forest_tools.py` `_write_laz` |
| FE04 (part) | Without pyproj, the GeoTIFF keys written into a LAS 1.2 or 1.3 file that had no CRS started with an empty entry, which QGIS cannot read. | The keys hold exactly the three entries (model type, raster type, projected CRS). | `crs_units.py` `write_crs` |
| FE06 | With a plot boundary and an area both given, the figures per hectare used the area given but the report said "plot boundary given". | The report says "area given; plot boundary selects stems". The figures are unchanged. | `forest_tools.py` `write_products` |
| FE07 | When a fork above breast height was corrected with the sections at breast height, the fit figures of the row (fit residual, arc coverage) still came from the replaced estimate, often 0. | The fit residual, arc coverage, diameter spread and point count of the row are those of the sections used. Diameter, quality, confidence and counting are unchanged. `tree_dbh` 0.2.1. | `tree_dbh/__init__.py` `_fix_forks` |
| FE12 | The last vertex of a stem circle was computed with sin(2 pi), which is not exactly 0, so some circles did not close exactly and GDAL called them invalid. | Every polygon ring written to the GeoPackage closes exactly. | `forest_products.py` `_wkb_polygon` |

Not changed in 1.5.1:

- How `crs_units.resolve` reads units from a CRS. A caller that knows the
  horizontal and vertical units passes them as `units=(horizontal,
  vertical)`, metres per unit; they are then used as given.
- A record after the points that was cut short (a damaged file): the engine
  receives the records as laspy read them and cannot see that one is short.
  That check needs the file itself.
- The CRS written into the rasters and the GeoPackage for a compound or
  custom CRS, the size of the rasters over a very wide extent, and the crown
  volume in the report.
