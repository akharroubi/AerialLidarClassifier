"""LAS fixtures with a coordinate reference system, for the tests.

Legacy LAS files (1.0 to 1.3, point formats 0 to 5) store their CRS as
GeoTIFF keys in three LASF_Projection records. The records are built here
by hand, so the fixtures need neither pyproj nor GDAL.
"""
import struct

import numpy as np

PROJECTION = "LASF_Projection"
DIRECTORY, DOUBLES, ASCII, WKT = 34735, 34736, 34737, 2112

# GeoTIFF keys as (key, value) for values stored in the directory, or
# (key, record, count, offset) for values stored in another record.
UTM31N = [(1024, 1), (1025, 1), (3072, 32631), (3076, 9001)]
UTM31N_VERTICAL_UNIT = UTM31N + [(4099, 9001)]
UTM31N_NAVD88 = UTM31N + [(4096, 5703), (4099, 9001)]
NEW_YORK_FTUS = [(1024, 1), (1025, 1), (3072, 2263), (3076, 9003)]
NEW_YORK_FTUS_METRE_HEIGHTS = NEW_YORK_FTUS + [(4099, 9001)]
NEW_YORK_FTUS_NAVD88_FTUS = NEW_YORK_FTUS + [(4096, 6360), (4099, 9003)]
# A projected CRS with a code no registry knows: declared, not readable.
UNKNOWN_PROJECTED = [(1024, 1), (3072, 1000)]
# Keys that declare no CRS at all (raster type only).
NO_CRS_KEYS = [(1025, 1)]
# Local coordinates: "projected" without a definition, with their unit.
LOCAL_FEET = [(1024, 1), (3072, 32767), (3076, 9002)]
LOCAL_METRES = [(1024, 1), (3072, 32767), (3076, 9001)]
# A transverse Mercator defined by its parameters (central meridian 4.5,
# scale 0.9999, false easting 200 km), as some software writes a CRS it has
# no code for.
CUSTOM_TM_ASCII = b"Custom TM|GCS WGS 84|"
CUSTOM_TM_DOUBLES = struct.pack("<5d", 4.5, 0.0, 0.9999, 200000.0, 0.0)
CUSTOM_TM = [(1024, 1), (1026, ASCII, 10, 0), (2048, 4326), (2049, ASCII, 11, 10),
             (3072, 32767), (3074, 32767), (3075, 1), (3076, 9001),
             (3088, DOUBLES, 1, 0), (3089, DOUBLES, 1, 1), (3092, DOUBLES, 1, 2),
             (3082, DOUBLES, 1, 3), (3083, DOUBLES, 1, 4)]


# One projected CRS with three axes (EPSG:2263 promoted to 3D, WKT2):
# easting and northing in US survey feet, ellipsoidal height in metres.
WKT2_FTUS_GRID_METRE_HEIGHTS = (
    'PROJCRS["NAD83 / New York Long Island (ftUS)",BASEGEOGCRS["NAD83",'
    'DATUM["North American Datum 1983",ELLIPSOID["GRS 1980",6378137,298.257222101,'
    'LENGTHUNIT["metre",1]],ID["EPSG",6269]],PRIMEM["Greenwich",0,'
    'ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8901]]],'
    'CONVERSION["SPCS83 New York Long Island zone (US survey foot)",'
    'METHOD["Lambert Conic Conformal (2SP)",ID["EPSG",9802]],'
    'PARAMETER["Latitude of false origin",40.1666666666667,'
    'ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8821]],'
    'PARAMETER["Longitude of false origin",-74,ANGLEUNIT["degree",0.0174532925199433],'
    'ID["EPSG",8822]],PARAMETER["Latitude of 1st standard parallel",41.0333333333333,'
    'ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8823]],'
    'PARAMETER["Latitude of 2nd standard parallel",40.6666666666667,'
    'ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8824]],'
    'PARAMETER["Easting at false origin",984250,'
    'LENGTHUNIT["US survey foot",0.304800609601219],ID["EPSG",8826]],'
    'PARAMETER["Northing at false origin",0,'
    'LENGTHUNIT["US survey foot",0.304800609601219],ID["EPSG",8827]],ID["EPSG",15345]],'
    'CS[Cartesian,3],AXIS["easting (X)",east,ORDER[1],'
    'LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]],'
    'AXIS["northing (Y)",north,ORDER[2],'
    'LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]],'
    'AXIS["ellipsoidal height (h)",up,ORDER[3],LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
    'REMARK["Promoted to 3D from EPSG:2263"]]'
)


def geokey_directory(keys):
    """Payload of the GeoKeyDirectory record (34735) for ``keys``."""
    entries = [(key[0], 0, 1, key[1]) if len(key) == 2 else tuple(key)
               for key in sorted(keys)]
    return struct.pack("<4H", 1, 1, 0, len(entries)) + b"".join(
        struct.pack("<4H", *entry) for entry in entries)


def geotiff_records(laspy, keys, doubles=b"", ascii_params=b""):
    """The LASF_Projection records of a legacy file with these keys."""
    records = [laspy.VLR(user_id=PROJECTION, record_id=DIRECTORY,
                         description="GeoTIFF GeoKeyDirectoryTag",
                         record_data=geokey_directory(keys))]
    if doubles:
        records.append(laspy.VLR(user_id=PROJECTION, record_id=DOUBLES,
                                 description="GeoTIFF GeoDoubleParamsTag", record_data=doubles))
    if ascii_params:
        records.append(laspy.VLR(user_id=PROJECTION, record_id=ASCII,
                                 description="GeoTIFF GeoAsciiParamsTag", record_data=ascii_params))
    return records


def legacy_cloud(laspy, keys=None, doubles=b"", ascii_params=b"", point_format=3, version="1.2",
                 count=30, wkt=None, wkt_bit=False):
    """A small legacy cloud on a slope near (500000, 5600000), with the CRS
    records asked for, an unrelated record and distinct attributes."""
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.scales = [.01, .01, .01]
    header.offsets = [500000., 5600000., 100.]
    header.vlrs.append(laspy.VLR(user_id="Survey", record_id=7, description="Unrelated record",
                                 record_data=b"keep-these-bytes"))
    if keys is not None:
        header.vlrs.extend(geotiff_records(laspy, keys, doubles, ascii_params))
    if wkt:
        header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(wkt))
    if wkt_bit:
        header.global_encoding.wkt = True
    cloud = laspy.LasData(header)
    cloud.points = laspy.ScaleAwarePointRecord.zeros(count, header=header)
    index = np.arange(count)
    cloud.X = (index % 6) * 200
    cloud.Y = (index // 6) * 200
    cloud.Z = (index % 6) * 20 + (index // 6) * 10
    cloud.intensity = index + 1000
    cloud.classification = np.resize([2, 5, 12], count).astype(np.uint8)
    cloud.return_number = np.ones(count, dtype=np.uint8)
    cloud.number_of_returns = np.ones(count, dtype=np.uint8)
    if "scan_angle_rank" in cloud.point_format.dimension_names:
        cloud.scan_angle_rank = (index % 21) - 10
    cloud.point_source_id = index + 300
    if "gps_time" in cloud.point_format.dimension_names:
        cloud.gps_time = index + 100000.25
    if "red" in cloud.point_format.dimension_names:
        cloud.red, cloud.green, cloud.blue = index + 100, index + 200, index + 300
    return cloud


def projection_ids(header):
    """Record ids of the LASF_Projection records of a header, sorted."""
    records = list(header.vlrs) + list(getattr(header, "evlrs", None) or [])
    return sorted(int(record.record_id) for record in records if record.user_id == PROJECTION)


def other_records(header):
    """Every record that is neither a CRS record nor one the plugin writes
    or laspy rewrites (extra bytes, LASzip), as comparable tuples."""
    records = list(header.vlrs) + list(getattr(header, "evlrs", None) or [])
    return sorted((record.user_id, int(record.record_id), record.description,
                   bytes(record.record_data_bytes())) for record in records
                  if record.user_id not in (PROJECTION, "AerialLiDAR", "laszip encoded")
                  and not (record.user_id == "LASF_Spec" and int(record.record_id) == 4))


def wkt_of(header):
    """Text of the WKT coordinate system record of a header, or ""."""
    for record in list(header.vlrs) + list(getattr(header, "evlrs", None) or []):
        if record.user_id == PROJECTION and int(record.record_id) == WKT:
            return bytes(record.record_data_bytes()).decode("utf-8").rstrip("\x00")
    return ""
