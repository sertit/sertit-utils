# Migrating from sertit 1.x to 2.0

This guide covers the switch for code written against sertit 1.54.x. Two pivots
drive most of the work, plus a deps reorganisation and one module move:

1. **cloud paths**: `cloudpathlib` → `universal_pathlib` (UPath), and sertit no
   longer configures S3 access globally — each cloud path carries its own
   storage options
2. **raster backend**: `rioxarray` / `odc-geo` → `geoutils`

Everything else keeps its API. The full change list lives in
[CHANGES.md](https://github.com/sertit/sertit-utils/blob/main/CHANGES.md).

## Installation

```bash
# 1.x
pip install "sertit[rasters,dask]"

# 2.0
pip install "sertit[dask]"     # dask pulls in geo
pip install "sertit[geo]"      # geospatial only, no dask
```

- the base install no longer carries `geopandas`: it moved to the new
  `sertit[geo]` extra (geopandas, geoutils, rasterio, rioxarray, xdem)
- the base install now pulls `universal_pathlib` and `s3fs` (s3fs moved here
  from the dask extra)
- the `rasters` and `rasters_rio` extras are merged into `geo`
- `sertit[full]` (and `[dev]`) are kept: `full` now resolves to
  `arcpy, colorlog, dask, nearest_neighbors`, and `dask` pulls in `geo`
- drop direct `cloudpathlib` pins you only had for sertit: v2 does not use it
- `xarray-spatial` is dropped: the DEM/surface tools (`hillshade`, `slope`, ...)
  now go through `geoutils` / `xdem`
- Python >= 3.11 (unchanged since 1.54.6)

> Note: UPath-aware cloud raster reads need a `geoutils` release >= 0.3.0.
> Until it is on PyPI, install `geoutils` from git for cloud reads to work.

## Cloud paths: cloudpathlib → UPath

Three things changed at once:

- `AnyPath` now returns `UPath` objects (import unchanged:
  `from sertit import AnyPath`)
- sertit no longer injects its S3 settings anywhere at import time: cloud paths
  carry their own storage options
- `s3.S3Client` (the re-exported cloudpathlib client) is gone

For migration, cloudpathlib path objects are still accepted during 2.x: `AnyPath`
converts them to `UPath` with a deprecation warning, `path.is_path` and
`path.is_cloud_path` recognize them, and invalid inputs raise cloudpathlib's
`AnyPathTypeError` when cloudpathlib is installed. The conversion does not carry
storage options over: attach `s3_storage_options()` to the result or use the
scoped contexts above. The layer will be removed in a future release: pass `str`,
`pathlib` or `UPath` objects instead.

### cloudpathlib's path API is gone

`UPath` is pathlib-compatible: `.name`, `.drive`, `.parent`, `.joinpath`,
`.glob`, `.iterdir` all behave as before. What it does **not** have is
cloudpathlib's own members: `download_to()`, `.client`, `.bucket`, `.key` and
`generate_presigned_url()` raise `AttributeError`. The download maps to the new
`s3.download`:

```python
# 1.x
local = remote_path.download_to("/tmp/local")

# 2.0
from sertit.s3 import download

local = download(remote_path, "/tmp/local")  # streams to disk, file or folder
```

Also gone: cloudpathlib's local file cache. `UPath` cloud reads always go
through the network (s3fs does not cache objects on disk), so
`CLOUDPATHLIB_FORCE_OVERWRITE_FROM_CLOUD` and other cloudpathlib environment
variables are meaningless.

### Three ways to provide access

**1. Per-path storage options (recommended).** `s3.s3_storage_options()`
resolves sertit's configuration (defaults, then given arguments, then AWS
environment variables) into ready-to-use s3fs options:

```python
from sertit import AnyPath, rasters
from sertit.s3 import s3_storage_options

p = AnyPath(
    "s3://bucket/key.tif",
    **s3_storage_options(endpoint="s3.my-endpoint.fr", profile_name="my-profile"),
)
raster = rasters.read(p)
```

For an open-access bucket, add `no_sign_request=True`:

```python
p = AnyPath(
    "s3://public-bucket/key.tif",
    **s3_storage_options(endpoint="s3.public.example.org", no_sign_request=True),
)
```

For data stored behind Unistra's endpoint, `unistra.s3_storage_options()`
does the same, defaulting to Unistra's endpoint and the "unistra" profile
when one exists:

```python
from sertit import AnyPath
from sertit.unistra import s3_storage_options

p = AnyPath("s3://sertit-geodatastore/key.tif", **s3_storage_options())
```

**2. Standard AWS environment variables.** s3fs reads the botocore chain by
itself, so a bare `AnyPath("s3://...")` works when these are set:

```bash
export AWS_ENDPOINT_URL="https://s3.my-endpoint.fr"
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
# or: export AWS_PROFILE="my-profile"
```

**3. Contexts.** `s3.s3_env` (decorator), `s3.temp_s3` and
`unistra.unistra_s3` (context managers) now also export the resolved
configuration as the environment variables above **for their scope**, so bare
cloud paths keep working inside them:

```python
from sertit import AnyPath, rasters
from sertit.s3 import temp_s3

with temp_s3(endpoint="s3.my-endpoint.fr", profile_name="my-profile"):
    # no options needed on the path: AWS_* are exported for this scope
    raster = rasters.read(AnyPath("s3://bucket/key.tif"))
```

Anonymous access is the one thing the contexts cannot bridge (there is no
standard env var for it): carry explicit options with `s3_storage_options(
no_sign_request=True)`.

### Keep the UPath object around

Converting a cloud path to `str` drops its storage options. A cloud path given
as a plain string goes through GDAL instead of fsspec — `rasters.read` warns
about it:

```python
rasters.read(AnyPath("s3://bucket/key.tif", **s3_storage_options()))  # fsspec, with options
rasters.read("s3://bucket/key.tif")  # warns: prefer a UPath; goes through GDAL
```

### Multi-endpoint and multi-credential in one session

This is what per-path options buy you — sertit 1.x had a single global
configuration:

```python
from sertit import AnyPath, rasters, vectors
from sertit.s3 import s3_storage_options

aoi_path = AnyPath(
    "s3://bucket-a/aoi.geojson",
    **s3_storage_options(endpoint="a.example.org", profile_name="bucket-a"),
)
dem_path = AnyPath(
    "s3://bucket-b/dem.tif",
    **s3_storage_options(endpoint="b.example.org", profile_name="bucket-b"),
)

aoi = vectors.read(aoi_path)
dem = rasters.read(dem_path)
```

`vectors.read` applies each path's options to the GDAL config options in a
temporary environment (`s3.temp_gdal_config`) and restores the previous ones on
exit.

### Inside the s3 module

- `s3.define_s3_client(endpoint, profile_name, requester_pays, no_sign_request)`
  and `unistra.define_s3_client()` are kept as deprecated no-ops emitting a
  warning: nothing is configured globally anymore. The filesystem they used to
  build is public as `s3.define_s3_filesystem(...)`; `s3.temp_s3` still yields
  an `s3fs` filesystem. Note the deprecated functions do **not** make bare
  cloud paths work: they still carry no storage options and would fail against
  the default AWS endpoint — attach `s3_storage_options()` to them or use them
  inside the scoped contexts above
- `s3.s3_args()` / `s3.in_house_s3_configs()`: the in-house configs dict key
  `"cloudpathlib"` becomes `"s3fs"`, with s3fs's own argument names — notably
  `"profile"` instead of `"profile_name"` (which s3fs silently ignored)
- new: `s3.download(src, dst)` streams a cloud object to a local file
  (no full read in RAM)
- `UNISTRA_S3_ENPOINT` (the typo, deprecated since 1.42.1) is removed: use
  `UNISTRA_S3_ENDPOINT`

## Raster backend: rioxarray / odc-geo → geoutils

`rasters.read` now opens inputs with `geoutils.open_raster` and still returns
xarray. Behaviour worth knowing:

- cloud `UPath` inputs go through fsspec, with the storage options the path
  carries
- cloud paths given as `str` warn and go through GDAL (see above)
- `rasterio.Dataset` inputs are reopened from their file name (`ds.name`)
  through GDAL, instead of being read in memory
- for cloud inputs, the `source` encoding is the full URI (the fsspec channel
  reports it without the scheme)

### `size` → `shape` in `rasters.read`

```python
# 1.x
raster = rasters.read(path, size=(512, 512))

# 2.0 (conforms to geoutils)
raster = rasters.read(path, shape=(512, 512))
```

### `get_nodata_value_from_xr` is dropped

The nodata value is easier to reach with geoutils' accessor:

```python
# 1.x
nodata = rasters.get_nodata_value_from_xr(xds)

# 2.0
nodata = xds.rst.nodata
```

### No more `nodata` argument in `mask` and `crop`

```python
# 1.x
masked = rasters.mask(xds, shapes, nodata=-9999)

# 2.0
masked = rasters.mask(xds, shapes)
```

### `reproject` loses `dst_transform`, `gcps`, `rpcs`, `use_dask` and `ortho_path`

The first four are derived from the input DataArray itself (geoutils does the
work); `ortho_path` is dropped so that writing stays outside the function,
which keeps dask workflows in charge:

```python
# 1.x
out = rasters.reproject(src, ortho_path="out.tif")

# 2.0
out = rasters.reproject(src)
rasters.write(out, "out.tif")
```

### `merge_gtiff` renames

```python
# 1.x
rasters.merge_gtiff(crs_paths=[...], crs_merged_path="merged.tif")

# 2.0
rasters.merge_gtiff(rasters_paths=[...], merged_path="merged.tif")
```

Positional calls (`merge_gtiff(paths, out)`) keep working, and `merge_vrt`
keeps its 1.x argument names (`crs_paths`, `crs_merged_path`).

### `hillshade`: `zenith` → `altitude`

```python
# 1.x
shade = rasters.hillshade(dem, azimuth=315, zenith=45)

# 2.0 (altitude = 90 - zenith, as GDAL defines it)
shade = rasters.hillshade(dem, azimuth=315, altitude=45)
```

`zenith=` still works for now: it warns and is converted automatically.

### `geometry.buffer` and kwargs handling

Buffering now goes through `geoutils.Vector.buffer_metric`. Keyword arguments
the underlying function does not accept are **warned and dropped** instead of
raising (the new `misc.strip_kwargs` decorator; GDAL and pyogrio options are
passed through as-is, as in the rest of the ecosystem):

```python
# 1.x
buffered = geometry.buffer(gdf, 10, cap_style=1)  # passed through to geopandas

# 2.0
buffered = geometry.buffer(gdf, 10)  # geoutils; unknown kwargs warn and drop
```

## Archives moved to the `archives` module

Archive helpers left `files` and `path` for a dedicated module. The old
locations still work as deprecated wrappers, **removed in 2.1.0** — move your
imports now:

```python
files.extract_file         -> archives.extract_file
files.extract_files        -> archives.extract_files
files.read_archived_file   -> archives.read_archived_file
files.read_archived_xml    -> archives.read_archived_xml
files.read_archived_html   -> archives.read_archived_html
files.archive              -> archives.archive
files.add_to_zip           -> archives.add_to_zip
path.get_archived_file_list -> archives.get_archived_file_list
path.get_archived_path     -> archives.get_archived_path
path.get_archived_rio_path -> archives.get_archived_rio_path
```

## Cheat sheet

| 1.x                                | 2.0                                          |
| ---------------------------------- | -------------------------------------------- |
| `cloudpathlib[s3]` in base deps    | `universal_pathlib` + `s3fs` in base deps    |
| `geopandas` in base deps           | in `sertit[geo]`                             |
| `sertit[rasters]`, `[rasters_rio]` | `sertit[geo]`                                |
| `AnyPath` → cloudpathlib path      | `AnyPath` → `UPath`; cloudpathlib inputs still converted (deprecation warning) |
| `s3.S3Client`                      | dropped: `s3_storage_options()`; `define_s3_client()` is a deprecated no-op |
| `p.download_to(dst)`               | `s3.download(p, dst)`                          |
| cloudpathlib path members (`.client`, `.bucket`, `.key`, `generate_presigned_url()`) | dropped on `UPath` |
| configs key `"cloudpathlib"`, `profile_name` | key `"s3fs"`, `profile`           |
| `rasters.read(..., size=)`         | `shape=`                                      |
| `rasters.get_nodata_value_from_xr(xds)` | `xds.rst.nodata`                          |
| `rasters.mask/crop(..., nodata=)`  | no `nodata` argument                          |
| `rasters.reproject(..., dst_transform/gcps/rpcs/use_dask/ortho_path)` | dropped |
| `merge_gtiff(crs_paths=, crs_merged_path=)` | `rasters_paths=`, `merged_path=`    |
| `files.remove` on a cloud dir: silent no-op | removes it recursively (fsspec)     |
| `hillshade(..., zenith=)`          | `altitude=` (`zenith` warns, still works)     |
| `UNISTRA_S3_ENPOINT`               | removed: `UNISTRA_S3_ENDPOINT`                |
| `files`/`path` archive functions   | `archives` module (wrappers dropped in 2.1.0) |

## Where to go next

- [CHANGES.md](https://github.com/sertit/sertit-utils/blob/main/CHANGES.md):
  the complete 2.0.0 change list
- `notebooks/getting_started.ipynb`: runnable cloud-path examples
- `notebooks/migration_from_1x.ipynb`: the two pivots in short
- `notebooks/cloud_rasters_upath_dask.ipynb`: lazy dask workflows, UPath paths, mosaicking and reprojecting
- `notebooks/reading_archives.ipynb`: reading rasters and vectors inside zip archives
- `notebooks/paths_and_files.ipynb`: path helpers, JSON/YAML round-trips and archive creation
- `notebooks/vectors_and_geometry.ipynb`: writing vectors and cleaning up geometries