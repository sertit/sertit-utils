```{include} ../README.md
```

# Site content

```{eval-rst}
.. toctree::
   :maxdepth: 3
   :caption: For Users
```


```{toctree}
---
maxdepth: 2
caption: Contents:
---
notebooks/getting_started.ipynb
notebooks/cloud_rasters_upath_dask.ipynb
notebooks/reading_archives.ipynb
notebooks/paths_and_files.ipynb
notebooks/vectors_and_geometry.ipynb
migration_v1_to_v2
notebooks/migration_from_1x.ipynb
```

```{eval-rst}
.. autosummary::
    :toctree: api
    :caption: API
    :template: custom-module-template.rst
    :recursive:

    sertit
```

```{eval-rst}
.. toctree::
   :maxdepth: 1
   :caption: For Contributors
   :hidden:

   contributing
   ai_policy
   architecture
   history
   GitHub Repository <https://github.com/sertit/sertit-utils>
```

