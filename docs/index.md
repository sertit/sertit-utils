```{include} ../README.md
```

# Site content

```{eval-rst}
.. toctree::
   :maxdepth: 1
   :caption: For Users
   
   migration_v1_to_v2
```

```{eval-rst}
.. toctree::
    :maxdepth: 1
    :caption: Notebooks
    :hidden:
    
    notebooks/getting_started
    notebooks/paths_and_files
    notebooks/cloud_rasters_upath_dask
    notebooks/vectors_and_geometry
    notebooks/reading_archives
    notebooks/migration_from_1x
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

