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
notebooks/01_getting_started.ipynb
notebooks/02_migration_from_1x.ipynb
migration_v1_to_v2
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

