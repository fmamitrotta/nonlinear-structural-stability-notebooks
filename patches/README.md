# Local fixes to pyNastran

The notebooks were run with development versions of [pyNastran](https://github.com/SteveDoyle2/pyNastran) that carried small local changes. To reproduce the environments exactly, apply the patch matching the commit after checking it out:

| Patch | pyNastran commit | Environment | Changes |
|---|---|---|---|
| `pyNastran-d80540d27-local-fixes.patch` | `d80540d2772c661e8a152282f937f8d70f02a919` | `phd-notebooks` ([environment.yml](../environment.yml)) | Accept more trim-variable units in f06 parsing; skip the assertion on zero offsets when reading shell elements from op2 files |
| `pyNastran-c3f27a904-local-fixes.patch` | `c3f27a904c2d1ad71f496379bd1fce7040653f99` | `aeroelastic-opt-benchmark` ([environment-stw.yml](../environment-stw.yml)) | As above, plus fixes to the parsing of trim variables and of structural monitor point loads in f06 files |

```bash
git clone https://github.com/SteveDoyle2/pyNastran.git
cd pyNastran
git checkout <commit>
git apply /path/to/this/repository/patches/<patch>
pip install -e .
```
