# Data

Raw datasets are **not** bundled in this repository to keep it small. Download the
six LibCity atomic-format datasets from the public dataset release:

- https://drive.google.com/drive/folders/176Uogr_kty02NQcM9gB2ZT_ngulEhb0H?usp=share_link

Place the files into the matching directories (the `config.json` metadata files
are already provided here):

```
raw_data/
├── PeMS04/   PeMS04.dyna   PeMS04.geo   PeMS04.rel   config.json
├── PeMS07/   PeMS07.dyna   PeMS07.geo   PeMS07.rel   config.json
├── PeMS08/   PeMS08.dyna   PeMS08.geo   PeMS08.rel   config.json
├── NYCTaxi/  NYCTaxi.grid  NYCTaxi.geo               config.json
├── CHIBike/  CHIBike.grid  CHIBike.geo               config.json
└── T-Drive/  T-Drive.grid  T-Drive.geo  T-Drive.rel  config.json
```

For further details on the atomic file format see the LibCity documentation:
https://bigscity-libcity-docs.readthedocs.io/en/latest/user_guide/data/atomic_files.html

The small pre-computed DTW matrices and traffic-pattern keys are provided under
`libcity/cache/dataset_cache/`; the large per-dataset `.npz` caches are generated
on first run.
