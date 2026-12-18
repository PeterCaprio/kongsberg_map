# Kongsberg — Sølvbyen (22×28 in wall map)

Silver mines of Kongsberg Sølvverk, the town, and the forests around it; with a true-scale
section through Kongens gruve.

Run in order (data is re-downloadable; `data/` is not committed):

1. Download (see `scripts/02_dem.py`; N50/Stedsnavn/Matrikkelen via the Geonorge order API for
   kommune 3303 Kongsberg and 3314 Øvre Eiker into `data/raw/{n50,stedsnavn,bygning}_<kode>/`;
   NGU silver registrations + ore provinces into `data/raw/ngu_*.geojson`; NIBIO SR16 tree species
   WMS render into `data/raw/sr16_treslag.png`)
2. `python3 scripts/01_names.py` · `02_dem.py` · `03_mines.py` · `04_layers.py`
3. `python3 scripts/05_map.py 300` → `output/kongsberg_22x28_300dpi.{png,jpg,pdf}` (runs label QA)

Sources: Kartverket (NHM lidar DTM/DOM 2 m, N50 Kartdata, SSR Stedsnavn), Matrikkelen
bygningspunkt (SEFRAK flag), NIBIO SR16, NGU Mineralressurser. Fonts: Cinzel, Cormorant Garamond (OFL).
