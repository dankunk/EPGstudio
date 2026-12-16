# Data Directory

This is the default local data directory (`./epgData`) used by EPG Studio.

* **Version Control:** Everything in `epgData/` except this `README.md` is ignored by `.gitignore` so private recordings and `.ANA` files are never committed accidentally.
* **Safety First:** Always keep an external backup of your raw recordings and `.ANA` annotations, and test on **copies** of your data first.
* **Supported Formats & Pairing:** Place recordings (`.D01`–`.D24`, `.A01`–`.A24`, or numeric `.csv`/`.txt`/`.asc`/`.dat`) and matching `.ANA` files in subfolders or directly here. EPG Studio discovers subfolders recursively and pairs `.ANA` files automatically by recording name (in the same folder, `<folder>_ANA`, `ANA/`, `_ANA/`, or `<ancestor>_ANA` up to two levels up).

See [`docs/USER_GUIDE.md`](../docs/USER_GUIDE.md) for full details on file formats and folder layouts.
