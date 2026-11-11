# Sources

Retrieved 2026-11-11 unless noted.

| # | Source | URL | Part used | Used for |
|---|---|---|---|---|
| 1 | UCI Machine Learning Repository, "MetroPT-3 Dataset" (id 791), DOI 10.24432/C5VW3R | https://archive.ics.uci.edu/dataset/791/metropt+3+dataset | Licence field (CC BY 4.0), file list, citation block | Licence, dataset name, citation, download link |
| 2 | Dataset zip from the same page | https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip | Whole file; SHA-256 in `scripts/fetch_data.py` | Raw data |
| 3 | `Data Description_Metro.pdf` inside the zip (3 pages) | (inside source 2) | p.2-3 "Attribute Information" (signal meanings, units, LPS at 7 bar); p.3 "Failure Information" table | Signal semantics; the four failure windows in `src/metropt/failures.py` |
| 4 | Davari, Veloso, Ribeiro, Pereira, Gama, "Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry", IEEE DSAA 2021, DOI 10.1109/DSAA53316.2021.9564181 | https://ieeexplore.ieee.org/abstract/document/9564181 | Citation only (listed on sources 1 and 3) | Citation requested by the dataset page |
| 5 | Veloso, Ribeiro, Pereira, Gama, "The MetroPT dataset for predictive maintenance", Scientific Data 9:764 (2022), DOI 10.1038/s41597-022-01877-3 | https://www.nature.com/articles/s41597-022-01877-3 | Not read (see below) | Cited by source 3 only |

Raw file hashes (SHA-256): zip `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`,
CSV `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`,
PDF `b00fac0e8899854078309bef4adaa480d82ecf14dc81c5097c3646973e824127`.

## Could not verify

* **Sampling rate.** Source 3 says data were logged at 1 Hz and counts 15169480 points. The CSV has
  1516948 rows, one every 10 s, and its index column steps by 10, so it looks like a 1-in-10
  down-sample. Source 1 was reported (via a page-to-text fetch) to state both 1 Hz and 0.1 Hz in
  different sections. Which one is authoritative was not confirmed; the analysis uses the CSV as is.
* **Failure table details.** Rows are numbered #1, #1, #3, #4 in source 3. The report note on the
  second failure (29-30 May) says "Maintenance on 30Apr at 12:00", which predates the failure;
  likely a typo, not used. No timezone is given for any timestamp.
* **Oil leak events.** The task brief mentions oil leaks; the MetroPT-3 failure table lists air
  leaks only. Whether oil-leak events exist in other MetroPT releases (source 5) was not checked,
  because source 5 redirected to a login page when fetched and was not read.
* **Oil_level polarity.** Source 3 says the signal is active when oil is low, yet it is active in
  most rows of the CSV. Not resolved.
* **Papers 4 and 5** were not read in full; nothing in this repo depends on their content beyond
  the citation.
* **Licence of the derived files.** Treated as CC BY 4.0 (adaptation of source 2 with
  attribution); no separate statement from the providers was found.
