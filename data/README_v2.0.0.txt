VASCO POSS-I transient catalog and control sample: release v2.0.0
==================================================================

Prepared by Brian Doherty. Release date: 2026-12-10.

v2.0.0 replaces the plate observation times of v1.x with corrected
values. Source positions and ML scores are unchanged from v1.2.0.

Files
-----
vasco_catalog_v2.0.0.csv          107,875 transient candidates, 635 plates
  RA, Dec   deg, ICRS
  Name      POSS-I plate identifier (XE###)
  prob      ML ensemble probability in [0,1]; a model score, not a p-value
  NEW_UT    corrected plate observation time (UT, ISO 8601)

alina_control_sample_v2.0.0.csv   63,500 random control sources,
                                  100 per plate across the same 635 plates
  RA, Dec   deg, ICRS
  Name      POSS-I plate identifier (XE###)
  true_ut   corrected plate observation time (UT, ISO 8601)

SHA256SUMS_v2.0.0.txt             SHA-256 checksums of both data files

Changes from v1.x
-----------------
- Observation times corrected. In the transient catalog 592 of 635
  plates (102,686 of 107,875 rows) have a different time than in
  v1.2.0. The two v2.0.0 files carry identical times for every plate.
- The time column is renamed: UTobservation becomes NEW_UT (catalog)
  and true_ut (control sample).
- Control sample positions and row order are identical to v1.1.0.

Original file names as received: new_cat2026_NEW_UT.csv and
XE_final_random_sources_NEW.csv. Contents are byte-identical.

Any analysis that depends on observation time (solar geometry, Earth
shadow, date-based correlations) should use v2.0.0 times.

Verify with: sha256sum -c SHA256SUMS_v2.0.0.txt
