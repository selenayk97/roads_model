# Change log: session of 2026-12-28

Earlier entries are kept unchanged below. Where they disagree with this one, this
one is current.

## Start here next time

**Where things stand.** The detachment limit is no longer used, by decision. The road's
transport capacity now includes the areal fraction of fines at the surface, A_f. With it,
the model is still typically 17x too high at the three sites tested (December periods,
crossfall 0.04). Two kinds of supply were then tested without changing the model:
- Fewer starting fines help at BISH04, but KID13 and MEL14 stay about 7 to 8x too high
  (section 3).
- A lower traffic supply brings KID13 and MEL14 closer, but at KID13 the ruts then stay
  too shallow and one period drops to almost no sediment (section 5). Not recommended.

A stronger form of A_f was also tried in a scratch copy (section 6). It halves the excess
and keeps ruts realistic, but does not improve the ranking. The model keeps the linear form.

The all-rows run with the linear A_f (section 7) matches the measurements about as well as
without it.

The geometric A_f on all rows (section 8) lowers the typical excess but sends many more
quiet periods to almost nothing. Scaling crossfall with road slope (section 9) mostly fixes
the oversensitivity to steep roads, but not the overall match. The model keeps the linear
A_f and crossfall 0.04.

**Suggested next step:** find what sets the 100 to 300 kg the model gives once a period
"switches on", almost whatever was measured. Start with the starting fines (about 55%).
BISH04, with very few trucks, is a good test site.

**Also needed**
- Make the starting fines a setting. `roads_model_exp.py` ignores `F_af0`: the start is
  fixed at 0.35 at the road edges rising to 0.75 at the crown (average 0.55).
- Address the "switch" between almost no sediment and far too much (section 4).
- Look at ditch export. Correction: it is not always zero. It was zero in the 26 runs first
  checked, but with A_f on it is above zero in 414 of 1,162 rows, up to 409 kg (section 7).

The open questions in the 2026-12-22 entry still stand, except the one about published
detachment values, which is no longer needed.

## 1. Code changes (committed on 2026-12-29)

| File | Change |
|---|---|
| landlab `overland_flow_transporter.py` | Road transport capacity is multiplied by `A_f = min(1, M_af / M_c)`. `M_af` is the mass of fines in the active layer; `M_c` is the mass that just fills the gaps between the rocks. The ditch is not affected |
| landlab `overland_flow_transporter.py` | New option `fines_exposure` (default `True`). `False` gives the previous results exactly |
| `roads_model_exp_sweep.py` | `k_detach = None` (was 1e-5). The option is still in the code, unused |
| `tests/test_model_checks.py` | Rain in the mass-balance test raised from 40 to 60 mm/hr. With A_f on, no sediment reached the right edge at 40, so the test had nothing to check there |

- A_f is on by default, so `oft_Ditch.py`, `oft_sensitivity.py` and `roads_model_exp.py`
  now use it too. To turn it off, pass `fines_exposure=False` where each creates
  `OverlandFlowTransporter`.
- A_f uses the fines present at the end of each time step. Using the start of the step
  made a bare node block all sediment from upstream for a whole step, and results ran from
  136 to 398 kg as the step went from 1000 to 125 s. They now stay within 401 to 420 kg
  (MEL14, 8 days).
- Checks: all 4 model tests pass, and `fines_exposure=False` matches the old code at
  three sites.

## 2. Three-site test

December periods, crossfall 0.04, no detachment limit, seed 42. Cutslope sediment in kg:

| Period | Trucks | Measured | A_f off, 1000 s | A_f off, 250 s | A_f on, 1000 s |
|---|---|---|---|---|---|
| KID13Dec22 | 170 | 24.5 | 147 | 155 | 115 |
| KID13Dec23 | 384 | 1.3 | 191 | 284 | 208 |
| KID13Dec24 | 110 | 20.9 | 91 | 150 | 110 |
| KID13Dec25 | 644 | 38.9 | 235 | 312 | 255 |
| MEL14Dec22 | 448 | 65.7 | 504 | 700 | 631 |
| MEL14Dec23 | 281 | 40.4 | 440 | 598 | 511 |
| MEL14Dec24 | 228 | 101.6 | 323 | 425 | 329 |
| MEL14Dec25 | 157 | 10.8 | 157 | 229 | 240 |
| BISH04Dec22 | 5 | 3.0 | 808 | 859 | 662 |
| BISH04Dec23 | 4 | 4.8 | 637 | 682 | 463 |
| BISH04Dec24 | 51 | 10.2 | 1192 | 1244 | 963 |
| BISH04Dec25 | 2 | 1.7 | 550 | 558 | 399 |

| Site | Typical modelled / measured, A_f off (250 s) | A_f on (1000 s) |
|---|---|---|
| KID13 | 7.6 | 5.9 |
| MEL14 | 12.7 | 11.1 |
| BISH04 | 216 | 160 |
| All 12 periods | 18.0 | 17.4 |

- No period is within 3x of the measurement, with or without A_f.
- **Results without A_f depend on the time step.** At KID13 and MEL14, 250 s gives 32 to
  66% more than the default 1000 s (one period 5%); at BISH04, 2 to 7% more. The
  2026-12-22 sweep used 1000 s, so its results without the limit may be low in places.
- **With A_f the default 1000 s is adequate:** 250 s gave 2 to 11% more in the three
  periods checked.

Plot: `output/three_sites_fines_term_vs_measured_20261228.png` (A_f off at 250 s, on at 1000 s).

## 3. Starting-fines test

Same 12 periods, A_f on, 1000 s step. The starting profile across the road was scaled so
that the gaps between the rocks start, on average, this full. Cutslope sediment in kg:

| Period | Trucks | Measured | 55% (now) | 25% | 10% | 5% | Almost none |
|---|---|---|---|---|---|---|---|
| KID13Dec22 | 170 | 24.5 | 115 | 203 | 187 | 174 | 165 |
| KID13Dec23 | 384 | 1.3 | 208 | 244 | 207 | 186 | 186 |
| KID13Dec24 | 110 | 20.9 | 110 | 189 | 171 | 162 | 133 |
| KID13Dec25 | 644 | 38.9 | 255 | 305 | 258 | 262 | 248 |
| MEL14Dec22 | 448 | 65.7 | 631 | 521 | 449 | 423 | 397 |
| MEL14Dec23 | 281 | 40.4 | 511 | 426 | 371 | 347 | 325 |
| MEL14Dec24 | 228 | 101.6 | 329 | 326 | 297 | 271 | 253 |
| MEL14Dec25 | 157 | 10.8 | 240 | 207 | 173 | 161 | 155 |
| BISH04Dec22 | 5 | 3.0 | 662 | 298 | 132 | 91 | 44 |
| BISH04Dec23 | 4 | 4.8 | 463 | 215 | 100 | 62 | 24 |
| BISH04Dec24 | 51 | 10.2 | 963 | 568 | 393 | 338 | 286 |
| BISH04Dec25 | 2 | 1.7 | 399 | 166 | 63 | 33 | 6 |

| Typical modelled / measured | 55% (now) | 25% | 10% | 5% | Almost none |
|---|---|---|---|---|---|
| KID13 | 5.9 | 8.7 | 7.9 | 7.4 | 6.6 |
| MEL14 | 11.1 | 9.2 | 8.0 | 7.5 | 7.0 |
| BISH04 | 160 | 77 | 38 | 25 | 9.9 |
| All 12 periods | 17.4 | 14.9 | 12.6 | 10.8 | 6.6 |

- The "almost none" column is close to what traffic alone supplies.
- Fewer starting fines improve the ranking of periods (rank correlation with measured:
  -0.01 now, 0.69 at 5%), mainly by lowering BISH04.
- At KID13, starting with fewer fines often gives more cutslope sediment. Not explained.

Plot: `output/three_sites_starting_fines_vs_measured_20261228.png`.

## 4. Why some rows give almost no sediment

From the 2026-12-22 all-rows sweep (A_f off, crossfall 0.04): 77 of 1,162 rows give less
than 0.1 kg. Typical measured sediment in those rows is 1.4 kg.

- **In common:** 76 of the 77 have a slope of 0.05 or less and 100 trucks or fewer. Low
  rainfall and M rock make it more likely.
- **Cause:** 97 to 98% of the water on the cutslope side drains sideways into the ditch
  (KID13 busy: 67%; BISH04: 63%). The strongest shear on the road is 0.10 to 0.11 Pa,
  barely above the 0.071 Pa needed, so almost nothing moves. With crossfall close to or
  above the road slope, only ruts keep water on the road, and these rows have too few trucks.
- **Changing one thing at a time**, from 0 kg in both rows:

| Change | TOUT04Mar23 (56 trucks) | NASE06Feb22 (1 truck) |
|---|---|---|
| 300 trucks | 53 | 44 |
| Road slope 0.10 | 72 | 10 |
| Crossfall 0.02 | 4 | 1 |
| Crossfall 0.01 | 57 | 21 |
| L rock values | 19 | 0 |

- A_f does not fix it: 10 of these rows run with A_f on all stayed below 0.002 kg.

## 5. Traffic-supply test

`scat_loss` and `compression` scaled together; `u_ps` unchanged (measured for L rock).
A_f on, starting fines 10%, crossfall 0.04, 1000 s step. Cutslope sediment in kg, and the
deepest rut in mm at the end of the period (measured maximum: 20 mm, in about 1 month):

| Period | Rock | Trucks | Measured | Full | Half | Quarter | Rut, full | Rut, half | Rut, quarter |
|---|---|---|---|---|---|---|---|---|---|
| KID13Dec22 | M | 170 | 24 | 187 | 81 | 19 | 20 | 16 | 10 |
| KID13Dec23 | M | 384 | 1.3 | 207 | 167 | 88 | 21 | 20 | 17 |
| KID13Dec24 | M | 110 | 21 | 171 | 72 | 0.01 | 18 | 12 | 7.5 |
| KID13Dec25 | M | 644 | 39 | 258 | 237 | 148 | 22 | 21 | 20 |
| MEL14Dec22 | L | 448 | 66 | 449 | 447 | 397 | 23 | 22 | 22 |
| MEL14Dec23 | L | 281 | 40 | 371 | 376 | 329 | 21 | 21 | 21 |
| MEL14Dec24 | H | 228 | 102 | 297 | 205 | 51 | 18 | 13 | 8.2 |
| MEL14Dec25 | H | 157 | 11 | 173 | 133 | 15 | 15 | 9.9 | 5.9 |
| BISH04Dec22 | L | 5 | 3.0 | 132 | 106 | 81 | 3.7 | 1.9 | 1.0 |
| BISH04Dec23 | L | 4 | 4.8 | 100 | 77 | 59 | 3.0 | 1.6 | 0.80 |
| BISH04Dec24 | L | 51 | 10 | 393 | 302 | 227 | 20 | 13 | 8.2 |
| BISH04Dec25 | L | 2 | 1.7 | 63 | 57 | 48 | 1.6 | 0.80 | 0.41 |
| TOUT04Mar23 | M | 56 | 4.2 | 3.8 | 0 | 0 | 12 | 7.4 | 4.3 |
| KID14Feb24 | M | 56 | 6.1 | 7.6 | 0 | 0 | 12 | 7.4 | 4.3 |
| NASE06Feb22 | H | 1 | 0.01 | 0 | 0 | 0 | 0.18 | 0.09 | 0.05 |
| BISH02Feb22 | L | 7 | 7.6 | 0 | 0 | 0 | 4.7 | 2.5 | 1.3 |

| Typical modelled / measured | Full | Half | Quarter |
|---|---|---|---|
| KID13 | 7.9 | 4.8 | 2.3 |
| MEL14 | 8.0 | 8.1 | 3.7 |
| BISH04 | 38 | 31 | 25 |
| 12 December periods | 12.6 | 10.8 | 7.1 |
| Within 3x | 1 of 12 | 1 of 12 | 3 of 12 |

- The ranking of periods gets worse: rank correlation 0.64, 0.56, 0.21.
- KID13Dec24 falls to 0.01 kg at a quarter (measured 21 kg): shallower ruts tip it into
  the near-zero group of section 4.
- MEL14 with L rock (2022, 2023) hardly changes, so its supply is mostly pumping (`u_ps`).
- With 10% starting fines and full supply, TOUT04Mar23 and KID14Feb24 rise from 0 kg to
  about the measured amount. A likely reason is that emptier gaps let trucks scatter more
  rock, so ruts form faster. Only two rows, not checked further.

## 6. Stronger fines-term test

Run in a scratch copy; **the model still uses the linear A_f**. The stronger form treats
the rocks as one layer of spheres: fines low between them are mostly hidden, so A_f is
about 0.03 until the gaps are half full, then rises to 1 when they are full. Starting
fines 10%, crossfall 0.04, 1000 s step, full traffic supply. Cutslope sediment in kg,
deepest rut in mm:

| Period | Trucks | Measured | Linear | Stronger | Stronger, roughness too | Rut, linear | Rut, stronger |
|---|---|---|---|---|---|---|---|
| KID13Dec22 | 170 | 24 | 187 | 87 | 74 | 20 | 20 |
| KID13Dec23 | 384 | 1.3 | 207 | 130 | 120 | 21 | 20 |
| KID13Dec24 | 110 | 21 | 171 | 65 | 54 | 18 | 18 |
| KID13Dec25 | 644 | 39 | 258 | 165 | 150 | 22 | 21 |
| MEL14Dec22 | 448 | 66 | 449 | 267 | 257 | 23 | 23 |
| MEL14Dec23 | 281 | 40 | 371 | 211 | 199 | 21 | 21 |
| MEL14Dec24 | 228 | 102 | 297 | 97 | 89 | 18 | 17 |
| MEL14Dec25 | 157 | 11 | 173 | 53 | 52 | 15 | 14 |
| BISH04Dec22 | 5 | 3 | 132 | 105 | 92 | 3.7 | 3.7 |
| BISH04Dec23 | 4 | 4.8 | 100 | 68 | 62 | 3 | 3 |
| BISH04Dec24 | 51 | 10 | 393 | 146 | 131 | 20 | 20 |
| BISH04Dec25 | 2 | 1.7 | 63 | 47 | 42 | 1.6 | 1.6 |
| TOUT04Mar23 | 56 | 4.2 | 3.8 | 0.44 | 0.15 | 12 | 12 |
| NASE06Feb22 | 1 | 0.013 | 0 | 0 | 0 | 0.18 | 0.18 |
| KID14Feb24 | 56 | 6.1 | 7.6 | 1.2 | 0.46 | 12 | 12 |
| BISH02Feb22 | 7 | 7.6 | 0 | 0 | 0 | 4.7 | 4.7 |

| Typical modelled / measured | Linear | Stronger | Stronger, roughness too |
|---|---|---|---|
| KID13 | 7.9 | 3.9 | 3.4 |
| MEL14 | 8.0 | 4.5 | 4.4 |
| BISH04 | 38 | 21 | 19 |
| 12 December periods | 12.6 | 5.1 | 4.9 |
| Within 3x | 1 of 12 | 1 of 12 | 2 of 12 |
| Rank correlation | 0.64 | 0.43 | 0.43 |

- It roughly halves the excess and ruts stay realistic, unlike cutting the traffic supply.
- It does not improve the ranking, and TOUT04Mar23 and KID14Feb24 become too low.
- BISH04 stays far too high with only 2 to 5 trucks in three of its four periods. The fines
  on the road at the start are the likely source (not checked).
- The time step hardly matters: 250 s and 1000 s agree within about 1% in four periods.
- Limit: the sphere geometry fails below a porosity of one third, and tyre tracks compact
  to about 0.28. The shape was held at one third there, so fines in the tracks are fully
  hidden until the gaps are half full.

## 7. All-rows run with the linear A_f

All 1,212 input rows, crossfall 0.04, no detachment limit, model starting fines (about
55%), 1000 s step, seed 42; 196 minutes. The same 50 rows fail as before (missing rain),
and 6 more have no usable measurement, leaving 1,156. "Before" is the 2026-12-22 run; with
A_f off, today's code reproduced 14 of its rows, chosen at random.

| | Before (no A_f) | After (linear A_f) |
|---|---|---|
| Typical modelled / measured | 6.5 | 6.7 |
| Within 3x | 21% | 19% |
| Within 10x | 51% | 45% |
| More than 10x too high | 40% | 42% |
| More than 10x too low | 9% | 12% |
| Below 0.1 kg | 77 rows | 93 rows |
| Rank correlation | 0.36 | 0.39 |

- Rows above 100 kg hardly move (typically +4%). Rows below 1 kg typically fall by more
  than half.
- Roads steeper than 0.11: typical ratio 145 before, 121 after.
- The "before" run depends on the time step (section 2) and may be low in places, which
  would hide some of the benefit of A_f.
- **Ditch export:** above zero in 414 of 1,162 rows and above 1 kg in 293; the largest is
  409 kg.

Files: `output/sweep_all_rows_linear_fines_term_20261228.csv`,
`output/all_rows_fines_term_before_after_vs_measured_20261228.png`.

## 8. All-rows run with the geometric A_f

Same rows and settings as section 7, but with the stronger A_f of section 6 in both
transport and surface roughness; 227 minutes. Run from a scratch copy, **not in the model**.
The same 50 rows fail; 1,156 are compared.

The formula, with x the level of the fines as a fraction of rock diameter and p the
porosity of the coarse material (not below 1/3):
- fraction of the gaps filled: `M_af/M_c = (x - (1-p)*(3x^2 - 2x^3)) / p`
- `A_f = 1 - 1.5*(1-p)` for x below 0.5; `A_f = 1 - 6*(1-p)*x*(1-x)` above

A_f is taken at the end of the step, as for the linear form.

| | No A_f | Linear | Geometric |
|---|---|---|---|
| Typical modelled / measured | 6.50 | 6.65 | 4.75 |
| Within 3x | 21% | 19% | 18% |
| Within 10x | 51% | 45% | 46% |
| More than 10x too high | 40% | 42% | 35% |
| More than 10x too low | 9% | 12% | 19% |
| Below 0.1 kg | 77 rows | 93 rows | 195 rows |
| Rank correlation | 0.36 | 0.39 | 0.41 |

| Typical modelled / measured | Linear | Geometric |
|---|---|---|
| Road slope above 0.11 | 121 | 50 |
| 50 trucks or fewer | 1.2 | 0.16 |
| More than 200 trucks | 9.8 | 7.7 |
| H rock | 1.4 | 0.47 |
| M rock | 8.2 | 6.2 |
| L rock | 11.7 | 7.6 |

- The lower typical excess comes partly from quiet periods falling too low, not from a
  better match. Not recommended as a replacement for the linear form on this evidence.

Files: `output/sweep_all_rows_geometric_fines_term_20261228.csv`,
`output/all_rows_geometric_fines_term_before_after_vs_measured_20261228.png`.

## 9. Crossfall scaled with road slope

312 periods (4 chosen at random from each of the 78 sites), geometric A_f, other settings
as in section 8; 936 runs, no errors, 182 minutes. Measured crossfall is 0.2 times the road
slope at KID13 and 0.48 times at MEL14. 0.8 gives 0.04 at the median slope of 0.05.

| Crossfall | Typical modelled / measured | Within 3x | More than 10x too high | More than 10x too low | Rank correlation | Change with road slope (log-log) |
|---|---|---|---|---|---|---|
| 0.04 everywhere (now) | 5.2 | 19% | 38% | 17% | 0.39 | 1.62 |
| 0.2 x slope | 19.4 | 12% | 65% | 0.3% | 0.37 | 1.23 |
| 0.5 x slope | 6.5 | 16% | 40% | 13% | 0.43 | -0.31 |
| 0.8 x slope | 2.8 | 20% | 28% | 26% | 0.35 | -1.67 |
| Measured | | | | | | 0.12 |

- **Much of the steep-road excess comes from using 0.04 everywhere.** On steep roads that is
  small beside the road slope, so water stays on the road.
- 0.5 handles slope best: above 0.11 the typical ratio falls from 53 to 3.1. Roads at 0.05
  or below get worse, because their crossfall drops below 0.04.
- 0.8 has a low typical ratio partly because more periods fall to almost nothing (69 of 312
  below 0.1 kg, against 46 now).
- 0.2 leaves only 1 period below 0.1 kg, but after correcting for its 19x excess it does no
  better than predicting the same amount for every period.
- For 0.5 and 0.8, the changes in "within 3x" and rank correlation are within what chance
  could give with 312 periods.
- No change to the crossfall rule recommended yet: two measured sites with ratios of 0.2 and
  0.48 cannot settle one rule. If one is wanted, 0.5 is the best of the three.

Files: `output/sweep_crossfall_scaled_with_slope_20261228.csv`,
`output/crossfall_scaled_with_slope_vs_measured_20261228.png`.

## 10. Data fix

`output/sweep_all_rows_no_k_detach_20261222.csv`: the `nTrk`, `nCar` and `Flow_l` columns
added on 2026-12-23 were on the wrong rows. They now match `input/all_data.csv` by row ID
for all 1,212 rows. The version before the fix is saved beside it, ending in
`_before_fix.csv`. In this file, `exp_sed` is measured `TotSed` and `mod_sed` is modelled
cutslope sediment. Its rows are not in input-file order, so match by `rid`.

## 11. Scripts moved to `archive/` (2026-12-29)

`oft_model_core.py`, `oft_monte_carlo.py`, `oft_parameter_sweep.py`,
`oft_testing_noDitch.py`, `tpe_testing_noDitch.py` and `flowRouter_testing.py`. None of the
remaining scripts use them.

- **Do not run the two `noDitch` scripts from the project folder:** they delete the whole
  `output/` folder when they start.
- `oft_model_core.py` now looks for `input/` and `utilities/` inside `archive/`, so it will
  not run from there without changes.

## 12. Other new files

| File | Contents |
|---|---|
| `output/all_rows_no_k_detach_vs_measured_equal_axes_20261223.png` | All rows, equal axes, 1:1 line only |
| `output/KID13_no_k_detach_vs_measured_20261223.png` | KID13, all 16 periods, crossfall 0.04 |
| `output/all_rows_no_k_detach_modelled_and_measured_vs_slope_20261228.png` | Modelled and measured against road slope; a second version ending in `_jittered_20261228.png` spreads the points sideways |
| `~/github/roads_model_session_2026-12-22/` | Conversation, full session record and scripts from the 2026-12-22 work |

The all-rows traffic and slope plots dated 20261222 were redrawn on 2026-12-23 with a
black outline and only the modelled best-fit line.

---

# Change log: session of 2026-12-22

Yesterday's entry (2026-12-21) is kept unchanged below. Where the two disagree,
this one is current.

## Start here next time

**Where things stand.** With the detachment limit on (`k_detach=1e-5`) the model gives
about the right amount of sediment overall, but it does not predict individual rows
better than a simple average. With the limit off it is typically 6.7x too high. In both
cases it responds to road slope far more strongly than the measurements do.

**Suggested next step:** run every row again with `k_detach=1e-5` at crossfall 0.04, as
a direct comparison with tonight's no-limit run. It took 3 h 14 min with the limit off.
In `roads_model_exp_sweep.py` use `rid = data_df.index.values` instead of `[::4]`
(`k_detach` is already 1e-5). That script does not save its results to a file.

**Then, in rough order:**
1. Reduce the slope response (section 3). This is the largest mismatch.
2. Recalibrate `scat_loss` and `compression` for H rock, between its own values and L's.
3. Test letting traffic raise the detachment limit: with the limit on, busy 2025
   periods at KID13 come out about 5x too low.
4. Represent fresh rock after resurfacing: H rows at MEL14 in 2024 come out about 2.4x low.

**Open questions**
- Were the roads that went from M to H rock resurfaced, or only re-rated? The 8 L-to-H
  sites show a sediment pulse in 2024 (3.4x) that fades in 2025 (0.39x); M-to-H sites do not.
- Rainfall is blank for `RG_TOUT0405` in WY2024 (48 rows), and `RG_TOUT0406` does not
  exist in the rain files (2 rows, TOUT12). Can these be filled?
- Published values for the detachment coefficient have not been checked against 1e-5.

## 1. Code changes (nothing committed to git)

| File | Change |
|---|---|
| `roads_model_exp.py` | Missing rainfall in the run window now raises an error; before, the row silently gave 0 kg |
| `roads_model_exp.py` | New `k_detach` argument, passed to the flow component and stored in the results (default `None` = off) |
| `roads_model_exp_sweep.py` | Rows run in parallel (up to 14 at once); failed rows are listed as skipped |
| `roads_model_exp_sweep.py` | Trucks per day = `total_trucks / run_duration`, fraction kept. The CSV column `truck_num_ini` is no longer read: it rounded to 0 for 287 rows that had traffic |
| `roads_model_exp_sweep.py` | `k_detach = 1e-5` setting near the top (`None` = off); new modelled-vs-measured plot |
| landlab `road_erosion_processes.py` | Fractional trucks: the leftover fraction carries over to later days |
| landlab `road_erosion_processes.py` | Ruts capped at 2 cm (`max_rut`), measured as the drop in the road surface. At 2 cm, compaction and scattering stop; pumping continues by decision, so ruts can reach about 2.3 cm |
| landlab `overland_flow_transporter.py` | New `k_detach` option [s/m]: a road node releases at most `k_detach * (tau - tau_c) * area`. Road only, not the ditch. Off gives the previous results |

Checks: the 4 tests in `tests/test_model_checks.py` pass. The full
`roads_model_exp_sweep.py` has only been run on six rows; the sweeps below used a
separate script that matched it on three rows.

## 2. Field facts and decisions

- `TotSed` includes sediment carried out by the ditch.
- Crossfall 0.04 is an assumption. From the elevation grids, on the ditch side (left,
  looking uphill): KID13 0.012, MEL14 0.048. No more measurements are available for now.
- Largest measured rut depth is 2 cm at KID13 and MEL14, reached in about 1 month after
  each season's regrading.
- Only `u_ps` for L rock is measured. All other `u_ps`, and all `scat_loss` and
  `compression` values, are estimates.
- MEL14's rock ratings are correct; the road was resurfaced for 2024.
- RK4 and `dt_init=1000` kept. RK4 costs about 27% more than Euler. Going to 500 s
  changes full-month results by about 19% at 1.9x the run time.

## 3. Every row, crossfall 0.04, no detachment limit

1,162 of 1,212 rows ran; the other 50 have no rainfall data (see open questions).

Slopes of the lines of best fit (log-log, 95% range in brackets):

| Fit | Modelled | R2 | Measured `TotSed` | R2 |
|---|---|---|---|---|
| Modelled vs measured (ideal 1) | 0.54 (0.46 to 0.62) | 0.12 | - | - |
| Sediment vs total traffic | 0.66 (0.59 to 0.73) | 0.24 | 0.36 (0.32 to 0.41) | 0.17 |
| Sediment vs road slope | 2.08 (1.80 to 2.35) | 0.16 | 0.17 (-0.02 to 0.37) | 0.00 |

Traffic and slope fitted together: modelled 0.84 and 2.87; measured 0.39 and 0.51.
Zeros cannot be drawn or fitted on log axes, so the fits leave out 11 rows with 0 kg
modelled, 24 rows with no trucks (traffic fits) and 2 rows with 0 kg measured.

| Group | Rows | Typical modelled / measured | Within 3x |
|---|---|---|---|
| All | 1,121 | 6.7 | 21% |
| H / M / L rock | 245 / 524 / 352 | 1.6 / 7.7 / 10.1 | 36% / 20% / 10% |
| 50 trucks or fewer / 50-200 / over 200 | 388 / 219 / 514 | 1.8 / 8.0 / 8.8 | 22% / 16% / 21% |
| Road slope above 0.11 | 94 | 145 | 0% |

(Rows with modelled sediment, measured sediment and trucks all above zero.)
The 11 rows with exactly 0 kg modelled had 1 or 56 trucks; the cause was not looked into.

## 4. December rows with the detachment limit on (`k_detach=1e-5`)

`[::4]` picks December only, so these results do not cover January to March.

| Crossfall | Typical modelled / measured | Within 3x | Traffic slope | Rank correlation with road slope |
|---|---|---|---|---|
| 0.02 | 1.7 | 49% | 0.33 | 0.77 |
| 0.04 | 0.8 | 45% | 0.82 | 0.53 |
| 0.06 | 0.3 | 35% | 1.10 | 0.29 |
| Measured | - | - | 0.42 | 0.13 |

- Guessing 8.5 kg for every row gets 53% within 3x, and a traffic-only fit gets 64%
  (both fitted to these same data).
- Crossfall matters most in quiet periods: a typical 57x range at 50 trucks or fewer,
  against 2x above 200 trucks.
- 1e-5 was chosen from December periods at KID13, MEL14 and BISH04. On January to March
  rows at KID13 and MEL14 it was within 3x for 11 of 24.

**Rock-rating test** (24 H and 24 M December rows, crossfall 0.04, limit on, using L's
`scat_loss` 8e-4 and `compression` 3e-3, own `u_ps`):

| Rock | Typical ratio before / after | Within 3x before / after | Rank correlation before / after |
|---|---|---|---|
| H | 0.44 / 1.46 | 12 / 10 of 24 | 0.53 / 0.48 |
| M | 0.52 / 1.21 | 13 / 16 of 24 | 0.53 / 0.43 |

The amount improves but the ranking of rows does not. H overshoots at 50-200 trucks
(3.7x). The values in `input/all_data.csv` were not changed.

**Tested and not the main cause of too much sediment:** the amount of fines at the
start, ditch trapping, and rut depth.

## 5. New files in `output/`

| File | Contents |
|---|---|
| `sweep_all_rows_no_k_detach_20261222.csv` | Section 3 results; the 50 skipped rows have their reason in the `error` column |
| `all_rows_no_k_detach_vs_measured_20261222.png`, `..._vs_traffic_...`, `..._vs_slope_...` | Section 3 plots |
| `sweep_crossfall_range_20261222.csv`, `.png` | Section 4 results and plot |
| `cutslope_vs_traffic_20261222.png` | Section 4 traffic plot, crossfall 0.04 |
| `sweep_KID13_no_k_detach_20261222.csv` | KID13, all 16 periods, limit off, crossfall 0.012 and 0.04 |

Do not use `sweep_modelled_vs_measured_20261221.csv` for TOUT rows that use
`RG_TOUT0405` in WY2024: their 0 kg values come from missing rainfall.

The scripts behind these sweeps and plots are in a temporary folder and may be gone
after a restart. All runs used seed 42.

---

# Change log: code review session, 2026-12-21

Everything here follows the review checklist "Road erosion model: code review
checklist" (items L1-L15, S0-S6, M1-M7). Files touched:

| File | What changed |
|---|---|
| `landlab/src/landlab/components/overland_flow_transporter/overland_flow_transporter.py` (OFT) | L2, L7, L14, L15, M1, S1, S3, L6 note; new `integrator` and `min_slope` options |
| `landlab/src/landlab/components/road_erosion/road_erosion_processes.py` (TPE) | L2, L10, L11, L12, L15, S5 |
| `roads_model/oft_Ditch.py` (driver) | L3, L4, L5, L13, L15, S2, S4, S6, M2, M3, M4, M6 |
| `roads_model/utilities/oft_params.py` (new) | `Params` dataclass and `substorm_bins()` (L1, M4) |
| `roads_model/oft_sensitivity.py` (new) | headless runner for sensitivity studies (M2) |
| `roads_model/roads_model_exp.py`, `roads_model_exp_sweep.py` | brought in line with the driver (see below) |
| `roads_model/tests/test_model_checks.py` (new) | conservation, layer-depth and rain-depth tests (M7) |

## 1. Defaults that changed (results move)

| Setting | Old | New | Where | Effect |
|---|---|---|---|---|
| `dt_init` | 5000 s | 1000 s | OFT, `Params` | export about +30% (see section 4) |
| `reuse_hydrology` | False | True | OFT, `Params` | about 1.7x faster, a few % difference |
| `min_slope` | 1e-8 (hard-coded in 4 places) | 1e-3 | OFT, `Params` | cutslope +0.0 +/- 0.1%, fillslope +0.8 +/- 0.2% |
| `spinup_days` | none | 10 | `Params` | first 10 days discarded from budgets; 0 gives the old behaviour |
| rain sub-storm bins | CDF bins summing to 0.99, depth x1.169 | `substorm_bins(10)`, depth x1.000 | driver, `roads_model_exp.py` | lower, correct rain depth (L1) |

New options that default to the old behaviour: `integrator="rk4"` (OFT, `Params`;
`"euler"` also available), `slope_floor=0.5`, `n_substorms=10`.

**To reproduce pre-session results** set, in `Params`: `spinup_days=0`,
`reuse_hydrology=False`, `dt_init=5000`, `min_slope=1e-8`. The seed-0, 37-day,
no-spin-up anchor then gives cutslope 140.3520 kg, fillslope 642.4431 kg, ditch
inflow 499.2195 kg. (That value was checked with `reuse_hydrology=False` and
`dt_init=5000` before `min_slope` existed. Passing `min_slope=1e-8` was
separately checked to reproduce the previous new-defaults anchor exactly, so the
combination should hold; it has not been run as one case.) With the new defaults
the same anchor gives cutslope 266.1396, fillslope 683.7104, ditch inflow 411.7973.

Anything calibrated at the old defaults (`u_ps`, `scat_loss`, `compression`)
needs rechecking.

## 2. Checklist items

### Logic
| Item | Status |
|---|---|
| L1 rain bins | fixed: `substorm_bins()` conserves rain depth |
| L2 fines-overfill depth | fixed in OFT and TPE (active, surfacing, ballast layers); continuous at `Maf_crit` |
| L3 rainfall print | fixed (`np.round(np.sum(...), 2)`) |
| L4 `full_road`/`half_road` start column | fixed (`ditch_cols`, not `1+ditch_cols`) |
| L5 fillslope outflow | fixed: right-edge export now recorded; unused inflow array removed |
| L6 ditch capacity grain size | decided: keep bed material (1 mm); documented in the OFT docstring with measured sensitivity |
| L7 ditch hydraulics | citation and the wide-shallow assumption documented next to the formulas; checked on a run (median depth 7 mm, max 14 cm with `min_slope=1e-3`) |
| L8 flow accumulation order | checked, no change needed (identical discharge and receivers) |
| L9 slope floor | checked: 0.25, 0.5, 1.0 agree under the new defaults; 0.5 kept |
| L10 crushing | totals now `Msf+Msc`, `Mbf+Mbc`; rate constants intentionally use initial porosity |
| L11 compression | clamped at `phi_limit`; both tire modes now compress the same way |
| L12 `Mac` vs compression | `Mac` fixed; `Sac` follows compression |
| L13 Faf0 ramps | derived from the grid geometry; crown step removed |
| L14 negative `Maf` | tracked (`Maf_min`); no negatives seen, no clipping added |
| L15 small items | fixed (duplicate `W_r`, `X[36]`, plot labels, NaN rain, `_unit_agnostic`, imports, `scat_loss` docs) |

### Speed
| Item | Status |
|---|---|
| S0 profile | done: about 3.1 s per rainy day; OFT 91% |
| S1 numba routing loop | done, bit-identical, 1.85x on a rainy day (pure-Python fallback if numba is missing) |
| S2 figures | drawn only when plotting, every 5th day |
| S3 hydrology reuse | option added; now the default (see section 1) |
| S4 shear flags | vectorized, identical flags |
| S5 TPE track sets | precomputed, same random stream, 30-45% faster |
| S6 `.sum()` | done |

### Missing
| Item | Status |
|---|---|
| M1 mass closure | assert in `run_one_step` (1e-9 relative) |
| M2 sensitivity | done, see section 4 |
| M3 output | timestamped `output/<run_id>/` with `results.npz`, `params.json`, script snapshot; old runs kept |
| M4 parameter object | `Params` dataclass |
| M5 traffic and wetness | **open**: a science decision (trucks currently pass every day, wet or dry) |
| M6 initial condition | equilibrium block removed; spin-up added |
| M7 tests | `tests/test_model_checks.py`: 4 tests, all pass, and each fails against a planted bug |

## 3. Experiment scripts

`roads_model_exp.py`:
- step 1: the hard-coded TPE numbers replaced by the function arguments (before, `u_ps`, `scat_loss`, `compression` and others were ignored), rain-gauge column normalization, `RAIN_GAGE_ALIASES` (`RG_NASE05` -> `RG_NASE05i`);
- step 2: `substorm_bins`, L3/L4/L5, Faf0 from geometry, S4/S6, figures only with `save_plots=True`, timestamped plot folder, GIF frames sorted by day, `out_dir` in the result;
- `ditch_n` has no effect, by decision: the treatment table wins over the CSV `n_t` (they disagree for bare, 0.05 vs 0.3, and sg, 0.10 vs 0.3).
- Results versus the old script (12 days, one row): cutslope 5.155 -> 2.698 kg, almost all from the new rain bins; fillslope 2.5 -> 61.7 kg from counting the right edge.
- `row = 16` here, `row = 10` in the driver (left as is).
- Result dict: `total_road_mass` and `mass_fillslope_inflow` removed; `cutslope_mass`
  (daily ditch outlet outflow plus half-road outflow) added; `out_dir` added. The sweep
  now reads `cutslope_mass`. Any notebook that reads the removed keys will raise a KeyError.
- An unrecognised `ditch_treatment` now raises a `ValueError` here and in `oft_Ditch.py`
  (accepted: `bare`, `rk`, `sg`, `hg`, `dw`, `st`); before, `ditch_n` silently stayed `None`.

`roads_model_exp_sweep.py`: R-squared fix, mean-by-setting fix, per-row try/except
with a skipped-row summary, log fits ignore zero values, paths via `PROJECT_ROOT`,
year path from one f-string. The serial script itself has not been run end to end.
Its logic was run in parallel instead (see below). The `WY2023` and `WY2024` rainfall
files were rewritten on 2026-12-21 and now contain the previously missing gauges, so
**297 of the 303 selected rows are runnable**. The 6 that are not are 2025 rows that
ask for `RG_KID07`, while the 2025 file has `RG_KID7_mm` (a naming mismatch; an alias
like the `NASE05` one would fix it). `rid = [0::4]` selects only the first month of
each site-year.

Parallel run of the sweep (14 workers, 53 min, current defaults, seed 42, no errors):
`output/sweep_modelled_vs_measured_20261221.csv` holds modelled cutslope and fillslope
next to the measured `TotSed` for each of the 297 rows. Findings: modelled cutslope
median 86 kg against 9.7 kg measured (36% of rows over 10x); measured sediment
follows traffic (rank correlation 0.46) and barely slope (0.11), modelled follows
slope (0.66) and weakly traffic (0.21). On the steepest quarter of roads the model
gives about 200-260 kg whatever the traffic, against 3-42 kg measured; low traffic
on steep roads gives the largest overshoot (median ratio 62). The 48 rows with
`truck_num_ini = 0` (observed traffic of about 0.4 trucks a day rounds to 0) model
37 kg against 2.6 kg measured.

Ruled out as causes of the mismatch: road length (every experimental site captures
80 m, and the grid is 79.6 m) and the capture definition (the experiment collects half
of the road surface, the half toward the cutslope, which is what the model's
`cutslope_mass` sums; its ditch outlet term is a median 0 kg, and using half-road
export alone changes the median modelled/measured ratio only from 5.1 to 4.3).
Candidate causes still untested: the model's slope response is too steep (cutslope
export rises about 17,000x between slope 0.04 and 0.13 at zero traffic on one row),
every site starts from the same fines supply, and the traffic coupling saturates
above about 1 truck a day and is zero for the 48 rows whose observed traffic rounds
to 0 trucks a day.

## 4. Studies (data in `output/sensitivity_*/runs.csv`)

All use seed 0-4 (or 0-9), 37 days, 10-day spin-up unless noted. Cutslope means in kg.

| Folder | Question | Result |
|---|---|---|
| `..._171240` | one-at-a-time at old defaults (45 runs) | baseline 92.5 +/- 16.9 (10 seeds); `slope_floor=1.0` +22%; `dt_init=1000` +25%; `spinup_days=0` +31% |
| `..._173237` | `dt_init` convergence, RK4 | 5000/2500/1000/500/250 s: 92.5/100.6/118.1/125.1/136.0; not converged |
| `..._181105`, `..._182218` | same with `reuse_hydrology=True`, seeds 0-9 | 5000/1000/250 s: 101.2/130.0/137.9; about 6% +/- 3% left from 1000 to 250 s |
| `..._183836` | forward Euler vs RK4 | Euler lower at every step and erratic (44.8/65.9/63.3/104.1 at 5000/1250/500/250 s); RK4 kept |
| `..._185137` | slope floor at the new defaults | 0.25/0.5/1.0: 132.9/132.3/132.1, no effect |
| `..._191059` | `min_slope` 1e-8 vs 1e-3 | cutslope +0.0%, fillslope +0.8% |
| `..._192034` | ditch grain size (entries 1, 3, 5) | 159.1/149.5/132.4; +20%/+13% over the 1 mm bed |

Why export depends on the time step (reading, not proven): the supply limit
`min(E, Maf/dt + inflow)` depends on `dt`, the ditch is a single forward-Euler
step, and the flooded hydrology jumps with `Maf`. Freezing the hydrology
within a step did not remove the dependence.

## 5. Known caveats and leftovers

- Export is still about 6% below its small-step value at `dt_init=1000`; the
  frozen-hydrology scheme differs from the full one by a few percent.
- `oft_model_core.py` and `oft_parameter_sweep.py` are older, diverged copies
  that were not audited or updated.
- `site_params` is still read in the driver and not used.
- `pytest` is not installed in the `landlab-dev` environment; run the tests with
  `python tests/test_model_checks.py`.
- numba cache files appear in `overland_flow_transporter/__pycache__`.
- Backups of edited files from this session were kept in the session scratchpad
  and may be cleared. No git repository exists here, so this file is the record.
