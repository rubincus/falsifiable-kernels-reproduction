# Data formats

Everything the viscoelastic pipeline reads is CSV with a commented header.  The
same reader handles laboratory data and the synthetic reference set, so a real
master curve needs no code change -- only a file in this shape.

## Master curve (oscillatory shear)

One row per frequency, already superposed onto a single reference temperature.

```csv
# label: AAD-1 binder, PAV aged
# source: laboratory notebook 2026-04, DSR 8 mm parallel plate
# reference_temperature_c: 25.0
# notes: master curve from isotherms 5-65 C, WLF shift
# units: omega [rad/s], moduli [Pa], rel_sigma [-]
omega_rad_s,g_prime_pa,g_double_prime_pa,rel_sigma
1.00000000e-02,4.31200000e+03,2.65100000e+04,0.02
...
```

Columns (case-insensitive; unknown extra columns are kept as metadata):

| column | meaning | required |
|---|---|---|
| `omega_rad_s` *or* `freq_hz` | angular frequency (rad/s) or frequency (Hz, converted by `2 pi`) | yes |
| `g_prime_pa`, `g_double_prime_pa` | storage and loss modulus (Pa) | yes, *or* the polar pair |
| `g_star_pa`, `delta_deg` | modulus magnitude (Pa) and phase angle (deg) | alternative to the pair above |
| `rel_sigma` | per-point relative uncertainty of the moduli | no (defaults to 0.02) |
| `temperature_c` | measurement temperature of the row | no |

Rules the reader enforces: at least three rows, strictly positive frequencies,
positive `rel_sigma`.  Rows are sorted by frequency on load.  Everything derived
-- bandwidth in decades, points per decade, `|G*|`, `delta`, the pivot frequency
-- is computed from the file, never taken on trust.

`rel_sigma` is the number that decides what "rejected" means, and it is the
field most often missing from a public source.  Fill it as follows, in
descending order of preference:

1. the repeatability an instrument actually shows on a repeated sweep (2 % on
   `|G*|` is typical for a DSR) -- not the manufacturer's specification;
2. a repeatability quoted in the source paper for the same protocol;
3. for a curve recovered from a published figure, the digitisation error itself
   (of order 5-10 %), declared in the `notes` header as an assumption.

The third case is not a defeat: over three decades of bandwidth the operator
test keeps 90 % power up to 15 % relative error, so a digitised master curve is
enough for it.  What is not acceptable is leaving the default in place while
knowing it is wrong, because every rejection the pipeline reports is calibrated
against this number.

## Creep curve

```csv
# label: AAD-1 binder, creep at 25 C
# source: laboratory notebook 2026-04
# units: t [s], compliance [1/Pa]
t_s,j_per_pa,rel_sigma
1.00000000e-02,3.12000000e-08,0.03
...
```

Columns: `t_s` (or `time_s`), `j_per_pa` (or `compliance`), optional
`rel_sigma`.  Times must be strictly positive.

## Isotherm set (for the superposition falsifier)

A directory of master-curve files, one per temperature, **unshifted**, each
declaring its own `reference_temperature_c` in the header:

```
data/my_binder_isotherms/
    binder_T+025.0C.csv
    binder_T+035.0C.csv
    binder_T+045.0C.csv
```

The isotherms must overlap: the shift-factor estimator requires each pair to
share at least 40 % of the narrower isotherm's frequency span, and the van
Gurp--Palmen test requires at least 0.25 decades of common `|G*|`.  Isotherms
that are too far apart in temperature produce shift factors that look precise
and are not; the estimator reports how many pairs it could actually use.

## Recovering a curve from a published figure

Legitimate, and quantified rather than apologised for, provided three things go
into the file:

- `source`: the citation and the figure number, in the header.
- `notes`: that the values were digitised, and from what (a vector figure
  digitises far better than a raster one).
- `rel_sigma`: the digitisation error, estimated by digitising a curve twice and
  comparing, not guessed.

Digitise `|G*|` and `delta` if the source reports them -- that is the pair
falsifier 1 needs, and it avoids the extra error of converting through `G'` and
`G''`.  Prefer sources that span three decades or more: at that bandwidth the
operator test tolerates the error a digitisation introduces, and at one decade
it does not.

## Running the pipeline on your data

```bash
python scripts/run_viscoelastic_pipeline.py --master-curve data/my_binder.csv --creep data/my_creep.csv --isotherms data/my_binder_isotherms --aged data/my_binder_pav.csv --label "AAD-1"
```

Any of `--creep`, `--isotherms` and `--aged` may be omitted; the corresponding
falsifier is then reported as `not_run`, never as a pass.
