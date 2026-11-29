# Certified Data Envelopes and Energy Recovery

This package accompanies **Certified Data Envelopes and Energy Recovery for Nonconvex Variational Problems through Calibration**. It reproduces Tables 1–6 and Figures 1–3.

## Run

The package was tested on Windows 11 version 25H2 with Python 3.13.9 and TeX Live 2025. Use Computer Modern fonts and put the TeX Live command directory on PATH. The numerical work runs with one thread.

~~~text
python -m pip install numpy==2.3.5 scipy==1.16.3 cvxpy==1.9.2 clarabel==0.11.1 matplotlib==3.10.6 threadpoolctl==3.5.0
python reproduce.py
~~~

The default command builds the meshes, solves the numerical problems, checks the certificates, and writes the tables and figures to build/recomputed. It runs the guided and uniform comparison three times. The fresh time records are saved separately in new_timings.csv.

To check the saved fields and regenerate the tables and figures:

~~~text
python reproduce.py --archived
~~~

This command recomputes the exact checks using the stored fields. It writes to build/archived. To run one experiment, use `python ex1.py`, `python ex2.py`, `python ex3.py`, or `python ex4.py`. Each command also accepts `--archived`.

## Tables and figures

| Experiment | Code | Outputs and checks |
| --- | --- | --- |
| §6.1 Centre sampling and §6.2 adaptive probe | ex1.py | Table 1 uses the quartic model and exact arithmetic for the interval endpoints. Figure 1 compares the vertex defect and lower-envelope error on nine uniform meshes. Figure 2 starts with 48 cells, uses maximum marking at 0.70, and stops at the first mesh with at least 8192 cells. |
| §6.2 Uniform pairs and thresholds | ex2.py, common.py | Tables 2–4 use the nine meshes with n from 8 to 96 listed in the paper. The code checks the repaired fields, sums the certificate components, and compares t = 1/2 and the selected threshold on the same pair. |
| §6.3 Mesh comparison | ex3.py | Table 5 uses three runs per mesh and level. The code sums cell data contributions along each axis, bisects the upper half, and uses the same solver settings on both mesh types. The reported times come from data/timings.csv. |
| §6.4 Nonconstant example | ex4.py, plot_figures.py | Table 6 and Figure 3 use n = 8 and 12 and N_s = 16 and 24. The code checks the column field and reconstructs the threshold facets at t = 1/2 + 2^−29. |

The reference folder contains the tables at the precision shown in the paper and the five PDF files used for Figures 1–3. The MAT inputs store the solver fields and exact witnesses. Fractions that require exact storage are strings of the form numerator/denominator. data/timings.csv contains the three original time measurements for each row in Table 5.

## Numerical settings

- **Feasibility.** Initialize the original column sweep at one. Fix the buffer nodes and clip in vertical order. The RT₀ basis opposite vertex a_i is (z − a_i)/(2|T|) for unit outward integrated flux. Start the shared-flux repair at beta = 1 − 2^−28 and c = 0. Use at most 16 passes and a margin of 2 × 10^−10. The vertical shift is rounded to the next binary64 value above max(c, 0, margin − minimum vertex slack). Multiply beta by 0.9 and reset c after a horizontal violation. After a vertical violation, increase c by the larger of the maximum violation and the margin. The rounded fields are checked with exact rational arithmetic.
- **Data bounds and certificate.** Evaluate the Gaussian terms with 80 decimal digits and a 10^−65 allowance for decimal rounding. Check both endpoints and zero, when it is in the interval, for the polynomial maximum. Round the Hessian and interpolation bounds upward to binary64. Use constant gradients, the vertex average of the affine density, and the exact P1 mass matrix for the primal cell integrals. Sum the certified terms before rounding the interval endpoints outward.
- **Energy in one dimension.** Use 32 equal midpoint subintervals on each threshold segment. Evaluate the density with outward bounds at the midpoints and scale by the horizontal projection length. Integrate the affine upper envelope exactly for the selection bound. The finite window search verifies the exact selection slack of 10^−8.
- **Mesh comparison.** The absolute and relative duality-gap tolerances and the feasibility tolerance are all 10^−9. The iteration limit is 500. The archived Windows 11 timings cover mesh construction, both solves, exact repair and energy evaluation. Test the 21 threshold candidates from 0.1 through 0.9, skipping nodal values.
- **Energy in two dimensions.** Round primal nodal values to multiples of 2^−28 and check the corrected differences along the vertical edges. Split quadrilateral cuts into triangles. Enclose square roots with integer arithmetic. Round each facet interval outward to multiples of 10^−13 before summation.
