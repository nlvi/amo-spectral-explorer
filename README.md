# Almost Mathieu Spectral Containment Explorer

A Streamlit dashboard for experimenting with the spectra of rational almost Mathieu operators. Given three consecutive continued-fraction convergents, it checks whether the sampled spectrum at the third frequency is covered by the first two.

~~~text
Sigma(p[n+2]/q[n+2]) ⊆ Sigma(p[n]/q[n]) ∪ Sigma(p[n+1]/q[n+1])
~~~

Here each spectrum is the union over the phase. The dashboard is for numerical exploration, not for proving containment or certifying counterexamples.

## Run locally

~~~sh
python -m pip install numpy scipy pandas plotly streamlit
python -m streamlit run app.py
~~~

## Reproduce the example

1. For **alpha choice**, select **golden mean: (sqrt(5)-1)/2**.
2. Use **lambda = 1**, **convergent index n = 4**, both grid sizes **40**, and the **Chambers** backend. Keep auto padding on and adaptive refinement off.
3. Click **Run test**. The listed frequencies are **3/5, 5/8, 8/13**. The pictured run reports **0 escaping sampled points** relative to the padded numerical cover.
4. To compare the estimated bands directly, enable **Chambers interval strips** and leave its energy grid at **8000**.

The figure below is a static export of the data from the dashboard’s spectrum plot.

![Dashboard spectrum plot for the golden-mean example: the three energy rows and the padded cover](docs/golden-mean-example.svg)

## How the checks work

- **Chambers** samples energy levels using the rational discriminant relation, rather than diagonalizing one matrix per phase and Bloch angle.
- **Brute-force sanity check** diagonalizes finite Floquet matrices on a phase/angle grid. It is intended for small periods. At period two, the interior and wraparound hoppings add in the same matrix entry.
- **Interval strips** estimate band edges by bracketing crossings on an energy grid. Very narrow bands and gaps can fall between grid points. The sampled view also depends on how nearby points are joined and how the cover is padded. Different settings or backends can disagree; refine the grids and inspect any apparent escape before interpreting it.

## Tests

~~~sh
python -m unittest -v test_amo_floquet
python verify_example.py
~~~

The tests compare small-period Floquet matrices with closed-form dispersions, check the Chambers relation at sampled eigenvalues, and compare the period-two band edges with the analytic result.

The second command runs the documented example through Streamlit and checks both backends, the interval view, and a separate period-two UI case.
