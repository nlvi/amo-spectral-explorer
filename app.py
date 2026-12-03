from __future__ import annotations

import random
from fractions import Fraction
from math import sqrt
from typing import Iterable

import pandas as pd
import streamlit as st

from amo_spectrum import (
    ContainmentResult,
    IntervalContainmentResult,
    continued_fraction_convergents_from_fraction,
    continued_fraction_convergents_from_list,
    continued_fraction_convergents_from_real,
    estimated_diagonalizations,
    sampled_phase_union_spectrum,
    test_containment_chambers,
    test_containment_chambers_intervals,
    test_containment_from_samples,
)
from plotting import density_figure, interval_spectrum_figure, spectrum_containment_figure


st.set_page_config(page_title="Almost Mathieu Spectral Containment", layout="wide")


ALPHA_PRESETS = {
    "golden mean: (sqrt(5)-1)/2": (sqrt(5.0) - 1.0) / 2.0,
    "silver mean: sqrt(2)-1": sqrt(2.0) - 1.0,
    "sqrt(3)-1 modulo 1": (sqrt(3.0) - 1.0) % 1.0,
}


def random_decimal_text(num_digits: int) -> str:
    denominator = 10 ** int(num_digits)
    numerator = random.SystemRandom().randrange(1, denominator)
    return f"0.{numerator:0{int(num_digits)}d}"


@st.cache_data(show_spinner=False)
def cached_sampled_phase_union_spectrum(
    p: int,
    q: int,
    lam: float,
    n_theta: int,
    n_k: int,
) -> list[float]:
    return sampled_phase_union_spectrum(p, q, lam, n_theta, n_k).tolist()


@st.cache_data(show_spinner=False)
def cached_test_containment(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    lam: float,
    n_theta: int,
    n_k: int,
    merge_gap: float | None,
    pad: float | None,
) -> ContainmentResult:
    sample0 = cached_sampled_phase_union_spectrum(*pq0, lam, n_theta, n_k)
    sample1 = cached_sampled_phase_union_spectrum(*pq1, lam, n_theta, n_k)
    sample2 = cached_sampled_phase_union_spectrum(*pq2, lam, n_theta, n_k)
    return test_containment_from_samples(
        pq0,
        pq1,
        pq2,
        sample0,
        sample1,
        sample2,
        merge_gap,
        pad,
        {"n_theta": int(n_theta), "n_k": int(n_k)},
    )


@st.cache_data(show_spinner=False)
def cached_test_containment_chambers(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    lam: float,
    n_energy: int,
    target_points: int,
    pad: float | None,
) -> ContainmentResult:
    return test_containment_chambers(pq0, pq1, pq2, lam, n_energy, target_points, pad)


@st.cache_data(show_spinner=False)
def cached_test_containment_chambers_intervals(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    lam: float,
    n_energy: int,
    pad: float,
) -> IntervalContainmentResult:
    return test_containment_chambers_intervals(pq0, pq1, pq2, lam, n_energy, pad)


def parse_cf_list(text: str) -> list[int]:
    try:
        terms = [int(piece.strip()) for piece in text.split(",") if piece.strip()]
    except ValueError as exc:
        raise ValueError("custom continued fraction must be comma-separated integers") from exc
    if not terms:
        raise ValueError("custom continued fraction needs at least one term")
    return terms


def parse_lambdas(text: str) -> list[float]:
    try:
        values = [float(piece.strip()) for piece in text.split(",") if piece.strip()]
    except ValueError as exc:
        raise ValueError("lambda scan list must be comma-separated numbers") from exc
    if not values:
        raise ValueError("lambda scan list needs at least one value")
    return values


def parse_decimal_fraction(text: str) -> Fraction:
    clean = text.strip()
    if not clean:
        raise ValueError("decimal alpha cannot be empty")
    try:
        value = Fraction(clean)
    except ValueError as exc:
        raise ValueError("decimal alpha must look like 0.12345 or 123/100000") from exc
    return value % 1


def convergents_for_choice(choice: str, cf_text: str, decimal_alpha_text: str, n_terms: int) -> list[tuple[int, int]]:
    if choice == "custom continued fraction":
        return continued_fraction_convergents_from_list(parse_cf_list(cf_text))
    if choice in {"custom decimal rational", "random decimal rational"}:
        return continued_fraction_convergents_from_fraction(parse_decimal_fraction(decimal_alpha_text), n_terms)
    return continued_fraction_convergents_from_real(ALPHA_PRESETS[choice], n_terms)


def pq_label(pq: tuple[int, int]) -> str:
    return f"{pq[0]}/{pq[1]}"


def result_row(
    n: int,
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    result: ContainmentResult,
    lam: float | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "n": n,
        "p_n/q_n": pq_label(pq0),
        "p_{n+1}/q_{n+1}": pq_label(pq1),
        "p_{n+2}/q_{n+2}": pq_label(pq2),
        "q_n": pq0[1],
        "q_{n+1}": pq1[1],
        "q_{n+2}": pq2[1],
        "contained": result.contained,
        "num_escapes": result.num_escapes,
        "max_escape_distance": result.max_escape_distance,
        "worst_energy": result.worst_energy,
        "merge_gap": result.merge_gap,
        "pad": result.pad,
    }
    if lam is not None:
        row["lambda"] = lam
    return row


def run_one(
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    lam: float,
    n_theta: int,
    n_k: int,
    merge_gap: float | None,
    pad: float | None,
    adaptive: bool,
    max_refinement_level: int,
    backend: str,
) -> ContainmentResult:
    if backend == "Chambers":
        n_energy = max(400, int(n_theta) * int(n_k))
        target_points = max(500, int(n_theta) * int(n_k))
        result = cached_test_containment_chambers(pq0, pq1, pq2, lam, n_energy, target_points, pad)
        if not adaptive:
            return result
        for _ in range(int(max_refinement_level)):
            n_energy *= 2
            target_points *= 2
            result = cached_test_containment_chambers(pq0, pq1, pq2, lam, n_energy, target_points, pad)
        return result

    result = cached_test_containment(pq0, pq1, pq2, lam, n_theta, n_k, merge_gap, pad)
    if not adaptive:
        return result

    theta = int(n_theta)
    kvals = int(n_k)
    for _ in range(int(max_refinement_level)):
        theta *= 2
        kvals *= 2
        result = cached_test_containment(pq0, pq1, pq2, lam, theta, kvals, merge_gap, pad)
    return result


def show_result(
    n: int,
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    result: ContainmentResult,
) -> None:
    st.subheader("Convergents")
    st.dataframe(
        pd.DataFrame(
            [
                {"index": "n", "p/q": pq_label(pq0), "q": pq0[1]},
                {"index": "n+1", "p/q": pq_label(pq1), "q": pq1[1]},
                {"index": "n+2", "p/q": pq_label(pq2), "q": pq2[1]},
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    status = "yes" if result.contained else "no"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Contained numerically?", status)
    c2.metric("Escaping sampled points", result.num_escapes)
    c3.metric("Max escape distance", f"{result.max_escape_distance:.3e}")
    c4.metric("Worst escaping energy", "none" if result.worst_energy is None else f"{result.worst_energy:.10f}")

    st.caption(
        f"Triple index n={n}; backend={result.backend}; grids used: n_theta={result.grids['n_theta']}, "
        f"n_k={result.grids['n_k']}; merge_gap={result.merge_gap:.3e}; pad={result.pad:.3e}."
    )

    st.plotly_chart(
        spectrum_containment_figure(
            pq0,
            pq1,
            pq2,
            result.sample0,
            result.sample1,
            result.sample2,
            result.intervals,
            result.escaping_points,
            result.pad,
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        density_figure(pq0, pq1, pq2, result.sample0, result.sample1, result.sample2),
        use_container_width=True,
    )


def show_interval_result(
    n: int,
    pq0: tuple[int, int],
    pq1: tuple[int, int],
    pq2: tuple[int, int],
    result: IntervalContainmentResult,
    x_range: tuple[float, float] | None = None,
) -> None:
    st.subheader("Chambers Interval Strips")
    status = "yes" if result.contained else "no"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Is n+2 covered?", status)
    c2.metric("Escape intervals", result.num_escape_intervals)
    c3.metric("Max escape width", f"{result.max_escape_width:.3e}")
    c4.metric(
        "Worst escape interval",
        "none"
        if result.worst_escape_interval is None
        else f"[{result.worst_escape_interval[0]:.6f}, {result.worst_escape_interval[1]:.6f}]",
    )

    st.caption(
        f"Triple index n={n}; backend={result.backend}; energy grid={result.grids['n_theta']:,}; "
        f"pad={result.pad:.3e}. Interval counts: n={len(result.spectrum0):,}, "
        f"n+1={len(result.spectrum1):,}, n+2={len(result.spectrum2):,}, "
        f"n+1 union n+2={len(result.union12_intervals):,}."
    )

    st.plotly_chart(
        interval_spectrum_figure(
            pq0,
            pq1,
            pq2,
            result.spectrum0,
            result.spectrum1,
            result.spectrum2,
            result.cover_intervals,
            result.union12_intervals,
            result.escape_intervals,
            x_range,
        ),
        use_container_width=True,
    )


def valid_triples(
    convergents: Iterable[tuple[int, int]],
    q_max: int,
) -> list[tuple[int, tuple[int, int], tuple[int, int], tuple[int, int]]]:
    conv = list(convergents)
    triples = []
    for i in range(max(0, len(conv) - 2)):
        pq0, pq1, pq2 = conv[i], conv[i + 1], conv[i + 2]
        if max(pq0[1], pq1[1], pq2[1]) <= q_max:
            triples.append((i, pq0, pq1, pq2))
    return triples


st.title("Almost Mathieu Spectral Containment Explorer")

if "random_alpha_text" not in st.session_state:
    st.session_state.random_alpha_text = random_decimal_text(12)

with st.sidebar:
    st.header("Controls")
    alpha_choice = st.selectbox(
        "alpha choice",
        ["random decimal rational", "custom decimal rational", "custom continued fraction"] + list(ALPHA_PRESETS.keys()),
    )
    random_digits = st.number_input("random decimal digits", min_value=1, max_value=80, value=12, step=1)
    if st.button("Generate random alpha"):
        st.session_state.random_alpha_text = random_decimal_text(int(random_digits))
    random_alpha_text = st.text_input("random alpha", st.session_state.random_alpha_text, disabled=True)
    custom_decimal_alpha = st.text_input("custom decimal rational", "0.618033988749")
    cf_text = st.text_input("custom continued fraction", "0,1,1,1,1,1,1,1,1,1,1,1")
    lam = st.number_input("lambda", min_value=0.0, value=1.0, step=0.1)
    n = st.number_input("convergent index n", min_value=0, value=4, step=1)
    q_max = st.number_input("q_max", min_value=1, value=100, step=10)
    n_theta = st.number_input("n_theta grid size", min_value=1, value=40, step=5)
    n_k = st.number_input("n_k grid size", min_value=1, value=40, step=5)
    backend = st.selectbox("spectrum backend", ["Chambers", "brute force sanity check"])
    st.caption("With Chambers, n_theta*n_k is used as the one-dimensional energy grid size.")

    auto_gap = st.checkbox("auto merge_gap", value=True)
    merge_gap_value = st.number_input(
        "merge_gap",
        min_value=0.0,
        value=0.02,
        step=0.005,
        format="%.8f",
        disabled=auto_gap,
    )
    auto_pad_value = st.checkbox("auto pad", value=True)
    pad_value = st.number_input(
        "pad",
        min_value=0.0,
        value=0.005,
        step=0.001,
        format="%.8f",
        disabled=auto_pad_value,
    )

    adaptive = st.checkbox("adaptive refinement", value=False)
    max_refinement_level = st.number_input("max refinement level", min_value=0, max_value=4, value=1, step=1)
    run_button = st.button("Run test", type="primary")

    st.divider()
    scan_mode = st.checkbox("scan mode")
    lambda_scan = st.checkbox("lambda scan")
    lambda_list_text = st.text_input("lambda scan list", "0.2, 0.5, 1.0, 2.0, 5.0")
    st.divider()
    interval_strip_view = st.checkbox("Chambers interval strips")
    interval_n_energy = st.number_input("interval energy grid", min_value=401, value=8000, step=1000)
    interval_zoom = st.checkbox("strip zoom window")
    default_radius = 2.0 + 2.0 * float(lam)
    zoom_min = st.number_input(
        "strip zoom min",
        value=-default_radius,
        step=0.1,
        format="%.8f",
        disabled=not interval_zoom,
    )
    zoom_max = st.number_input(
        "strip zoom max",
        value=default_radius,
        step=0.1,
        format="%.8f",
        disabled=not interval_zoom,
    )

merge_gap = None if auto_gap else float(merge_gap_value)
pad = None if auto_pad_value else float(pad_value)
decimal_alpha_text = random_alpha_text if alpha_choice == "random decimal rational" else custom_decimal_alpha
n_terms = max(int(n) + 8, int(random_digits) * 4 + 20, 40)

try:
    convergents = convergents_for_choice(alpha_choice, cf_text, decimal_alpha_text, n_terms)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if alpha_choice in {"custom decimal rational", "random decimal rational"}:
    alpha_fraction = parse_decimal_fraction(decimal_alpha_text)
    st.caption(
        f"Using exact rational alpha = {alpha_fraction.numerator}/{alpha_fraction.denominator} "
        f"= {decimal_alpha_text.strip()} modulo 1."
    )

if len(convergents) < int(n) + 3:
    st.error("Not enough convergents for the chosen n. Add more continued-fraction terms or lower n.")
    st.stop()

pq0, pq1, pq2 = convergents[int(n)], convergents[int(n) + 1], convergents[int(n) + 2]
max_q = max(pq0[1], pq1[1], pq2[1])
base_diags = estimated_diagonalizations(3, int(n_theta), int(n_k))
if adaptive:
    final_factor = 4 ** int(max_refinement_level)
    shown_diags = base_diags * sum(4 ** j for j in range(int(max_refinement_level) + 1))
else:
    final_factor = 1
    shown_diags = base_diags

if backend == "Chambers":
    st.info(
        f"Chambers backend: no theta/k matrix diagonalization. Energy grid size: "
        f"{max(400, int(n_theta) * int(n_k)):,}. Largest q: {max_q}."
    )
else:
    st.info(
        f"Brute-force sanity backend: estimated diagonalizations for the selected triple: {shown_diags:,}. "
        f"Largest q: {max_q}. Final sampled grid factor: {final_factor}x."
    )

if max_q > int(q_max):
    st.warning(f"The selected triple has q={max_q}, which exceeds q_max={int(q_max)}. Lower n or raise q_max deliberately.")

if backend != "Chambers" and max_q > 250:
    st.warning("Brute-force sanity check is intended for small q only. Switch to Chambers for larger q.")

if not (run_button or scan_mode or lambda_scan or interval_strip_view):
    st.caption("For the README example, select the golden mean preset and press Run test with lambda=1, n=4, and 40 by 40 grids.")

if interval_strip_view:
    if max_q > int(q_max):
        st.warning("The selected triple exceeds q_max, so interval strips are paused.")
    else:
        interval_pad = 0.0 if auto_pad_value else float(pad_value)
        if auto_pad_value:
            st.caption("Interval strip mode uses pad=0 while auto pad is enabled; turn auto pad off to expand the cover.")
        with st.spinner("Computing Chambers interval strips..."):
            interval_result = cached_test_containment_chambers_intervals(
                pq0,
                pq1,
                pq2,
                float(lam),
                int(interval_n_energy),
                interval_pad,
            )
        zoom_range = None
        if interval_zoom:
            if float(zoom_min) >= float(zoom_max):
                st.warning("Strip zoom min must be smaller than strip zoom max.")
            else:
                zoom_range = (float(zoom_min), float(zoom_max))
        show_interval_result(int(n), pq0, pq1, pq2, interval_result, zoom_range)

if run_button:
    if max_q > int(q_max):
        st.stop()
    if backend != "Chambers" and max_q > 250:
        st.stop()
    with st.spinner("Sampling spectra and testing containment..."):
        result = run_one(
            pq0,
            pq1,
            pq2,
            float(lam),
            int(n_theta),
            int(n_k),
            merge_gap,
            pad,
            bool(adaptive),
            int(max_refinement_level),
            "Chambers" if backend == "Chambers" else "brute force",
        )
    show_result(int(n), pq0, pq1, pq2, result)

if scan_mode:
    st.subheader("Scan Mode")
    triples = valid_triples(convergents, int(q_max))
    if not triples:
        st.warning("No consecutive triples fit under q_max.")
    else:
        rows = []
        progress = st.progress(0.0)
        for idx, (scan_n, a, b, c) in enumerate(triples):
            result = run_one(
                a,
                b,
                c,
                float(lam),
                int(n_theta),
                int(n_k),
                merge_gap,
                pad,
                False,
                0,
                "Chambers" if backend == "Chambers" else "brute force",
            )
            rows.append(result_row(scan_n, a, b, c, result))
            progress.progress((idx + 1) / len(triples))
        scan_df = pd.DataFrame(rows)
        st.dataframe(scan_df, hide_index=True, use_container_width=True)
        selected_n = st.selectbox("view scan row", scan_df["n"].tolist(), index=min(int(n), len(scan_df) - 1))
        selected = next(item for item in triples if item[0] == selected_n)
        with st.spinner("Loading selected scan plot..."):
            selected_result = run_one(
                selected[1],
                selected[2],
                selected[3],
                float(lam),
                int(n_theta),
                int(n_k),
                merge_gap,
                pad,
                False,
                0,
                "Chambers" if backend == "Chambers" else "brute force",
            )
        show_result(selected[0], selected[1], selected[2], selected[3], selected_result)

if lambda_scan:
    st.subheader("Lambda Scan")
    if max_q > int(q_max):
        st.warning("The selected triple exceeds q_max, so lambda scan is paused.")
    else:
        try:
            lambda_values = parse_lambdas(lambda_list_text)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        rows = []
        progress = st.progress(0.0)
        results_by_lambda: dict[float, ContainmentResult] = {}
        for idx, lam_value in enumerate(lambda_values):
            result = run_one(
                pq0,
                pq1,
                pq2,
                float(lam_value),
                int(n_theta),
                int(n_k),
                merge_gap,
                pad,
                False,
                0,
                "Chambers" if backend == "Chambers" else "brute force",
            )
            results_by_lambda[float(lam_value)] = result
            rows.append(result_row(int(n), pq0, pq1, pq2, result, lam=float(lam_value)))
            progress.progress((idx + 1) / len(lambda_values))
        lambda_df = pd.DataFrame(rows)
        st.dataframe(lambda_df, hide_index=True, use_container_width=True)
        selected_lambda = st.selectbox("view lambda", lambda_values)
        show_result(int(n), pq0, pq1, pq2, results_by_lambda[float(selected_lambda)])
