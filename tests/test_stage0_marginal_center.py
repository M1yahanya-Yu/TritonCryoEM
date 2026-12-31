"""Realistic Cryo-EM CPU Regression Suite for Repo-Standard float32/complex64 Stage 0 v4."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
import pathlib
import tempfile

import numpy as np
import scipy.integrate as spi
from scipy.special import jv as bessel_jv
import torch

from triton_cryoem.harmonic_stage0 import (
    _checked_independent_modes,
    _checked_particle_mask,
    _knot_signal_tau,
    _solve_scalar_unexplained_var_shell,
    _solve_whitened_map,
    _validate_variances,
    analytic_bessel_disk_overlap,
    build_fourier_bessel_prior_factor,
    build_radial_basis,
    enforce_hermitian_coeffs,
    fit_unexplained_signal_var_mle,
    init_split_templates_from_data,
    make_shift_grid,
    run_harmonic_em_block_v4,
    shell_disk_indep_mask_2d,
)
from triton_cryoem.stage0_marginal_center import (
    _select_candidate,
    _solve_2param_profile_mle_shell,
    fit_shell_calibration_v4,
    inversion_symmetric_center_alignment,
    run_universal_stage0_v4_half,
    solve_eb_shift_sigma_v4,
)
from benchmarks.cryoem.uncentered10335 import _workspace as ev4


@contextmanager
def _expect_raises(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        if match and match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__}({match!r}) was not raised")


def test_1_cryoem_input_validation() -> None:
    dev = torch.device("cpu")
    for bad_mask in (torch.tensor([0, 1]), torch.tensor([[False], [True]]), torch.tensor([False])):
        with _expect_raises(ValueError, match="Boolean vector"):
            _checked_particle_mask(bad_mask, 2, dev, "val_mask")

    y_ok = torch.tensor([[1.0 + 0.5j]], dtype=torch.complex64)
    c_ok = torch.tensor([[0.8]], dtype=torch.float32)
    ky, kx = torch.tensor([0]), torch.tensor([1])
    nu_ok = torch.tensor([1.0, 1.0], dtype=torch.float32)
    sig_ok = torch.tensor([1.0, 1.0], dtype=torch.float32)
    z_rho = torch.zeros(2, dtype=torch.float32)
    t_1 = torch.zeros((1, 1, 1), dtype=torch.complex64)
    rk_1 = torch.tensor([1.0], dtype=torch.float32)
    cp_1 = torch.tensor([1.0], dtype=torch.float32)
    sh_1 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)

    with _expect_raises(ValueError, match="Non-finite"):
        run_harmonic_em_block_v4(
            torch.tensor([[complex(float("nan"), 0.0)]], dtype=torch.complex64), c_ok, ky, kx, nu_ok, sig_ok, z_rho, 32,
            t_init=t_1, r_knots=rk_1, class_prior=cp_1, k_max=1, max_m=0, n_angles=1,
            shifts=sh_1, sigma_prior_px=0.0, support_radius_px=8.0, iterations=1,
        )
    with _expect_raises(ValueError, match="strictly positive"):
        run_harmonic_em_block_v4(
            y_ok, c_ok, ky, kx, torch.tensor([1.0, 0.0], dtype=torch.float32), sig_ok, z_rho, 32,
            t_init=t_1, r_knots=rk_1, class_prior=cp_1, k_max=1, max_m=0, n_angles=1,
            shifts=sh_1, sigma_prior_px=0.0, support_radius_px=8.0, iterations=1,
        )
    with _expect_raises(ValueError, match="real"):
        _validate_variances(torch.tensor([1.0 + 0.0j, 1.0 + 2.0j]))
    with _expect_raises(ValueError, match="strictly increasing"):
        _knot_signal_tau(torch.tensor([1.0, 1.0]), torch.ones(5))
    for ky_bad, kx_bad in (([0], [16]), ([16], [0]), ([-1], [0]), ([0], [-1]), ([0], [0])):
        with _expect_raises(ValueError, match="Invalid independent Fourier coordinate"):
            _checked_independent_modes(torch.tensor(ky_bad), torch.tensor(kx_bad), 1, 32, 17)
    print("[PASS 1] Cryo-EM input finiteness, dtype, knot, and rFFT half-plane guards verified")


def test_2_nonconvex_cm2_rho_mle() -> None:
    ctf_nc = torch.tensor([[1.0], [0.5]], dtype=torch.float32)
    res_nc = torch.tensor([[0.125], [4.375]], dtype=torch.float32)
    rho_nc = fit_unexplained_signal_var_mle(res_nc, ctf_nc, torch.tensor([1]), torch.tensor([1.0, 1.0], dtype=torch.float32))
    assert abs(float(rho_nc[1].item()) - 2.0) < 1e-5
    assert _solve_scalar_unexplained_var_shell(torch.tensor([1.0, 0.5]), torch.tensor([0.4, 0.8]), 1.0) == 0.0
    print(f"[PASS 2] Nonconvex CM2 rho MLE (rho={rho_nc[1].item():.6f} == 2.0) verified")


def test_3_shell_calibration_identifiability() -> None:
    y_01 = torch.tensor([[math.sqrt(2.0) + 0.0j], [math.sqrt(5.0) + 0.0j]], dtype=torch.complex64)
    c_01 = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    nu_01, tau_01, diag_01 = fit_shell_calibration_v4(y_01, c_01, torch.tensor([1]), 32)
    assert abs(float(nu_01[1].item()) - 2.0) < 1e-4 and abs(float(tau_01[1].item()) - 3.0) < 1e-4
    assert 1 in diag_01["identifiable_anchors"]

    a_narrow = torch.tensor([0.85, 0.82], dtype=torch.float32)
    p_narrow = 1.5 + 2.5 * a_narrow
    nu_nw, tau_nw, deg_nw = _solve_2param_profile_mle_shell(a_narrow, p_narrow)
    assert not deg_nw and abs(nu_nw - 1.5) < 1e-3 and abs(tau_nw - 2.5) < 1e-3
    print("[PASS 3] Shell calibration identifiability (Thon-zero & narrow-defocus CTF) verified")


def test_4_lommel_and_whitened_map() -> None:
    a_test = np.array([0.7, 1.4, 1.4 + 1.0e-10, 3.1], dtype=np.float64)
    for m in (0, 1, 3):
        g_got = analytic_bessel_disk_overlap(a_test, m)
        for i in range(len(a_test)):
            for j in range(len(a_test)):
                g_ref, _ = spi.quad(lambda t: 2.0 * bessel_jv(m, a_test[i] * t) * bessel_jv(m, a_test[j] * t) * t, 0.0, 1.0, epsabs=1e-12)
                assert abs(g_got[i, j] - g_ref) < 1e-10

    torch.manual_seed(23)
    dim = 15
    mr = torch.randn(dim, dim, dtype=torch.float32)
    h_real = mr.T @ mr + 0.2 * torch.eye(dim, dtype=torch.float32)
    g_real = torch.randn(dim, dtype=torch.float32)
    l_p = build_fourier_bessel_prior_factor(torch.arange(1, 4, dtype=torch.float32), 2, 8.0, 32, torch.tensor([1.0, 0.8, 0.5], dtype=torch.float32))
    th, pen = _solve_whitened_map(h_real, g_real, l_p)
    l_p32 = l_p.float()
    u_ref = torch.linalg.solve(torch.eye(dim, dtype=torch.float32) + 2.0 * (l_p32.T @ h_real @ l_p32), 2.0 * (l_p32.T @ g_real))
    torch.testing.assert_close(th, l_p32 @ u_ref, rtol=1e-4, atol=1e-4)
    assert abs(pen - 0.5 * float(u_ref.square().sum().item())) < 1e-4
    print("[PASS 4] Lommel overlap & on-device float32 whitened MAP solve verified")


def test_5_synchronous_class_prior_and_ecm() -> None:
    st_tie, _ = run_harmonic_em_block_v4(
        torch.tensor([[2.0 + 0.0j]], dtype=torch.complex64), torch.tensor([[0.9]], dtype=torch.float32),
        torch.tensor([0]), torch.tensor([1]), torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.float32),
        torch.zeros(2, dtype=torch.float32), 32,
        t_init=torch.full((2, 1, 1), 2.0 + 0.0j, dtype=torch.complex64), r_knots=torch.tensor([1.0], dtype=torch.float32),
        class_prior=torch.tensor([0.25, 0.75], dtype=torch.float32), k_max=1, max_m=0, n_angles=1,
        shifts=torch.zeros((1, 2), dtype=torch.float32), sigma_prior_px=0.0, support_radius_px=8.0,
        iterations=1, fixed_rho_shell=torch.zeros(2, dtype=torch.float32), gauge_fix=False,
    )
    torch.testing.assert_close(st_tie.class_prob, torch.tensor([[0.25, 0.75]], dtype=torch.float32), rtol=1e-5, atol=1e-5)

    torch.manual_seed(12)
    d, n_tr = 32, 12
    iy, ix, _, _ = shell_disk_indep_mask_2d(d, 3, torch.device("cpu"))
    ky, kx = (torch.fft.fftfreq(d) * d).round().long()[iy], ix
    y = (torch.complex(torch.randn(n_tr, len(iy)), torch.randn(n_tr, len(iy))) * 1.5).to(torch.complex64)
    ctf = torch.rand(n_tr, len(iy), dtype=torch.float32) * 1.6 - 0.8
    nu, sig = torch.ones(17, dtype=torch.float32), torch.ones(17, dtype=torch.float32) * 2.0
    rk, sh = torch.arange(1, 4, dtype=torch.float32), make_shift_grid(4.0, 2.0, torch.device("cpu"))
    t_cur = enforce_hermitian_coeffs((torch.complex(torch.randn(2, 3, 5), torch.randn(2, 3, 5)) * 0.4).to(torch.complex64))
    cp_cur, rho_cur = torch.tensor([0.5, 0.5], dtype=torch.float32), torch.full((17,), 0.3, dtype=torch.float32)
    objs: list[float] = []
    for _ in range(6):
        st_s, hist_s = run_harmonic_em_block_v4(
            y, ctf, ky, kx, nu, sig, torch.zeros_like(nu), d, t_init=t_cur, r_knots=rk,
            class_prior=cp_cur, k_max=3, max_m=2, n_angles=16, shifts=sh, sigma_prior_px=3.0,
            support_radius_px=8.0, iterations=2, rho_init_shell=rho_cur, gauge_fix=False,
        )
        obj = float(n_tr) * st_s.train_full_logp - float(hist_s[0]["prior_penalty"]) + float(torch.log(st_s.class_prior).sum().item())
        objs.append(obj)
        t_cur, cp_cur, rho_cur = st_s.t_crm, st_s.class_prior, st_s.rho_shell
    for a, b in zip(objs, objs[1:]):
        assert b >= a - 1e-3 * max(1.0, abs(a)), f"Penalized ECM decreased: {objs}"
    print("[PASS 5] Dirichlet(2), tied-template prior log-odds & float32 ECM monotonicity verified")


def test_6_rounded_shell_full_band_and_eb() -> None:
    torch.manual_seed(19)
    d = 32
    iy, ix, _, _ = shell_disk_indep_mask_2d(d, 6, torch.device("cpu"))
    ky, kx = (torch.fft.fftfreq(d) * d).round().long()[iy], ix
    y = torch.complex(torch.randn(6, len(iy)), torch.randn(6, len(iy))).to(torch.complex64)
    ctf = torch.rand(6, len(iy), dtype=torch.float32) * 1.4 - 0.7
    nu = torch.ones(17, dtype=torch.float32) * 1.5
    rho = torch.full((17,), 0.4, dtype=torch.float32)
    sh = make_shift_grid(4.0, 2.0, torch.device("cpu"))

    st_k2, _ = run_harmonic_em_block_v4(
        y, ctf, ky, kx, nu, torch.ones_like(nu), rho, d,
        t_init=torch.zeros((1, 2, 1), dtype=torch.complex64), r_knots=torch.arange(1, 3, dtype=torch.float32),
        class_prior=torch.ones(1, dtype=torch.float32), k_max=2, max_m=0, n_angles=1,
        shifts=sh, sigma_prior_px=3.0, support_radius_px=8.0, iterations=1, fixed_rho_shell=rho,
    )
    st_k6, _ = run_harmonic_em_block_v4(
        y, ctf, ky, kx, nu, torch.ones_like(nu), rho, d,
        t_init=torch.zeros((1, 6, 1), dtype=torch.complex64), r_knots=torch.arange(1, 7, dtype=torch.float32),
        class_prior=torch.ones(1, dtype=torch.float32), k_max=6, max_m=0, n_angles=1,
        shifts=sh, sigma_prior_px=3.0, support_radius_px=8.0, iterations=1, fixed_rho_shell=rho,
    )
    assert abs(st_k2.train_full_logp - st_k6.train_full_logp) < 1e-4

    grid = make_shift_grid(8.0, 1.0, torch.device("cpu"))
    r2 = grid.double().square().sum(-1)
    for sig_true in (0.75, 2.5, 6.0):
        target = float((torch.softmax(-0.5 * r2 / (sig_true ** 2), dim=0) * r2).sum().item())
        assert abs(solve_eb_shift_sigma_v4(grid, target) - sig_true) / sig_true < 1e-6
    print("[PASS 6] Rounded-shell active+inactive full-band logp & reused finite-grid EB sigma verified")


def test_7_orientation_inheritance_and_candidate_selection() -> None:
    d, n_ang = 32, 16
    iy, ix, _, _ = shell_disk_indep_mask_2d(d, 3, torch.device("cpu"))
    ky, kx = (torch.fft.fftfreq(d) * d).round().long()[iy], ix
    rk = torch.arange(1, 4, dtype=torch.float32)
    b_rad = build_radial_basis(torch.sqrt(kx.float().square() + ky.float().square()), rk).to(torch.complex64)
    phi, modes = torch.atan2(ky.float(), kx.float()), torch.arange(-2, 3, dtype=torch.long)

    t_2 = torch.zeros((2, 3, 5), dtype=torch.complex64)
    t_2[0, :, 2], t_2[1, :, 2], t_2[1, :, 3], t_2[1, :, 1] = 8.0, 1.0, 1.5 + 0.0j, -1.5 + 0.0j
    alpha_true = 5 * (2.0 * math.pi / n_ang)
    em_rot = torch.polar(torch.ones((len(phi), 5)), (phi - alpha_true)[:, None] * modes[None, :].float())
    y_1 = (8.0 * b_rad.sum(-1) + 0.25 * torch.einsum("rm,jr,jm->j", t_2[1], b_rad, em_rot))[None, :]
    st, _ = run_harmonic_em_block_v4(
        y_1, torch.full((1, len(iy)), 0.85, dtype=torch.float32), ky, kx,
        torch.ones(17, dtype=torch.float32), torch.ones(17, dtype=torch.float32), torch.zeros(17, dtype=torch.float32), d,
        t_init=t_2, r_knots=rk, class_prior=torch.tensor([0.5, 0.5], dtype=torch.float32),
        k_max=3, max_m=2, n_angles=n_ang, shifts=torch.tensor([[0.0, 0.0]]),
        sigma_prior_px=0.0, support_radius_px=8.0, iterations=1, fixed_rho_shell=torch.zeros(17, dtype=torch.float32),
    )
    assert abs(float(st.class_map_angle_rad[0, 1].item()) - alpha_true) < 1e-5
    assert _select_candidate([("A", replace(st, val_excess_logp=1.25), 1), ("C", replace(st, val_excess_logp=1.50), 1)])[0] == "C"
    print("[PASS 7] Conditional MAP orientation inheritance & deterministic ladder argmax verified")


def test_8_gauge_and_frozen_chunk_residual() -> None:
    torch.manual_seed(31)
    d = 32
    iy, ix, _, _ = shell_disk_indep_mask_2d(d, 4, torch.device("cpu"))
    ky, kx = (torch.fft.fftfreq(d) * d).round().long()[iy], ix
    y_a = torch.complex(torch.randn(16, len(iy)), torch.randn(16, len(iy))).to(torch.complex64)
    ctf_a = torch.rand(16, len(iy), dtype=torch.float32) * 1.4 - 0.7
    r_knots, shifts = torch.arange(1, 5, dtype=torch.float32), make_shift_grid(4.0, 2.0, torch.device("cpu"))
    t_init = enforce_hermitian_coeffs(torch.complex(torch.randn(2, 4, 5), torch.randn(2, 4, 5)).to(torch.complex64))

    st_fit, _ = run_harmonic_em_block_v4(
        y_a, ctf_a, ky, kx, torch.ones(17, dtype=torch.float32), torch.ones(17, dtype=torch.float32),
        torch.full((17,), 0.2, dtype=torch.float32), d, t_init=t_init, r_knots=r_knots,
        class_prior=torch.tensor([0.5, 0.5], dtype=torch.float32), k_max=4, max_m=2, n_angles=16,
        shifts=shifts, sigma_prior_px=4.0, support_radius_px=8.0, iterations=3, batch_size=8, shift_chunk=8, gauge_fix=True,
    )
    assert st_fit.gauge_residual_max_px < 1e-5
    assert st_fit.shift_mean.dtype == torch.float32 and st_fit.t_crm.dtype == torch.complex64
    print("[PASS 8] Repo-standard float32/complex64 gauge & posterior outputs verified")


def test_9_validation_perturbation_invariance() -> None:
    torch.manual_seed(41)
    d, n_p = 32, 32
    iy, ix, _, sh = shell_disk_indep_mask_2d(d, 4, torch.device("cpu"))
    ky, kx = (torch.fft.fftfreq(d) * d).round().long()[iy], ix
    y_a = (torch.complex(torch.randn(n_p, len(iy)), torch.randn(n_p, len(iy))) * 1.5).to(torch.complex64)
    ctf_a = torch.rand(n_p, len(iy), dtype=torch.float32) * 1.6 - 0.8
    val_mask = torch.zeros(n_p, dtype=torch.bool)
    val_mask[:4] = True
    y_b, ctf_b = y_a.clone(), ctf_a.clone()
    y_b[val_mask] = y_b[val_mask] + (8.0 - 6.0j)
    ctf_b[val_mask] = -0.92

    r_knots, shifts = torch.arange(1, 5, dtype=torch.float32), make_shift_grid(4.0, 2.0, torch.device("cpu"))
    t_init = enforce_hermitian_coeffs((torch.complex(torch.randn(2, 4, 5), torch.randn(2, 4, 5)) * 0.3).to(torch.complex64))

    noise_a, sig_a, _ = fit_shell_calibration_v4(y_a[~val_mask], ctf_a[~val_mask], sh, d)
    noise_b, sig_b, _ = fit_shell_calibration_v4(y_b[~val_mask], ctf_b[~val_mask], sh, d)
    assert torch.equal(noise_a, noise_b) and torch.equal(sig_a, sig_b)

    kw = dict(
        t_init=t_init, r_knots=r_knots, class_prior=torch.tensor([0.5, 0.5], dtype=torch.float32),
        k_max=4, max_m=2, n_angles=16, shifts=shifts, sigma_prior_px=4.0, support_radius_px=8.0,
        iterations=3, batch_size=8, shift_chunk=8, gauge_fix=True, val_mask=val_mask,
    )
    st_a, _ = run_harmonic_em_block_v4(y_a, ctf_a, ky, kx, noise_a, sig_a, torch.zeros_like(noise_a), d, **kw)
    st_b, _ = run_harmonic_em_block_v4(y_b, ctf_b, ky, kx, noise_b, sig_b, torch.zeros_like(noise_b), d, **kw)
    assert torch.equal(st_a.t_crm, st_b.t_crm) and torch.equal(st_a.class_prior, st_b.class_prior)
    assert torch.equal(st_a.class_offset_yx, st_b.class_offset_yx) and torch.equal(st_a.rho_shell, st_b.rho_shell)
    assert st_a.train_full_logp == st_b.train_full_logp and st_a.val_full_logp != st_b.val_full_logp
    print("[PASS 9] Validation-perturbation invariance (zero leakage) bitwise identical")


def test_10_gls_wiener_center_alignment() -> None:
    from triton_cryoem.ab_initio import evaluate_ctf

    d = 32
    yy, xx = torch.meshgrid(torch.arange(d) - d / 2.0, torch.arange(d) - d / 2.0, indexing="ij")
    img = torch.fft.ifftshift(torch.exp(-0.5 * ((yy - 3.25) ** 2 + (xx + 2.5) ** 2) / (3.0 ** 2)))
    spec = torch.fft.rfft2(img)[None, :, :].repeat(8, 1, 1)
    ct = torch.zeros((8, 9), dtype=torch.float32)
    ct[:, 0] = ct[:, 1] = torch.linspace(8000.0, 22000.0, 8)
    ct[:, 3], ct[:, 4], ct[:, 5], ct[:, 6], ct[:, 7] = 0.019687, 2.7e7, 0.07, 1.5, 30.0
    ky1, kx1 = (torch.fft.fftfreq(d) * d).round(), torch.arange(d // 2 + 1, dtype=torch.float32)
    kyg, kxg = torch.meshgrid(ky1, kx1, indexing="ij")
    obs = (spec * evaluate_ctf(ct, torch.stack((kxg.reshape(-1), kyg.reshape(-1)), dim=-1), d).reshape(8, d, d // 2 + 1)).to(torch.complex64)

    off, rf, env, w_j = inversion_symmetric_center_alignment(
        obs, ct, torch.zeros((8, 2)), torch.ones(17, dtype=torch.float32) * 5.0,
        torch.ones(17, dtype=torch.float32), torch.zeros(17, dtype=torch.float32),
        search_half_span_px=6.0, k_lo=1, k_hi=4, return_weights=True,
    )
    assert off.dtype == np.float32
    assert abs(float(off[0]) - 3.25) < 1e-4 and abs(float(off[1]) + 2.5) < 1e-4 and rf > 0.99 and env > 0.0
    assert bool(((w_j > 0.0) & (w_j < 1.0)).all())
    print(f"[PASS 10] 300 kV float32 GLS Wiener center alignment (off={off.tolist()}, rf={rf:.5f}) verified")


def test_11_end_to_end_absolute_centering_cpu() -> None:
    from triton_cryoem.ab_initio import evaluate_ctf

    torch.manual_seed(55)
    d, n_p, apix = 64, 48, 2.0
    yy, xx = torch.meshgrid(torch.arange(d) - d / 2.0, torch.arange(d) - d / 2.0, indexing="ij")
    true_shifts = torch.randn(n_p, 2, dtype=torch.float32) * 2.5 + torch.tensor([[2.5, -2.0]], dtype=torch.float32)
    imgs = torch.stack(
        [
            torch.fft.ifftshift(
                torch.exp(-0.5 * ((yy - float(true_shifts[i, 0])) ** 2 + (xx - float(true_shifts[i, 1])) ** 2) / 16.0)
            )
            for i in range(n_p)
        ]
    )
    ct = torch.zeros((n_p, 9), dtype=torch.float32)
    ct[:, 0] = ct[:, 1] = torch.linspace(10000.0, 28000.0, n_p)
    ct[:, 3], ct[:, 4], ct[:, 5], ct[:, 6], ct[:, 7] = 0.019687, 2.7e7, 0.07, apix, 20.0
    ky1, kx1 = (torch.fft.fftfreq(d) * d).round(), torch.arange(d // 2 + 1, dtype=torch.float32)
    kyg, kxg = torch.meshgrid(ky1, kx1, indexing="ij")
    ctf_grid = evaluate_ctf(ct, torch.stack((kxg.reshape(-1), kyg.reshape(-1)), dim=-1), d).reshape(n_p, d, d // 2 + 1)
    obs = (torch.fft.rfft2(imgs) * ctf_grid + torch.fft.rfft2(torch.randn(n_p, d, d) * 0.1)).to(torch.complex64)

    res_free = run_universal_stage0_v4_half(obs, ct, half_id=0, seed=1)
    res_inf = run_universal_stage0_v4_half(obs, ct, half_id=0, seed=1, mass_kda=52.0, pixel_size_A=apix)
    assert res_free["S"].dtype == torch.float32 and res_inf["S"].dtype == torch.float32
    for label, res in (("size_free", res_free), ("size_informed", res_inf)):
        err_abs = res["S"] - true_shifts
        med_err = float(err_abs.norm(dim=-1).median().item())
        bias_err = float(err_abs.mean(dim=0).norm().item())
        step_px = float(res["diag"]["step_px"])
        assert med_err < step_px and bias_err < 0.5 * step_px
        print(f"  [{label}] selected={res['diag']['selected_model']}, med_err={med_err:.3f}px, bias={bias_err:.3f}px, wall={res['diag']['wall_s']}s")
    print("[PASS 11] End-to-end 300 kV float32/complex64 driver CPU dry run verified")


def test_12_eval_harness_track3_reuse() -> None:
    dev_cpu = torch.device("cpu")
    obs_4 = np.zeros((4, 32, 17), dtype=np.complex64)
    ctf_4 = np.zeros((4, 9), dtype=np.float32)
    h_4 = np.array([0, 0, 1, 1], dtype=np.int64)

    def _fake_half_diag(h: int) -> dict:
        return {
            "half_id": h, "selected_model": "harm_K4_M2_kmax", "size_mode": "size_free_box_quarter",
            "support_radius_px": 8.0, "wall_s": 1.0, "peak_vram_gib": 0.0, "alignment_status": "aligned",
            "real_frac_aligned": 0.98, "median_shift_px": 2.0, "p90_shift_px": 4.0, "class_mi_nats": 0.4,
        }

    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "panel"
        calls: list[tuple[int, float | None]] = []

        def _pre(o, c, h, s, m, md, dv):
            calls.append((s, m))
            return np.zeros((len(o), 2), dtype=np.float32), {"wall_s": 2.0, "halves": [_fake_half_diag(0), _fake_half_diag(1)]}

        def _ws(work: pathlib.Path, *_a):
            (work / "phase1").mkdir(parents=True, exist_ok=True)
            (work / "phase1" / "phase1_600.mrc").write_bytes(b"mrc")

        def _p1(work: pathlib.Path, s: int):
            return (s == 101), 5.0, {"switched_after": 200, "final_sigma_px": 1.5, "stderr_tail": "fail"}

        def _ev(_p: pathlib.Path, _s: int):
            return {"cc_6j6k": 0.42, "p_reg_null": 0.005, "pass_p005": True, "p1_d2_score": 0.91}

        kw = dict(
            obs_raw=obs_4, ctf_raw=ctf_4, half_ids=h_4, device=dev_cpu,
            theta_nn_deg=10.0, refine_steps_deg=(5.0, 2.5),
            pre_fn=_pre, translate_fn=lambda *_a: None, calibrate_fn=lambda *_a: {},
            write_ws_fn=_ws, p1_fn=_p1, eval_fn=_ev,
        )
        s1 = ev4.execute_10335_benchmark_panel(out_p, [101, 102], "fp_clean", **kw)
        assert len(calls) == 4 and s1["arms"]["stage0_v4_size_free"]["pass_p005_rate_pct"] == 50.0
        s2 = ev4.execute_10335_benchmark_panel(out_p, [101, 102], "fp_clean", **kw)
        assert len(calls) == 4 and s2["arms"]["stage0_v4_size_free"]["pass_p005_rate_pct"] == 50.0
    print("[PASS 12] Track-3 evaluation harness reuse & non-selective accounting verified")


if __name__ == "__main__":
    test_1_cryoem_input_validation()
    test_2_nonconvex_cm2_rho_mle()
    test_3_shell_calibration_identifiability()
    test_4_lommel_and_whitened_map()
    test_5_synchronous_class_prior_and_ecm()
    test_6_rounded_shell_full_band_and_eb()
    test_7_orientation_inheritance_and_candidate_selection()
    test_8_gauge_and_frozen_chunk_residual()
    test_9_validation_perturbation_invariance()
    test_10_gls_wiener_center_alignment()
    test_11_end_to_end_absolute_centering_cpu()
    test_12_eval_harness_track3_reuse()
    print("\n=== ALL 12 REPO-STANDARD FLOAT32/COMPLEX64 STAGE 0 V4 CPU TESTS PASSED ===")
