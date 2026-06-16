"""模块 0/1:几何/工况/物性/关联式参数的验证测试。

物理基准来自 PWR 教材与 IAPWS-IF97(15.5 MPa)量级,手算见实现计划 §2。
"""
import numpy as np
import pytest

import params


# ---------- 几何 ----------
def test_hydraulic_diameter():
    # 方形子通道单棒:D_h = 4·A_flow/(πD) ≈ 11.77 mm
    assert params.D_h == pytest.approx(0.01177, rel=1e-3)


def test_flow_area():
    # A_flow = pitch² − πD²/4 ≈ 8.788e-5 m²
    assert params.A_flow == pytest.approx(8.788e-5, rel=1e-3)


def test_geometry_self_consistent():
    # 包壳内半径 = 芯块半径 + 气隙厚度;外半径 = 内半径 + 包壳厚度
    assert params.r_ci > params.r_fuel
    assert params.r_co > params.r_ci
    assert params.r_co == pytest.approx(0.00475, rel=1e-3)


# ---------- 工况 ----------
def test_mass_flow_and_flux():
    # G = ρu ≈ 2980 kg/m²s; ṁ = G·A_flow ≈ 0.262 kg/s(用 290°C 物性)
    assert params.G_in == pytest.approx(2980, rel=0.05)
    assert 0.20 < params.m_dot < 0.30


# ---------- 物性(15.5 MPa 水,标定点精确通过拟合) ----------
def test_density_at_290():
    assert params.rho(290.0) == pytest.approx(746.0, rel=0.02)


def test_density_decreasing_with_temp():
    # 近临界区密度随温度下降
    assert params.rho(330.0) < params.rho(310.0) < params.rho(290.0)


def test_cp_at_290():
    assert params.cp(290.0) == pytest.approx(4900.0, rel=0.02)


def test_viscosity_at_290():
    assert params.mu(290.0) == pytest.approx(9.4e-5, rel=0.03)


def test_water_conductivity_at_290():
    assert params.k_water(290.0) == pytest.approx(0.572, rel=0.02)


def test_prandtl_290():
    # Pr = μcp/k ≈ 0.8
    pr = params.prandtl(290.0)
    assert 0.7 < pr < 0.95


# ---------- 关联式 ----------
def test_nusselt_value():
    # Re≈3.7e5, Pr≈0.8 → Nu≈600(Dittus-Boelter)
    nu = params.nusselt(Re=3.74e5, Pr=0.805)
    assert nu == pytest.approx(605.0, rel=0.05)


def test_nusselt_monotonic_in_Re():
    nu_lo = params.nusselt(Re=1e5, Pr=0.8)
    nu_hi = params.nusselt(Re=1e6, Pr=0.8)
    assert nu_hi > nu_lo


def test_darcy_friction_value():
    # Blasius f = 0.316·Re^-0.25
    f = params.darcy_friction(3.74e5)
    assert f == pytest.approx(0.01277, rel=0.05)
    assert 0 < f < 0.05


# ---------- 轴向功率分布 ----------
def test_axial_power_endpoints_and_peak():
    # 余弦:两端为 0,中心为 q'_center = q'_avg·π/2
    assert params.q_linear(0.0) == pytest.approx(0.0, abs=1.0)
    assert params.q_linear(params.H) == pytest.approx(0.0, abs=1.0)
    assert params.q_linear(params.H / 2) == pytest.approx(
        params.q_lin_avg * np.pi / 2, rel=1e-3
    )


def test_axial_power_integral():
    # ∫₀^H q'(z)dz = q'_avg · H
    z = np.linspace(0, params.H, 10001)
    total = np.trapezoid(params.q_linear(z), z)
    assert total == pytest.approx(params.q_lin_avg * params.H, rel=1e-3)
