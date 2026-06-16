"""2D 轴对称共轭传热求解器(FiPy)的验证测试。

验证层次:
  A. FiPy CylindricalGrid2D 均匀源扩散 vs 解析(工具基础)
  B. build_mesh 几何与域标记
  C. solve_solid_only 多域纯扩散 vs 层叠解析
  D. 共轭能量守恒 + 物理性 + 能量平衡出口温度 + 壁面 Nu 校准(完整 solve_2d)
"""
import numpy as np
import pytest
from fipy import CylindricalGrid2D, CellVariable, DiffusionTerm

import params
import solver2d_fipy


# ---------- A. FiPy 工具基础 ----------
def test_fipy_cylindrical_diffusion_vs_analytical():
    """FiPy 轴对称均匀源 + Dirichlet 外边界,对照解析 T(r)=Ts+q'''(R²-r²)/(4k)。"""
    R, k, qppp, Ts = 0.004, 2.5, 3.0e8, 320.0
    nr, nz = 60, 4
    g = CylindricalGrid2D(dr=np.full(nr, R / nr), dz=0.01, nr=nr, nz=nz)
    T = CellVariable(mesh=g, name="T")
    T.constrain(Ts, where=g.facesRight)          # r=R Dirichlet
    # FiPy: DiffusionTerm(coeff)=∇·(k∇T),方程 == rhs 即 ∇·(k∇T)=rhs
    # 产热 ∇·(k∇T) = -q'''  →  rhs = -q'''
    eq = DiffusionTerm(coeff=k) == CellVariable(mesh=g, value=-qppp)
    eq.solve(T)
    Tmat = np.asarray(T.value, dtype=float).reshape(nz, nr).T   # (nr, nz)
    r_c = (np.arange(nr) + 0.5) * R / nr
    T_slice = Tmat[:, nz // 2]
    T_an = Ts + qppp * (R ** 2 - r_c ** 2) / (4 * k)
    assert np.allclose(T_slice, T_an, rtol=0.02)


# ---------- B. build_mesh ----------
def test_build_mesh_geometry_and_domains():
    m = solver2d_fipy.build_mesh(nr_fuel=10, nr_gap=4, nr_clad=6, nr_cool=8, nz=20)
    r = m["r"]
    assert r.size == 28
    assert 0 < r[0] < params.r_fuel
    assert params.r_co < r[-1] < params.r_outer    # 最后 cell 中心在冷却剂域内
    assert m["is_fuel"].sum() == 10
    assert m["is_gap"].sum() == 4
    assert m["is_clad"].sum() == 6
    assert m["is_cool"].sum() == 8
    # cell 中心严格落在各自层内
    assert r[m["is_fuel"]].max() < params.r_fuel
    assert r[m["is_gap"]].min() > params.r_fuel and r[m["is_gap"]].max() < params.r_ci
    assert r[m["is_clad"]].min() > params.r_ci and r[m["is_clad"]].max() < params.r_co
    assert r[m["is_cool"]].min() > params.r_co
    # z
    assert m["z"].size == 20
    assert m["z"][0] > 0 and m["z"][-1] < params.H


# ---------- C. solve_solid_only 多域 vs 层叠解析 ----------
def test_solid_only_matches_analytical_layered():
    """固体多域纯扩散对照层叠解析(均匀源芯块 + 无源圆柱壁 + Dirichlet T_surf)。

    FiPy 解应精确: T_center = T_surf + ΔT_clad + ΔT_gap + ΔT_fuel
    (各层稳态导热解析:芯块抛物线 + 气隙/包壳对数温降)。
    """
    T, r, z = solver2d_fipy.solve_solid_only(
        q_lin=params.q_lin_avg, T_cool=320.0, h_cool=30000.0,
        nr_fuel=50, nr_gap=10, nr_clad=15, nz=10,
    )
    j = T.shape[1] // 2
    qppp = params.q_lin_avg / (np.pi * params.r_fuel ** 2)
    T_surf = 320.0 + params.q_lin_avg / (2 * np.pi * params.r_co * 30000.0)
    dT_fuel = qppp * params.r_fuel ** 2 / (4 * params.k_fuel)
    dT_gap = params.q_lin_avg * np.log(params.r_ci / params.r_fuel) / (2 * np.pi * params.k_gap)
    dT_clad = params.q_lin_avg * np.log(params.r_co / params.r_ci) / (2 * np.pi * params.k_clad)
    T_center_an = T_surf + dT_clad + dT_gap + dT_fuel
    assert T[0, j] == pytest.approx(T_center_an, rel=0.02)
    assert T[-1, j] == pytest.approx(T_surf, rel=0.02)
    assert np.all(np.diff(T[:, j]) <= 1e-6)          # 径向单调递减


# ---------- D. solve_2d 共轭 + 对流 ----------
def _outlet_mix_temp(res):
    """出口冷却剂质量加权(守恒质量流 ρ_in·u·r·dr)混合温度。"""
    T = res["T"]
    cr = np.where(res["is_cool"])[0]
    rc = res["r"][cr]
    dr = np.gradient(rc)
    w = params.rho(params.T_in) * params.u_coolant(rc) * rc * dr
    return float(np.sum(w * T[cr, -1]) / np.sum(w))


def test_solve_2d_energy_balance():
    """共轭整体能量守恒:芯块产热 = 冷却剂焓升(< 5%)。

    对流系数用守恒质量流 ṁ''=ρ_in·u(r)(沿 z 无散度),cp 取平均温标量,
    故焓升权重与求解器一致:Q = 2π·∫ρ_in·cp·u·(T_out−T_in)·r dr。
    """
    res = solver2d_fipy.solve_2d(nr_fuel=30, nr_gap=6, nr_clad=10, nr_cool=15, nz=80)
    m = solver2d_fipy.build_mesh(30, 6, 10, 15, 80)
    grid = m["grid"]
    r_cc = np.asarray(grid.cellCenters[0])
    z_cc = np.asarray(grid.cellCenters[1])
    vol = np.asarray(grid.cellVolumes)
    is_fuel = r_cc < params.r_fuel
    # 芯块总产热(W,full 2π;CylindricalGrid2D 体积为 1 弧度)
    qppp = params.q_linear(z_cc) / (np.pi * params.r_fuel ** 2)
    Q_src = float((qppp * vol)[is_fuel].sum()) * 2.0 * np.pi
    # 冷却剂焓升(full 2π)
    T = res["T"]
    cr = np.where(m["is_cool"])[0]
    rc = m["r"][cr]
    dr = np.gradient(rc)
    rho_in = params.rho(params.T_in)
    T_out_mix = _outlet_mix_temp(res)
    cp_ref = params.cp(np.clip(0.5 * (params.T_in + T_out_mix), 280.0, 345.0))
    Q_cool = 2.0 * np.pi * np.sum(
        rho_in * cp_ref * params.u_coolant(rc) * (T[cr, -1] - params.T_in) * rc * dr)
    assert Q_cool == pytest.approx(Q_src, rel=0.05)


def test_solve_2d_physical_sanity():
    res = solver2d_fipy.solve_2d(nr_fuel=30, nr_gap=6, nr_clad=10, nr_cool=15, nz=80)
    T = res["T"]
    assert np.all(T > 0)
    assert T.max() < 2800.0                    # 不熔
    assert T.max() > 500.0                     # 有意义高温(燃料中心)
    # 入口冷却剂温度 ≈ T_in
    cr = np.where(res["is_cool"])[0]
    assert T[cr[0], 0] == pytest.approx(params.T_in, abs=5.0)
    # 径向单调:固体中心最热,沿 r 递减到冷却剂;出口冷却剂混合升温
    jp = T[0].argmax()
    assert T[0, jp] > T[cr[0], jp]             # 燃料中心 > 包壳近壁
    assert _outlet_mix_temp(res) > params.T_in + 30.0


def test_solve_2d_outlet_vs_energy_balance():
    """2D 冷却剂出口混合温度应符合能量平衡解析值;燃料峰值在合理量级且峰位置上移。

    能量平衡:T_out = T_in + Q_total/(ṁ·cp),Q_total = q'_avg·H。
    冷却剂沿程升温使壁面/燃料温度峰值移到活性段中面之上。
    """
    res = solver2d_fipy.solve_2d(nr_fuel=40, nr_gap=8, nr_clad=12, nr_cool=20, nz=120)
    T = res["T"]
    z = res["z"]
    # 出口混合温度对照能量平衡解析值
    Q_total = params.q_lin_avg * params.H
    T_out_ref = params.T_in + Q_total / (params.m_dot * params.cp(310.0))
    assert _outlet_mix_temp(res) == pytest.approx(T_out_ref, abs=5.0)
    # 燃料中心峰值合理量级(UO₂ 不熔,远高于冷却剂)
    assert 1400.0 < T[0].max() < 1800.0
    # 峰值轴向位置在活性段中面之上
    assert z[T[0].argmax()] > params.H / 2.0


def test_solve_2d_wall_nusselt_calibration():
    """共轭解壁面 Nu(由膜温降反算)应与 Dittus-Boelter 在 ±25% 内。"""
    res = solver2d_fipy.solve_2d(nr_fuel=40, nr_gap=8, nr_clad=12, nr_cool=20, nz=120)
    T = res["T"]
    r = res["r"]
    z = res["z"]
    cr = np.where(res["is_cool"])[0]
    clad = np.where(res["is_clad"])[0]
    jp = T[0].argmax()
    # 包壳外表面温度(外推到 r_co)
    i1, i2 = clad[-2], clad[-1]
    T_surf = T[i2, jp] + (T[i2, jp] - T[i1, jp]) / (r[i2] - r[i1]) * (params.r_co - r[i2])
    T_bulk = _outlet_mix_temp_at(res, jp)
    q_wall = params.q_linear(z[jp]) / (2.0 * np.pi * params.r_co)
    h_2d = q_wall / (T_surf - T_bulk)
    Re = params.G_in * params.D_h / params.mu(T_bulk)
    h_db = params.nusselt(Re, params.prandtl(T_bulk)) * params.k_water(T_bulk) / params.D_h
    assert h_2d == pytest.approx(h_db, rel=0.25)


def _outlet_mix_temp_at(res, j):
    """第 j 轴向列冷却剂质量加权混合温度。"""
    T = res["T"]
    cr = np.where(res["is_cool"])[0]
    rc = res["r"][cr]
    dr = np.gradient(rc)
    w = params.rho(params.T_in) * params.u_coolant(rc) * rc * dr
    return float(np.sum(w * T[cr, j]) / np.sum(w))

