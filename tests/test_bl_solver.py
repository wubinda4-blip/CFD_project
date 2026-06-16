"""入口发展段边界层求解器(bl_solver)的验证测试。

验证:逐截面质量守恒、两壁无滑移、下游动量力平衡(dp/dz↔壁面剪应力)、
柱塞入口→发展剖面、入口长度量级、壁面律 u⁺(y⁺) 对数律复现、下游剖面
与充分发展解(flow_solver)形状一致、压降量级、层流退化、v≪u、u(r,z) 插值。
"""
import numpy as np
import pytest

import params
import bl_solver as bl
import flow_solver as fs


@pytest.fixture(scope="module")
def sol():
    return bl.solve_boundary_layer(nr=60, nz=300)


def _ubar(U, r):
    A_ring = np.pi * (params.r_outer ** 2 - params.r_co ** 2)
    w = 2.0 * np.pi * r * (r[1] - r[0])
    return (U * w).sum(axis=1) / A_ring


def test_mass_conservation_all_stations(sol):
    """每个轴向站点面积加权平均速度都 = u_in。"""
    ubar = _ubar(sol["U"], sol["r"])
    assert np.allclose(ubar, params.u_in, rtol=1e-6)


def test_no_slip_walls(sol):
    """两壁无滑移:插值场在壁面为 0,近壁 cell 速度 < 中心。"""
    u = bl.make_u_interp_rz(sol)
    z_mid = 0.5 * params.H
    assert float(u(params.r_co, z_mid)) == pytest.approx(0.0, abs=1e-9)
    assert float(u(params.r_outer, z_mid)) == pytest.approx(0.0, abs=1e-9)
    assert sol["U"][-1, 0] < 0.8 * sol["u_max"][-1]
    assert sol["U"][-1, -1] < 0.8 * sol["u_max"][-1]


def test_downstream_force_balance(sol):
    """下游(充分发展)动量力平衡:-dp/dz·A_ring = 壁面剪应力合力。"""
    A_ring = np.pi * (params.r_outer ** 2 - params.r_co ** 2)
    lhs = -sol["dpdz"][-1] * A_ring
    rhs = (sol["tau_w_inner"][-1] * 2 * np.pi * params.r_co
           + abs(sol["tau_w_outer"][-1]) * 2 * np.pi * params.r_outer)
    assert lhs == pytest.approx(rhs, rel=0.02)


def test_inlet_plug_develops(sol):
    """入口近似柱塞(平坦),下游发展出明显近壁梯度;峰值速度增长。"""
    inlet_flat = sol["U"][0].max() - sol["U"][0].min()
    assert inlet_flat == pytest.approx(0.0, abs=1e-6)        # z=0 柱塞
    assert sol["u_max"][-1] > sol["u_max"][0]                # 核心加速
    assert 1.04 < sol["u_max"][-1] / params.u_in < 1.20      # 湍流峰值因子


def test_entry_length_order(sol):
    """入口长度为正且与 ~10·D_h 同量级(湍流发展快,落在 0.1–10·D_h)。"""
    assert 0.1 * params.D_h < sol["entry_length"] < 10.0 * params.D_h
    assert sol["entry_length"] < 0.2 * params.H              # 远小于通道长


def test_law_of_the_wall(sol):
    """下游对数层 u⁺(y⁺) 复现通用对数律(误差 < 10%)。"""
    r, U = sol["r"], sol["U"][-1]
    nu = sol["mu"] / sol["rho"]
    utau = sol["u_tau_inner"][-1]
    y_plus = (r - params.r_co) * utau / nu
    u_plus = U / utau
    mask = (y_plus > 30) & (y_plus < 300)
    assert mask.sum() >= 3
    law = bl.u_plus_loglaw(y_plus[mask])
    rel = np.mean(np.abs(u_plus[mask] - law) / law)
    assert rel < 0.10


def test_wall_ustar_inverts_loglaw():
    """_wall_ustar 反解对数律自洽:给定 u_τ 造 u1,再反解应还原 u_τ。"""
    nu = params.mu(params.T_in) / params.rho(params.T_in)
    y1 = 2e-5
    utau_true = 0.2
    y_plus = y1 * utau_true / nu
    u1 = utau_true * (np.log(y_plus) / params.kappa_turb + bl.WALL_B)
    utau_rec = bl._wall_ustar(u1, y1, nu)
    assert utau_rec == pytest.approx(utau_true, rel=0.02)


def test_downstream_matches_fully_developed(sol):
    """下游剖面与 flow_solver 充分发展解形状高度相关(corr>0.99)。"""
    fd = fs.solve_momentum(nr_cool=60)
    u_bl = sol["U"][-1]
    u_fs = np.interp(sol["r"], fd["r"], fd["u"])
    corr = np.corrcoef(u_bl, u_fs)[0, 1]
    assert corr > 0.99


def test_pressure_gradient_friction_order(sol):
    """下游 dp/dz 与环形双壁 Blasius 摩擦压降同量级(±factor 2)。"""
    rho, mu = sol["rho"], sol["mu"]
    Dh2 = 2.0 * (params.r_outer - params.r_co)
    Re = rho * params.u_in * Dh2 / mu
    f = params.darcy_friction(Re)
    dpdz_ref = -f / Dh2 * (rho * params.u_in ** 2 / 2.0)
    ratio = sol["dpdz"][-1] / dpdz_ref
    assert 0.5 < ratio < 2.0


def test_laminar_degenerate(sol):
    """关闭湍流 → 层流发展,峰值因子更高(更尖)、无 NaN、质量守恒。"""
    s = bl.solve_boundary_layer(nr=60, nz=200, use_van_driest=False)
    assert np.all(np.isfinite(s["U"]))
    ubar = _ubar(s["U"], s["r"])
    assert np.allclose(ubar, params.u_in, rtol=1e-6)
    ratio = s["u_max"][-1] / params.u_in
    assert ratio > sol["u_max"][-1] / params.u_in           # 比湍流更尖
    assert 1.4 < ratio < 2.1


def test_radial_velocity_small(sol):
    """边界层假设:径向速度 v ≪ 轴向速度 u。"""
    assert np.max(np.abs(sol["V"])) < 0.05 * params.u_in


def test_u_interp_rz_callable(sol):
    """u(r,z) 插值:流体域返回正值、固体域为 0、入口区随 z 发展。"""
    u = bl.make_u_interp_rz(sol)
    rm = 0.5 * (params.r_co + params.r_outer)
    assert float(u(rm, 0.5 * params.H)) > 0.5 * params.u_in
    assert float(u(0.5 * params.r_co, 0.5 * params.H)) == 0.0   # 固体域
