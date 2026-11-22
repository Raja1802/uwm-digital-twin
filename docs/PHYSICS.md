# UWM v3 Physics Derivations & Sign Conventions

> Reference: UWM v3 Thermal PINN Integration
> Date: 2026-11-22

---

## 1. Datacenter Airflow & Thermal Energy Balance

### Governing PDE (Continuous Field)
For fluid flow in a controlled IT equipment enclosure:
$$\rho c_p \left( \frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T \right) - \nabla \cdot (k_{\text{eff}} \nabla T) - q_{\text{rack}}'''(x,y,z,t) = 0$$

- $\rho$: fluid density $[\text{kg/m}^3]$
- $c_p$: specific heat capacity $[\text{J/(kg}\cdot\text{K)}]$
- $\mathbf{u} = (u, v, w)$: velocity vector field $[\text{m/s}]$
- $k_{\text{eff}} = k_{\text{molecular}} + k_{\text{turbulent}}$: effective thermal conductivity $[\text{W/(m}\cdot\text{K)}]$
- $q_{\text{rack}}'''$: volumetric heat source from IT compute gear $[\text{W/m}^3]$

### Boundary Conditions
1. Supply Air Inlets: Dirichlet $T(\mathbf{x}, t) = T_{\text{supply}}(t)$
2. Insulated Enclosure Walls / Floor: Neumann Adiabatic $-k_{\text{eff}} \nabla T \cdot \mathbf{n} = 0$
3. Rack Surface Heat Flux: $-k_{\text{eff}} \nabla T \cdot \mathbf{n}_{\text{rack}} = q''_{\text{IT}}(t)$

### Lumped Plant Energy Balance (Zero-Dimensional Inverse Mode)
For global control volume of cooling loop with thermal capacitance $C_{\text{th}} = M c_p$:
$$C_{\text{th}} \frac{dT_{\text{out}}}{dt} = \dot{Q}_{\text{IT}}(t) - \dot{m} c_p \left(T_{\text{out}}(t) - T_{\text{in}}(t)\right) - \dot{Q}_{\text{loss}}(t)$$

- Sign convention: Heat addition ($\dot{Q}_{\text{IT}} > 0$) increases fluid internal energy; cooling extraction ($\dot{m} c_p (T_{\text{out}} - T_{\text{in}}) > 0$ when $T_{\text{out}} > T_{\text{in}}$) decreases fluid internal energy.

---

## 2. Beverage Pasteurization & Heat Exchanger Physics

### 2D Axisymmetric Container Heat Conduction
For cylindrical bottle or can container of radius $R$ and height $H$:
$$\rho c_p \frac{\partial T}{\partial t} = k \left( \frac{1}{r} \frac{\partial}{\partial r}\left( r \frac{\partial T}{\partial r} \right) + \frac{\partial^2 T}{\partial z^2} \right)$$

- At $r = 0$ (centerline symmetry axis): $\left. \frac{\partial T}{\partial r} \right|_{r=0} = 0$.
  By L'Hôpital's rule:
  $$\lim_{r \to 0} \frac{1}{r} \frac{\partial}{\partial r}\left( r \frac{\partial T}{\partial r} \right) = 2 \frac{\partial^2 T}{\partial r^2}$$
- At outer container boundaries ($r = R$, $z = 0$, $z = H$):
  $$-k \frac{\partial T}{\partial n} = h_{\text{spray}}(t) \left( T_{\text{surface}} - T_{\text{zone}}(t) \right)$$

### Pasteurization Units (PU)
With temperature $T_{\text{cold}}(t)$ in $^\circ\text{C}$ and time in minutes:
$$\text{PU} = \int_{0}^{t_{\text{total}}} 10^{\frac{T_{\text{cold}}(\tau) - T_{\text{ref}}}{z}} \, d\tau$$
- Standard beer/beverage parameters: $T_{\text{ref}} = 60.0 \, ^\circ\text{C}$, $z = 7.0 \, ^\circ\text{C}$.
- Cold spot definition: $T_{\text{cold}}(t) = \min_{(r, z)} T(r, z, t)$.

### Counter-Current Heat Exchanger & Fouling Model
Log Mean Temperature Difference (LMTD):
$$\Delta T_1 = T_{h,\text{in}} - T_{c,\text{out}}, \quad \Delta T_2 = T_{h,\text{out}} - T_{c,\text{in}}$$
$$\text{LMTD} = \begin{cases} \frac{\Delta T_1 - \Delta T_2}{\ln(\Delta T_1 / \Delta T_2)}, & \Delta T_1 \neq \Delta T_2 \\ \Delta T_1, & \Delta T_1 = \Delta T_2 \end{cases}$$

Heat Transfer Balance:
$$\dot{Q} = \dot{m}_h c_{p,h} (T_{h,\text{in}} - T_{h,\text{out}}) = \dot{m}_c c_{p,c} (T_{c,\text{out}} - T_{c,\text{in}}) = U(t) A \cdot \text{LMTD}$$

Fouling Resistance Evolution (Kern-Seaton asymptotic kinetic prior):
$$R_f(t) = \frac{1}{U(t)} - \frac{1}{U_0} = R_{f,\infty} \left(1 - e^{-t/\tau}\right)$$
Monotonicity requirement: $\frac{dR_f}{dt} \ge 0$ between cleaning events.
