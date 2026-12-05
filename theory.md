## 1. Aerosols: Sources and Physical Processes

Atmospheric aerosols are small solid or liquid particles suspended in the atmosphere. PM2.5 refers to particulate matter with an aerodynamic diameter of 2.5 μm or less. Its concentration and distribution are influenced by natural and anthropogenic emissions, atmospheric transport, chemical transformations, and deposition. This model integrates machine learning (ML) with a physics-based advection–diffusion–reaction equation to simulate the spatiotemporal evolution of global PM2.5 concentration.

## 2. Governing Equation

### 2.1 Advection–Diffusion–Reaction Equation

Let $`\Omega \subset \mathbb{R}^2`$ be a spatial domain in two-dimensional Euclidean space.

```math
\frac{\partial C}{\partial t}
+\mathbf{u}\cdot\nabla C
=\nabla\cdot(K\nabla C)+L-\lambda C.
```

where:

| Parameter | Description |
| --- | --- |
| $C(x,t)$ | PM2.5 mass concentration |
| $`\mathbf{x}=(x,y)`$ | Spatial coordinates |
| $t$ | Time |
| $`\mathbf{u}=(u,v)`$ | Horizontal wind velocity |
| $K$ | Horizontal diffusion coefficient |
| $L$ | Source term |
| $`\lambda`$ | First-order removal coefficient |

### 2.2 Advection

Advection describes the transport of PM2.5 by atmospheric wind.

```math
\mathbf{u}\cdot\nabla C
```

The wind velocity determines the direction and rate of transport.

### 2.3 Diffusion

Diffusion describes the spatial redistribution of PM2.5 due to atmospheric turbulence.

```math
\nabla\cdot(K\nabla C)
```

The diffusion coefficient $K$ determines the strength of mixing and may vary in both space and time.

### 2.4 Source and Sink

The source and sink terms describe the local production and removal of PM2.5.

```math
L-\lambda C
```

The source term $L$ represents the production of PM2.5, while $`\lambda`$ determines the first-order removal rate.

### 2.5 Machine Learning Parameterization

The diffusivity $K$ and the coefficients $L$ and $`\lambda`$ are predicted at each grid cell. They do not replace the governing equation. Advection still uses the resolved wind.

Both networks read the same six fields: boundary-layer height (blh), 2 m temperature (t2m), 2 m dewpoint (d2m), surface solar radiation (ssrd), 10 m wind speed, and the land–sea mask (lsm). Each field is standardized with the mean and standard deviation of the training period. Those two vectors are stored in the checkpoint and reused for evaluation, including a held-out month. The eastward and northward components u10 and v10 are the advective wind; the networks see only the wind speed. Total precipitation is not used. PM2.5 enters only through the linear sink $`\lambda C`$.

EAC4 stores PM2.5 in kg m$`^{-3}`$; the model converts it to $`\mu`$g m$`^{-3}`$. ERA5 stores ssrd in J m$`^{-2}`$ over the 3-hour window; the model divides it by $`\Delta t`$ to obtain W m$`^{-2}`$.

Each network is a multilayer perceptron with three hidden layers of width 256 and SiLU activations. The diffusivity network has one output $`f_K`$. The source network has two outputs $`f_L`$ and $`f_\lambda`$. Learned per-cell scales $`k_s`$, $`L_s`$, and $`\lambda_s`$ multiply these outputs. With $`\Delta t=10800`$ s,

```math
K=\mathrm{softplus}(k_s f_K),
```

```math
L=\mathrm{softplus}(L_s f_L-4)/\Delta t,
```

```math
\lambda=\mathrm{sigmoid}(\lambda_s f_\lambda-4)(0.5/\Delta t).
```

Thus $`K\ge 0`$, $`L\ge 0`$, and $`0\le\lambda\le 0.5/\Delta t`$. The tendency passed to the time step is $`L-\lambda C`$, in $`\mu`$g m$`^{-3}`$ s$`^{-1}`$.

| Variable | Role in the model |
| --- | --- |
| blh, t2m, d2m, ssrd, wind speed, lsm | Inputs of both networks, after training-set standardization |
| u10, v10 | Eastward and northward 10 m wind in the advection term |
| PM2.5 | Concentration $C$ in the sink $`\lambda C`$ |

## 3. Spherical Geometry

Atmospheric transport is modeled on a two-dimensional spherical surface to account for the curvature of the Earth.

### 3.1 Spherical Coordinates

Let $`R = 6.371 \times 10^6`$ m be the Earth's radius. A point on the sphere is parameterized by longitude $`\theta`$ and latitude $`\phi`$:

```math
\mathbf{x}(\theta,\phi)
=
R
\begin{pmatrix}
\cos\phi\cos\theta \\
\cos\phi\sin\theta \\
\sin\phi
\end{pmatrix},
```

where

```math
\theta \in [0,2\pi), \qquad
\phi \in \left[-\frac{\pi}{2},\frac{\pi}{2}\right].
```

The spherical surface area element is

```math
dA = R^2\cos\phi d\theta d\phi,
```

which will be used in the surface integrals of the weak formulation.

### 3.2 Spherical Differential Operators

Let $`\mathbf{e}_\theta`$ and $`\mathbf{e}_\phi`$ denote the eastward and northward unit tangent vectors, respectively.

**Surface Gradient**

```math
\nabla_S C
=
\frac{1}{R\cos\phi}
\frac{\partial C}{\partial\theta}\mathbf{e}_\theta
+
\frac{1}{R}
\frac{\partial C}{\partial\phi}\mathbf{e}_\phi.
```

**Surface Divergence**

For a tangential vector field

```math
\mathbf{F}
=
F_\theta\mathbf{e}_\theta
+
F_\phi\mathbf{e}_\phi,
```

the surface divergence is

```math
\nabla_S\cdot\mathbf{F}
=
\frac{1}{R\cos\phi}
\left[
\frac{\partial F_\theta}{\partial\theta}
+
\frac{\partial(F_\phi\cos\phi)}{\partial\phi}
\right].
```

### 3.3 Governing Equation on the Sphere

The spherical advection–diffusion–reaction equation is

```math
\frac{\partial C}{\partial t}
+
\mathbf{u}\cdot\nabla_S C
=
\nabla_S\cdot(K\nabla_S C)
+
L-\lambda C,
```

where

```math
\mathbf{u}
=
u_\theta\mathbf{e}_\theta
+
u_\phi\mathbf{e}_\phi.
```

**Spherical Advection**

```math
\mathbf{u}\cdot\nabla_S C
=
\frac{u_\theta}{R\cos\phi}
\frac{\partial C}{\partial\theta}
+
\frac{u_\phi}{R}
\frac{\partial C}{\partial\phi}.
```

**Spherical Diffusion**

Substituting $`\mathbf{F}=K\nabla_S C`$ into the surface divergence gives

```math
\nabla_S\cdot(K\nabla_S C)
=
\frac{1}{R^2\cos^2\phi}
\frac{\partial}{\partial\theta}
\left(K\frac{\partial C}{\partial\theta}\right)
+
\frac{1}{R^2\cos\phi}
\frac{\partial}{\partial\phi}
\left(K\cos\phi\frac{\partial C}{\partial\phi}\right).
```

The spherical metric factors are incorporated into the weak formulation and finite element discretization.

### 3.4 Notation Reference

| Symbol | Description |
| --- | --- |
| $R$ | Earth's radius |
| $`\theta, \phi`$ | Longitude and latitude (radians) |
| $`\mathbf{e}_\theta`$, $`\mathbf{e}_\phi`$ | Eastward and northward unit tangent vectors |
| $`\mathbf{u}`$ | Horizontal wind velocity |
| $`u_\theta`$, $`u_\phi`$ | Eastward and northward wind components |
| $`\mathbf{F}`$ | Tangential vector field |
| $`F_\theta`$, $`F_\phi`$ | Eastward and northward components of $`\mathbf{F}`$ |
| $`\nabla_S`$ | Surface gradient operator |
| $`\nabla_S\cdot`$ | Surface divergence operator |
| $dA$ | Spherical surface area element |

## 4. Weak Formulation

### 4.1 Derivation of the Weak Form

Consider the advection–diffusion–reaction equation on a two-dimensional Euclidean domain $`\Omega\subset\mathbb{R}^2`$:

```math
\frac{\partial C}{\partial t}
+\mathbf{u}\cdot\nabla C
=
\nabla\cdot(K\nabla C)+L-\lambda C.
```

Multiplying the equation by a test function $v$, integrating over $`\Omega`$, and applying integration by parts to the diffusion term gives

```math
\int_\Omega v\nabla\cdot(K\nabla C) d\mathbf{x}
=
-\int_\Omega K\nabla v\cdot\nabla C d\mathbf{x}
+\int_{\partial\Omega}vK\nabla C\cdot\mathbf{n} ds.
```

Assuming a zero diffusive flux boundary condition,

```math
K\nabla C\cdot\mathbf{n}=0
\qquad\text{on }\partial\Omega,
```

we obtain the weak formulation:

```math
\int_\Omega v\frac{\partial C}{\partial t} d\mathbf{x}
+\int_\Omega v(\mathbf{u}\cdot\nabla C) d\mathbf{x}
+\int_\Omega K\nabla v\cdot\nabla C d\mathbf{x}
=
\int_\Omega v(L-\lambda C) d\mathbf{x}.
```

The weak formulation reduces the spatial differentiability requirement of $C$ by transferring one derivative from $C$ to the test function $v$.

The calculation above is the Euclidean derivation. The model itself is posed on a closed spherical surface, so there is no boundary integral. Longitude is periodic.

### 4.2 Choice of Test Functions

Let $`V=H^1(\Omega)`$ be the test function space. The weak formulation must hold for every test function $`v\in V`$.

For numerical approximation, we introduce a finite-dimensional subspace $`V_h\subset V`$:

```math
V_h=\mathrm{span}\lbrace N_1,N_2,\ldots,N_M\rbrace,
```

where $`N_i`$ are the basis functions and $M$ is the number of mesh nodes.

The approximate solution is expressed as

```math
C_h(\mathbf{x},t)
=
\sum_{j=1}^{M}C_j(t)N_j(\mathbf{x}).
```

Following the Galerkin method, the test functions are chosen from the same basis functions:

```math
v=N_i,\qquad i=1,2,\ldots,M.
```

This converts the continuous weak formulation into a finite-dimensional system of equations.

In this model, continuous piecewise linear (P1) basis functions are used as test functions. Their derivatives on each triangle are given in Sections 5.5 and 5.6.

### 4.3 Comparison of Strong and Weak Formulations

The following table compares the strong formulation using finite differences with the weak formulation using finite element methods.

| Aspect | Strong Formulation | Weak Formulation |
| --- | --- | --- |
| Computational cost | Numerical approximation of second-order derivatives | First-order derivatives and numerical integration, with additional assembly costs |
| Numerical approximation | Commonly discretized using finite differences | Supports continuous piecewise linear basis functions, but requires mesh construction and integration |
| Parallel computing | Supports grid-based node-wise parallel computation | Supports independent element-wise computation, followed by global assembly |
| Solution regularity | Requires higher spatial regularity | Accommodates solutions with limited spatial regularity |
| Numerical stability | Depends on the discretization and time-stepping scheme | Depends on the discretization and time-stepping scheme; may require additional stabilization |

## 5. Spatial Discretization

To numerically solve the weak formulation, the spherical domain is discretized into a triangular mesh using the finite element method (FEM).

### 5.1 Spatial Grid

The Earth's surface is discretized using a regular latitude–longitude grid with a spatial resolution of

```math
\Delta\theta=\Delta\phi=0.75^\circ.
```

The grid consists of 480 longitude points and 241 latitude points, defined by

```math
\theta_i=i\Delta\theta,
\qquad i=0,1,\ldots,479,
```

```math
\phi_j=\frac{\pi}{2}-j\Delta\phi,
\qquad j=0,1,\ldots,240.
```

Here, angular quantities are expressed in radians when used in numerical calculations.

Although the grid is uniform in angular coordinates, the physical distance between neighboring longitude points varies with latitude:

```math
h_\theta=R\cos\phi \Delta\theta,
\qquad
h_\phi=R\Delta\phi.
```

Therefore, spherical geometry must be taken into account when evaluating spatial derivatives and surface integrals.

### 5.2 Triangular Mesh

Each rectangular cell in the latitude–longitude grid is divided into two triangular elements.

Let the four vertices of a rectangular cell be

```math
\begin{aligned}
A&=(\theta_i,\phi_j),\\
B&=(\theta_{i+1},\phi_j),\\
C&=(\theta_i,\phi_{j+1}),\\
D&=(\theta_{i+1},\phi_{j+1}).
\end{aligned}
```

The cell is divided into two triangular elements:

```math
T_1=\triangle ABC,
\qquad
T_2=\triangle BCD.
```

The computational domain is represented as a collection of non-overlapping triangular elements:

```math
\overline{\Omega}_h
=
\bigcup_{e=1}^{N_e}\overline{T}_e,
```

where $`N_e`$ is the total number of triangular elements.

The integral of a function over the computational domain can therefore be decomposed into element-level integrals:

```math
\int_{\Omega_h} f dA
=
\sum_{e=1}^{N_e}
\int_{T_e} f dA.
```

This allows element-level contributions to be calculated independently before being assembled into the global system.

### 5.3 Triangular Gaussian Quadrature

#### 5.3.1 General Formulation

Gaussian quadrature approximates an integral over a triangular domain $T$ using a weighted sum of function values at selected quadrature points:

```math
\int_T f(\mathbf{x}) d\mathbf{x}
\approx
\lvert T\rvert\sum_{q=1}^{Q}w_qf(\mathbf{x}_q),
```

where:

| Parameter | Description |
| --- | --- |
| $`\lvert T\rvert`$ | Area of the triangular element |
| $Q$ | Number of quadrature points |
| $`\mathbf{x}_q`$ | The $q$-th quadrature point |
| $`w_q`$ | Normalized weight of the $q$-th quadrature point |

The normalized weights satisfy

```math
\sum_{q=1}^{Q}w_q=1.
```

In this model, a three-point quadrature rule is used, with quadrature points located at the midpoints of the three edges:

```math
\begin{aligned}
\mathbf{x}_{AB}&=\frac{A+B}{2},\\
\mathbf{x}_{BC}&=\frac{B+C}{2},\\
\mathbf{x}_{CA}&=\frac{C+A}{2}.
\end{aligned}
```

The corresponding weights are

```math
w_{AB}=w_{BC}=w_{CA}=\frac{1}{3}.
```

Therefore,

```math
\int_T f(\mathbf{x}) d\mathbf{x}
\approx
\frac{\lvert T\rvert}{3}
\left[
f(\mathbf{x}_{AB})
+f(\mathbf{x}_{BC})
+f(\mathbf{x}_{CA})
\right].
```

This quadrature rule is exact for polynomials of total degree at most two.

#### 5.3.2 Quadrature on the Spherical Surface

Let $T$ be a triangular element on the spherical surface and $`\widehat{T}`$ its corresponding triangle in the longitude–latitude parameter space.

Using the spherical surface area element

```math
dA=R^2\cos\phi d\theta d\phi,
```

the surface integral can be expressed as

```math
\int_T f dA
=
\int_{\widehat{T}}
f(\theta,\phi)R^2\cos\phi d\theta d\phi.
```

Applying the triangular Gaussian quadrature rule in the parameter space gives

```math
\int_T f dA
\approx
R^2\lvert\widehat{T}\rvert
\sum_{q=1}^{Q}
w_q f(\theta_q,\phi_q)\cos\phi_q.
```

For the three-point quadrature rule,

```math
\int_T f dA
\approx
\frac{R^2\lvert\widehat{T}\rvert}{3}
\left[
f_{AB}\cos\phi_{AB}
+f_{BC}\cos\phi_{BC}
+f_{CA}\cos\phi_{CA}
\right],
```

where $`f_{AB}`$, $`f_{BC}`$, and $`f_{CA}`$ denote the function values at the corresponding edge midpoints.

#### 5.3.3 Application to the Triangular Mesh

Consider the triangular element with vertices

```math
\begin{aligned}
A&=(\theta_i,\phi_j),\\
B&=(\theta_i+\Delta\theta,\phi_j),\\
C&=(\theta_i,\phi_j-\Delta\phi).
\end{aligned}
```

The area of the triangle in the parameter space is

```math
\lvert\widehat{T}\rvert=\frac{\Delta\theta\Delta\phi}{2}.
```

The three quadrature points are

```math
\begin{aligned}
\mathbf{x}_{AB}
&=
\left(
\theta_i+\frac{\Delta\theta}{2},
\phi_j
\right),\\
\mathbf{x}_{BC}
&=
\left(
\theta_i+\frac{\Delta\theta}{2},
\phi_j-\frac{\Delta\phi}{2}
\right),\\
\mathbf{x}_{CA}
&=
\left(
\theta_i,
\phi_j-\frac{\Delta\phi}{2}
\right).
\end{aligned}
```

Substituting these quadrature points and the parameter-space area into the spherical quadrature formula yields

```math
\int_T f dA
\approx
\frac{R^2\Delta\theta\Delta\phi}{6}
\left[
f_{AB}\cos\phi_j
+(f_{BC}+f_{CA})\cos\left(\phi_j-\frac{\Delta\phi}{2}\right)
\right].
```

That formula is for the element with its base on $`\phi_j`$ and its third vertex to the south. On the other element the base $AB$ lies on $`\phi_j-\Delta\phi`$, and the third vertex lies one grid step north of $B$. The same weights then give

```math
\int_T f dA
\approx
\frac{R^2\Delta\theta\Delta\phi}{6}
\left[
f_{AB}\cos(\phi_j-\Delta\phi)
+(f_{BC}+f_{CA})\cos\left(\phi_j-\frac{\Delta\phi}{2}\right)
\right].
```

### 5.4 Element-Level Weak Formulation

Using the conforming triangular mesh introduced above, the weak formulation can be decomposed into a sum of element-level integrals:

```math
\sum_{e=1}^{N_e}
\left[
\int_{T_e}v\frac{\partial C}{\partial t} dA
+\int_{T_e}v(\mathbf{u}\cdot\nabla_S C) dA
+\int_{T_e}K\nabla_S v\cdot\nabla_S C dA
-\int_{T_e}v(L-\lambda C) dA
\right]
=0.
```

Each element-level integral is evaluated using local basis functions and the triangular quadrature rule introduced in Section 5.3.

The following sections describe the discretization of each term over a single triangular element. On every element, $A$ is the western vertex of the constant-latitude edge, $B$ is the eastern vertex of that edge, and $C$ is the remaining vertex. For $`\triangle ABC`$ in Section 5.2, $C$ is one grid step south of $A$. For $`\triangle BCD`$, the same labels put $A$ and $B$ on $`\phi_j-\Delta\phi`$ and $C$ one grid step north of $B$.

A triangle whose base lies on the north or south pole is omitted from the assembled mass and transport matrices. The diffusion weight divides by $`\cos\phi`$ on the base edge, and $`\cos\phi=0`$ at the poles.

### 5.5 Element Diffusion Matrix

From the weak formulation, the element diffusion matrix is defined as

```math
D_{ij}^{(T)}
=
\int_T K\nabla_S N_i\cdot\nabla_S N_j dA,
\qquad i,j\in\{A,B,C\}.
```

Substituting the spherical gradient and surface area element gives

```math
D_{ij}^{(T)}
=
\int_{\widehat T}
K
\left(
\frac{1}{\cos\phi}
\frac{\partial N_i}{\partial\theta}
\frac{\partial N_j}{\partial\theta}
+
\cos\phi
\frac{\partial N_i}{\partial\phi}
\frac{\partial N_j}{\partial\phi}
\right)
d\theta d\phi.
```

For the element with $C$ one grid step south of $A$, the P1 derivatives satisfy $`\partial_\theta N_C=0`$ and $`\partial_\phi N_B=0`$. The products of these derivatives are

```math
\left[
\partial_\theta N_i\partial_\theta N_j
\right]_{i,j}
=
\frac{1}{\Delta\theta^2}
\begin{pmatrix}
1 & -1 & 0\\
-1 & 1 & 0\\
0 & 0 & 0
\end{pmatrix},
```

```math
\left[
\partial_\phi N_i\partial_\phi N_j
\right]_{i,j}
=
\frac{1}{\Delta\phi^2}
\begin{pmatrix}
1 & 0 & -1\\
0 & 0 & 0\\
-1 & 0 & 1
\end{pmatrix}.
```

Therefore, the diffusion matrix can be decomposed into longitudinal and latitudinal contributions.

Using edge-midpoint quadrature, define

```math
\alpha_T
=
\frac{\Delta\phi}{6\Delta\theta}
\left(
\frac{K_{AB}}{\cos\phi_{AB}}
+
\frac{K_{BC}}{\cos\phi_{BC}}
+
\frac{K_{CA}}{\cos\phi_{CA}}
\right),
```

```math
\beta_T
=
\frac{\Delta\theta}{6\Delta\phi}
\left(
K_{AB}\cos\phi_{AB}
+
K_{BC}\cos\phi_{BC}
+
K_{CA}\cos\phi_{CA}
\right),
```

where the diffusion coefficient at each edge midpoint is approximated by the average of its endpoint values.

Since vertices A and B share the same latitude,

```math
\phi_{AB}=\phi_A=\phi_B,
\qquad
\phi_{BC}=\phi_{CA}
=\frac{\phi_A+\phi_C}{2}.
```

When $C$ is one grid step south of $A$, edge-midpoint quadrature gives

```math
\mathbf D^{(T)}
=
\begin{pmatrix}
\alpha_T+\beta_T & -\alpha_T & -\beta_T\\
-\alpha_T & \alpha_T & 0\\
-\beta_T & 0 & \beta_T
\end{pmatrix}.
```

On the other element, $C$ is one grid step north of $B$, so $`\partial_\phi N_A=0`$ and $`\partial_\theta N_C=0`$. The same $`\alpha_T`$ and $`\beta_T`$ then give

```math
\mathbf D^{(T)}
=
\begin{pmatrix}
\alpha_T & -\alpha_T & 0\\
-\alpha_T & \alpha_T+\beta_T & -\beta_T\\
0 & -\beta_T & \beta_T
\end{pmatrix}.
```

For nonnegative $K$ and elements away from the poles, both matrices are symmetric and positive semidefinite. Their row sums are zero, so a spatially constant concentration produces no diffusion.

### 5.6 Element Advection Matrix

From the weak formulation, the element advection matrix is defined as

```math
A_{ij}^{(T)}
=
\int_T N_i(\mathbf{u}\cdot\nabla_S N_j) dA,
\qquad i,j\in\{A,B,C\}.
```

Substituting the spherical gradient and surface area element gives

```math
A_{ij}^{(T)}
=
R\int_{\widehat T}
N_i
\left(
u\frac{\partial N_j}{\partial\theta}
+
v\cos\phi\frac{\partial N_j}{\partial\phi}
\right)
d\theta d\phi.
```

Let $`\Delta\theta>0`$ and $`\Delta\phi>0`$ be the radian grid spacings. The longitude step is always this positive $`\Delta\theta`$, including from the last meridian to the first. The signed latitude step is $`h_\phi=\phi_C-\phi_A`$, so $`h_\phi=-\Delta\phi`$ when $C$ lies south of $A$ and $`h_\phi=\Delta\phi`$ when $C$ lies north of $B$. In the formulas below, $`h_\theta=\Delta\theta`$.

For the element with $C$ south of $A$, the P1 derivatives are

```math
\begin{pmatrix}
\partial_\theta N_A &
\partial_\theta N_B &
\partial_\theta N_C
\end{pmatrix}
=
\frac{1}{h_\theta}
\begin{pmatrix}
-1 & 1 & 0
\end{pmatrix},
```

```math
\begin{pmatrix}
\partial_\phi N_A &
\partial_\phi N_B &
\partial_\phi N_C
\end{pmatrix}
=
\frac{1}{h_\phi}
\begin{pmatrix}
-1 & 0 & 1
\end{pmatrix}.
```

Using edge-midpoint quadrature and the values of the P1 basis functions at the edge midpoints, define the longitudinal contribution vector

```math
\boldsymbol{\gamma}_T
=
\frac{R\Delta\theta\Delta\phi}{12h_\theta}
\begin{pmatrix}
u_{AB}+u_{CA}\\
u_{AB}+u_{BC}\\
u_{BC}+u_{CA}
\end{pmatrix},
```

and the latitudinal contribution vector

```math
\boldsymbol{\eta}_T
=
\frac{R\Delta\theta\Delta\phi}{12h_\phi}
\begin{pmatrix}
v_{AB}\cos\phi_{AB}+v_{CA}\cos\phi_{CA}\\
v_{AB}\cos\phi_{AB}+v_{BC}\cos\phi_{BC}\\
v_{BC}\cos\phi_{BC}+v_{CA}\cos\phi_{CA}
\end{pmatrix},
```

where the wind velocities at each edge midpoint are approximated by the average of their endpoint values.

When $C$ is south of $A$, the element matrix is the sum of these two contributions:

```math
\mathbf A^{(T)}
=
\boldsymbol{\gamma}_T
\begin{pmatrix}
-1 & 1 & 0
\end{pmatrix}
+
\boldsymbol{\eta}_T
\begin{pmatrix}
-1 & 0 & 1
\end{pmatrix}.
```

The resulting quadrature-based element advection matrix is

```math
\mathbf A^{(T)}
=
\begin{pmatrix}
-\gamma_A-\eta_A & \gamma_A & \eta_A\\
-\gamma_B-\eta_B & \gamma_B & \eta_B\\
-\gamma_C-\eta_C & \gamma_C & \eta_C
\end{pmatrix}.
```

On the element with $C$ north of $B$, the latitude derivatives are $`(0,-1,1)/h_\phi`$ instead of $`(-1,0,1)/h_\phi`$. With the same $`\boldsymbol{\gamma}_T`$ and $`\boldsymbol{\eta}_T`$,

```math
\mathbf A^{(T)}
=
\begin{pmatrix}
-\gamma_A & \gamma_A-\eta_A & \eta_A\\
-\gamma_B & \gamma_B-\eta_B & \eta_B\\
-\gamma_C & \gamma_C-\eta_C & \eta_C
\end{pmatrix}.
```

The advection matrix is generally nonsymmetric and depends on the wind at the current time. Both orientations have zero row sums, so a spatially constant concentration produces no advection.

## 6. SUPG Stabilization

### 6.1 Limitation of the Galerkin Method

The Galerkin method in Section 4 uses the same basis for the trial and test functions. It is accurate when diffusion smooths the concentration. When advection dominates, the physical diffusivity $K$ leaves the shortest grid scales under-resolved, and the P1 solution can oscillate, including to negative values.

On an element $T$, the balance of advection and diffusion is the element Péclet number

```math
\mathrm{Pe}_T
=
\frac{\lVert\mathbf{u}\rVert h_T}{2K},
```

where $`h_T`$ is the characteristic element length defined in Section 6.3. Diffusion dominates when $`\mathrm{Pe}_T\ll 1`$, and advection dominates when $`\mathrm{Pe}_T\gg 1`$. Both regimes occur here, because the learned $K$ and the resolved wind change from cell to cell.

A larger $K$ would damp those oscillations and would also smear gradients across the wind. The stabilization below acts only along the streamline.

### 6.2 Stabilized Weak Formulation

Streamline upwind Petrov–Galerkin (SUPG) stabilization replaces the test function on each element by

```math
\tilde v
=
v+\tau_T\mathbf{u}\cdot\nabla_S v,
```

where $`\tau_T\ge 0`$ sets the amount of stabilization on that element. The term retained from this modified test function is the streamline diffusion

```math
\mathcal{S}(C,v)
=
\sum_{T}
\int_T
\tau_T
(\mathbf{u}\cdot\nabla_S v)
(\mathbf{u}\cdot\nabla_S C)
dA.
```

The sum runs over the triangles of Section 5.4, and elements based on a pole are omitted in the same way. The time derivative, the physical diffusion, and the source keep the Galerkin test function $v$.

Adding $`\mathcal{S}`$ to the spherical weak form gives

```math
\int_{\Omega_h} v\frac{\partial C}{\partial t} dA
+
\int_{\Omega_h} v(\mathbf{u}\cdot\nabla_S C) dA
+
\int_{\Omega_h} K\nabla_S v\cdot\nabla_S C dA
+
\mathcal{S}(C,v)
=
\int_{\Omega_h} v(L-\lambda C) dA.
```

The integrand of $`\mathcal{S}`$ is the square of the streamline derivative of $C$. A constant concentration produces $`\mathcal{S}=0`$.

### 6.3 Stabilization Parameter

On each triangle, $`\tau_T`$ is constant. Label the vertices as in Section 5.4: $A$ and $B$ lie on the base latitude $`\phi_b`$, and $C$ lies at $`\phi_C`$. The parameter uses the centroid latitude, the mean of the three vertex winds, and the mean of the three vertex diffusivities,

```math
\phi_h=\frac{2\phi_b+\phi_C}{3},
\qquad
h_T=R\cos\phi_h \Delta\theta,
```

```math
\bar{\mathbf{u}}
=
\frac{\mathbf{u}_A+\mathbf{u}_B+\mathbf{u}_C}{3},
\qquad
\bar K
=
\frac{K_A+K_B+K_C}{3}.
```

The length $`h_T`$ is the zonal arc at the centroid, so it follows the latitude spacing of the grid. With $`\Delta t=10800`$ s,

```math
\tau_T
=
\left[
\left(\frac{2}{\Delta t}\right)^2
+
\left(\frac{2\lVert\bar{\mathbf{u}}\rVert}{h_T}\right)^2
+
\left(\frac{4\bar K}{h_T^2}\right)^2
\right]^{-1/2}.
```

The three terms are the inverse time step, the inverse advective transit time, and the inverse diffusive time. If $`\bar{\mathbf{u}}=\mathbf{0}`$ and $`\bar K=0`$, then $`\tau_T=\Delta t/2`$.

| Quantity | Definition on $T$ |
| --- | --- |
| $`\phi_h`$ | Centroid latitude $`(2\phi_b+\phi_C)/3`$ |
| $`h_T`$ | Zonal arc $`R\cos\phi_h \Delta\theta`$ |
| $`\bar{\mathbf{u}}`$, $`\bar K`$ | Means of the vertex wind and vertex diffusivity |
| $`\tau_T`$ | Stabilization parameter, in seconds |

### 6.4 Element Stabilization Matrix

The element matrix of $`\mathcal{S}`$ is

```math
B_{ij}^{(T)}
=
\int_T
\tau_T
(\mathbf{u}\cdot\nabla_S N_i)
(\mathbf{u}\cdot\nabla_S N_j)
dA,
\qquad i,j\in\{A,B,C\}.
```

The P1 derivatives are constant on $T$ and are the derivatives in Section 5.6. The wind at an edge midpoint is the average of the two endpoint values. At an edge midpoint $e$,

```math
q_j^{(e)}
=
\frac{u_e}{R\cos\phi_e}
\partial_\theta N_j
+
\frac{v_e}{R}
\partial_\phi N_j.
```

Because $`\tau_T`$ does not vary inside the element, edge-midpoint quadrature gives

```math
B_{ij}^{(T)}
=
\tau_T
\frac{R^2\Delta\theta\Delta\phi}{6}
\sum_{e\in\{AB,BC,CA\}}
\cos\phi_e
q_i^{(e)}
q_j^{(e)}.
```

The weights and the cosine factors are those of Section 5.3. The matrix is symmetric. For $`\tau_T\ge 0`$ it is positive semidefinite. Its row sums are zero, because $`\partial N_A+\partial N_B+\partial N_C=0`$, so a constant concentration produces no SUPG tendency. Both element orientations use this formula. As in Section 5.6, the latitude derivatives are $`(-1,0,1)/h_\phi`$ when $C$ lies south of $A$, and $`(0,-1,1)/h_\phi`$ when $C$ lies north of $B$.

### 6.5 Assembly and Time Step

The element matrices $A$, $D$, and $B$ are assembled on the mesh of Section 5.4. The lumped mass at a node is the integral of the corresponding basis function, with the same quadrature,

```math
M_i=\int_{\Omega_h} N_i dA.
```

The mass matrix $M$ is the diagonal matrix of these nodal values. One forward-Euler step then advances the nodal concentration by

```math
\mathbf{C}^{n+1}
=
\max\left(
\mathbf{C}^{n}
+
\Delta t
\left[
(L-\lambda C)^{n}
+
M^{-1}\mathbf{r}^{n}
\right],
0
\right),
```

```math
\mathbf{r}^{n}
=
-\left(A^{n}+D^{n}+B^{n}\right)\mathbf{C}^{n}.
```

The source tendency $`(L-\lambda C)^{n}`$ is added at the nodes. Division by $M$ is applied to the assembled residual of advection, physical diffusion, and streamline diffusion. The matrix $D$ is the diffusion matrix of Section 5.5. The matrix $B$ depends on $`\Delta t`$ through $`\tau_T`$. The truncation $`\max(\cdot,0)`$ keeps the forecast concentration nonnegative. The step is explicit, so $`\Delta t`$ still has to resolve the advective and diffusive scales on the grid.

## 8. Learning Objective

The hybrid model learns the diffusivity $`K`$, the source $`L`$, and the removal coefficient $`\lambda`$ inside the governing equation. The network does not output the concentration. The finite-element step of Section 6.5 advances the observed field $`C^n`$ by one interval of $`\Delta t=10800`$ s, and the training loss compares that forecast with the reference field $`C^{n+1}`$.

The minimized objective is an area-weighted Smooth L1 loss plus a penalty on negative parameter scales. The $`L^2`$ norm, the $`H^1`$ seminorm, and the area-weighted regression scores in Section 8.3 are diagnostics. They are not terms in the training loss.

### 8.1 Prediction Loss

Let $`X^n`$ denote the meteorological inputs at the current step, and let $`\theta`$ collect the encoder weights and the per-cell scales $`k_s`$, $`L_s`$, and $`\lambda_s`$. The forecast map is

```math
\widehat{\mathbf{C}}^{n+1}
=
\mathcal{F}_{\theta}(\mathbf{C}^{n},X^n).
```

The residual at a node is measured in $`\mu`$g m$`^{-3}`$. With threshold $`1`$, Smooth L1 is quadratic for small errors and linear for large ones:

```math
\ell(e)
=
\begin{cases}
\tfrac12 e^2, & |e|<1,\\[4pt]
|e|-\tfrac12, & |e|\ge 1.
\end{cases}
```

The weight at node $`i`$ is the lumped mass of Section 6.5, normalized so that the weights sum to one:

```math
w_i
=
\frac{M_i}{\sum_{j=1}^{N}M_j}.
```

A polar node therefore contributes in proportion to its spherical area. The prediction loss is the weighted mean

```math
\mathcal{L}_{\mathrm{data}}
=
\sum_{i=1}^{N}
w_i\,
\ell\!\left(\widehat{C}_i^{n+1}-C_i^{n+1}\right).
```

### 8.2 Scale Penalty

The time step already applies $`\max(\cdot,0)`$ to the forecast, so the concentration passed to the loss is nonnegative. A penalty on negative concentrations would be zero and would not produce a parameter gradient.

The penalty that is minimized acts on the scales. A negative scale reverses the sign of the corresponding network output before the softplus or sigmoid in Section 2.5. With $`N`$ nodes,

```math
\mathcal{L}_{\mathrm{scale}}
=
\frac{1}{3N}
\sum_{i=1}^{N}
\left[
\min(k_{s,i},0)^2
+
\min(L_{s,i},0)^2
+
\min(\lambda_{s,i},0)^2
\right].
```

The sum is an unweighted mean over the three scale fields. It is zero when every scale is nonnegative.

### 8.3 Total Loss and Reported Scores

The training objective is

```math
\mathcal{L}(\theta)
=
\mathcal{L}_{\mathrm{data}}
+
\mathcal{L}_{\mathrm{scale}},
```

and the learned parameters are a minimizer

```math
\theta^*
=
\arg\min_{\theta}
\mathcal{L}(\theta).
```

After each update, the same forecast is scored without changing $`\theta`$. The area weights are again $`w_i`$. Writing $`e_i=\widehat{C}_i^{n+1}-C_i^{n+1}`$ and $`\bar C=\sum_i w_i C_i^{n+1}`$,

```math
\mathrm{RMSE}
=
\left(\sum_{i=1}^{N}w_i e_i^2\right)^{1/2},
\qquad
\mathrm{MAE}
=
\sum_{i=1}^{N}w_i|e_i|,
```

```math
\mathrm{NMB}
=
100\,
\frac{\sum_{i=1}^{N}w_i e_i}{\bar C},
\qquad
R^2
=
1-
\frac{\sum_{i=1}^{N}w_i e_i^2}
{\sum_{i=1}^{N}w_i(C_i^{n+1}-\bar C)^2}.
```

The same nodal error is also measured in the spherical norms of Sections 3 and 5. These two norms are not part of $`\mathcal{L}`$. With $`e=\widehat{C}^{n+1}-C^{n+1}`$,

```math
\|e\|_{L^2(\Omega)}
=
\left(\int_{\Omega}e^2\,dA\right)^{1/2},
\qquad
|e|_{H^1(\Omega)}
=
\left(\int_{\Omega}\|\nabla_S e\|^2\,dA\right)^{1/2}.
```

The integrals use the edge-midpoint rule of Section 5.3 on the P1 interpolant of $`e`$. In the seminorm the factors of $`R`$ cancel between $`\|\nabla_S e\|^2`$ and $`dA`$. Triangles whose base lies on a pole are omitted, as they are in the diffusion matrix. One explicit step changes $`\nabla_S C`$ only by $`\Delta t`$ times the gradient of the tendency, so the seminorm of the forecast field itself is dominated by the observed field $`C^n`$. The quantity reported here is the seminorm of the error $`e`$, not of $`\widehat{C}`$.

| Quantity | Definition | In $`\mathcal{L}`$ |
| --- | --- | --- |
| $`\mathcal{L}_{\mathrm{data}}`$ | $`\sum_i w_i\,\ell(e_i)`$, Smooth L1, $`\sum_i w_i=1`$ | yes |
| $`\mathcal{L}_{\mathrm{scale}}`$ | Mean square of the negative parts of $`k_s`$, $`L_s`$, $`\lambda_s`$ | yes |
| RMSE, MAE | Area-weighted root mean square and mean absolute error of $`e`$ | no |
| NMB, $`R^2`$ | Area-weighted bias and coefficient of determination | no |
| $`\|e\|_{L^2}`$ | Spherical $`L^2`$ norm of the forecast error | no |
| $`\|e\|_{H^1}`$ | Spherical $`H^1`$ seminorm of the forecast error | no |

## 9. Differentiable PDE Solver

### 9.1 Parameterized Numerical Solver

The trainable map supplies the coefficients of Section 2.5 at each node,

```math
K=K_{\theta}(X),
\qquad
L=L_{\theta}(X),
\qquad
\lambda=\lambda_{\theta}(X).
```

All three depend on the meteorological input $`X`$. The concentration enters the tendency only through the product $`\lambda C`$.

The weak form in Section 4 puts $`L-\lambda C`$ on the right-hand side. With the lumped mass, that load is the nodal vector

```math
\mathbf{F}_{\theta}(\mathbf{C})
=
M(L_{\theta}-\lambda_{\theta}\mathbf{C}).
```

It depends on the unknown concentration, so it is not an external load. The reaction term may equally be moved to the left-hand side. The semi-discrete system, including SUPG, is

```math
M\frac{d\mathbf{C}}{dt}
+
\left(A+D_{\theta}+B_{\theta}\right)\mathbf{C}
=
\mathbf{F}_{\theta}(\mathbf{C}).
```

The advection matrix $`A`$ depends on the resolved wind. The diffusion matrix $`D_{\theta}`$ depends on $`K_{\theta}`$. The stabilization matrix $`B_{\theta}`$ depends on $`K_{\theta}`$ through $`\tau_T`$, and also on the wind and on $`\Delta t`$.

One forward-Euler step, followed by the truncation of Section 6.5, is

```math
\widehat{\mathbf{C}}^{n+1}
=
\max\!\left(
\mathbf{C}^{n}
+
\Delta t\,
M^{-1}
\left[
\mathbf{F}_{\theta}(\mathbf{C}^{n})
-
\left(A^{n}+D_{\theta}^{n}+B_{\theta}^{n}\right)\mathbf{C}^{n}
\right],
0
\right).
```

Because $`\mathbf{F}_{\theta}(\mathbf{C}^{n})=M(L-\lambda C)^{n}`$ and $`\mathbf{r}^{n}=-(A^{n}+D_{\theta}^{n}+B_{\theta}^{n})\mathbf{C}^{n}`$, this is the same update as Section 6.5:

```math
\widehat{\mathbf{C}}^{n+1}
=
\max\!\left(
\mathbf{C}^{n}
+
\Delta t
\left[
(L-\lambda C)^{n}
+
M^{-1}\mathbf{r}^{n}
\right],
0
\right).
```

The forecast map $`\mathcal{F}_{\theta}`$ is this step.

### 9.2 Gradient Propagation

Element integration, sparse assembly, division by the lumped mass, the Euler update, and the truncation are tensor operations. The loss depends on $`\theta`$ only through $`K_{\theta}`$, $`L_{\theta}`$, and $`\lambda_{\theta}`$, and then through $`D_{\theta}`$, $`B_{\theta}`$, and $`\mathbf{F}_{\theta}`$. Automatic differentiation applies the chain rule along that path.

Let $`\mathbf{C}^{n+1/2}`$ denote the field before the truncation, so that $`\widehat{C}_i^{n+1}=\max(C_i^{n+1/2},0)`$. At a node where $`C_i^{n+1/2}>0`$, the local derivative of the truncation is $`1`$. Where $`C_i^{n+1/2}<0`$, the forecast is replaced by zero and that node passes no gradient. The derivative is set-valued at zero.

### 9.3 End-to-End Optimization

The scales and the encoder weights are updated by Adam from the gradient of $`\mathcal{L}`$. Before the update, the gradient is scaled so that its global norm is at most $`1`$. The source scale, the removal scale, and the diffusivity scale have separate step sizes. The encoder weights use the step size $`10^{-5}`$.

The solver is inside the computation that produces $`\mathcal{L}`$. Its matrices are rebuilt from the current $`K_{\theta}`$, $`L_{\theta}`$, and $`\lambda_{\theta}`$ at every training step.

## 10. Mathematical Properties and Limitations

The hybrid model keeps the advection–diffusion–reaction equation, the P1 discretization, and the SUPG term. The learned coefficients and the explicit step still limit what can be concluded from a small forecast error.

### 10.1 Numerical Stability

The Galerkin advection term can oscillate where the mesh Péclet number is large. SUPG adds diffusion along streamlines and removes the pure Galerkin tendency of a constant field, as shown by the zero row sums of $`B`$ in Section 6.4. That spatial term does not remove the stability restriction of forward Euler.

The explicit step has to resolve the advective transit time, the diffusive time, and the removal time on the local mesh size. Because $`K`$ and $`\lambda`$ are predicted and can vary in space and time, a coefficient field that is admissible on one step can violate that restriction on another. The training loss uses one step of $`\Delta t=10800`$ s from an observed field. It does not constrain a recursive rollout.

### 10.2 Spatial and Temporal Convergence

For a diffusion-dominated problem with a smooth solution, the standard estimate for continuous piecewise linears gives

```math
\|C-C_h\|_{L^2(\Omega)}
=
O(h^2),
\qquad
|C-C_h|_{H^1(\Omega)}
=
O(h).
```

In an advection-dominated regime the analysis is usually done in a streamline-diffusion norm, and the $`L^2`$ rate is then of order $`h^{3/2}`$ rather than $`h^2`$. The present mesh, the edge-midpoint quadrature, and the lumped mass are further restrictions on that estimate.

Forward Euler has local truncation $`O(\Delta t^2)`$ and global error $`O(\Delta t)`$ when it discretizes one fixed semi-discrete operator. Here the stabilization parameter $`\tau_T`$ depends on $`\Delta t`$. For small $`\Delta t`$, Section 6.3 gives $`\tau_T\sim\Delta t/2`$, so the SUPG contribution to a single step is $`O(\Delta t^2)`$. The physical operator can still contribute a first-order global time error. A rate for the assembled scheme has to be measured on a solution that is known exactly.

The forecast error of the hybrid model also includes the missing physics, the error in $`(K,L,\lambda)`$, and the error in the meteorological and PM2.5 fields:

```math
E_{\mathrm{total}}
\lesssim
E_{\mathrm{space}}
+
E_{\mathrm{time}}
+
E_{\mathrm{physics}}
+
E_{\mathrm{ML}}
+
E_{\mathrm{data}}.
```

The first two terms are the part carried by the PDE solver. The learned coefficients carry $`E_{\mathrm{ML}}`$. On the problems below, that term, together with the physics missing from the horizontal equation, accounts for essentially the whole forecast error.

A fixed-coefficient test removes the networks and turns SUPG off. It integrates a smooth exact solution on the sphere for 6 h with $`\Delta t=90`$ s and with constant $`K`$, $`L`$, and $`\lambda`$. The relative errors are $`\|C_h-C\|_{L^2}/\|C\|_{L^2}`$ and $`|C_h-C|_{H^1}/|C|_{H^1}`$. At $`0.75^\circ`$ they are $`3.2\times 10^{-6}`$ and $`4.7\times 10^{-4}`$.

The hybrid model is a different experiment: each grid is trained on 2022 and scored on January 2023 against EAC4, with $`\Delta t=10800`$ s and with SUPG on. Its $`L^2`$ and $`H^1`$ columns are the absolute forecast errors of Section 8.3, averaged over the month. They are not relative to the exact-solution test, because the two solutions have different magnitudes.

| Grid | Solver rel. $`L^2`$ | Solver rel. $`H^1`$ | Forecast $`L^2`$ | Forecast $`H^1`$ | RMSE ($\mu$g m$`^{-3}`$) |
| --- | --- | --- | --- | --- | --- |
| $`0.75^\circ`$ | $`3.2\times 10^{-6}`$ | $`4.7\times 10^{-4}`$ | $`2.23\times 10^{8}`$ | $`4.53\times 10^{3}`$ | 11.46 |
| $`1.5^\circ`$ | $`8.8\times 10^{-6}`$ | $`8.9\times 10^{-4}`$ | $`1.97\times 10^{8}`$ | $`2.52\times 10^{3}`$ | 10.74 |
| $`2.25^\circ`$ | $`2.0\times 10^{-5}`$ | $`1.3\times 10^{-3}`$ | $`1.60\times 10^{8}`$ | $`1.38\times 10^{3}`$ | 8.76 |
| $`3.0^\circ`$ | $`3.5\times 10^{-5}`$ | $`1.8\times 10^{-3}`$ | $`1.69\times 10^{8}`$ | $`1.30\times 10^{3}`$ | 9.73 |

Refining the mesh from $`3^\circ`$ to $`0.75^\circ`$ reduces the solver error, as the P1 estimate suggests, but the forecast RMSE stays near 10 $\mu$g m$`^{-3}`$. The discretization is therefore a small part of $`E_{\mathrm{total}}`$. The leading part is $`E_{\mathrm{ML}}`$: after $`K`$, $`L`$, and $`\lambda`$ have been fit, the one-step residual remains about 10 $\mu$g m$`^{-3}`$ on every grid in the table. The $`H^1`$ column falls on coarser grids because a coarse forecast has a smaller surface gradient. The concentration RMSE stays at the same magnitude.

### 10.3 Physical Conservation

Let $`Q(t)=\int_{\Omega}C\,dA`$ be the area integral of the concentration. The computational domain is the closed spherical surface of Section 3, so there is no boundary flux. Section 4.1 records the same fact for the weak form. Integrating the governing equation and using

```math
\int_{\Omega}\mathbf{u}\cdot\nabla_S C\,dA
=
-\int_{\Omega}C\nabla_S\cdot\mathbf{u}\,dA
```

gives

```math
\frac{dQ}{dt}
=
\int_{\Omega}
\left(
L-\lambda C+C\nabla_S\cdot\mathbf{u}
\right)dA.
```

The wind-divergence integral is produced by the non-conservative advection term $`\mathbf{u}\cdot\nabla_S C`$. The conservative form $`\nabla_S\cdot(\mathbf{u}C)`$ integrates to zero over the closed surface, and then $`dQ/dt`$ reduces to the integral of $`L-\lambda C`$. With the non-conservative form, a divergent wind changes $`Q`$ even where $`L=\lambda=0`$.

The diffusion matrix and the SUPG matrix are symmetric and have zero row sums, so they do not change the discrete integral $`\sum_i M_i C_i`$. The advection matrix has zero row sums but is nonsymmetric, so its contribution to that sum is the discrete counterpart of the wind divergence. The nodal source $`L-\lambda C`$ changes the sum by construction. The truncation $`\max(\cdot,0)`$ changes individual nodes and has no compensating flux.

The variable $`C`$ is a near-surface concentration in $`\mu`$g m$`^{-3}`$. The integral $`Q`$ is not the PM2.5 mass of an atmospheric column. Vertical transport and mixing are represented only through the learned coefficients $`L`$ and $`\lambda`$.

### 10.4 Parameter Identifiability

The training loss constrains the one-step map $`\mathcal{F}_{\theta}`$, not the coefficients separately. Distinct parameters can produce the same forecast,

```math
\mathcal{F}_{\theta_1}(C,X)
\approx
\mathcal{F}_{\theta_2}(C,X),
\qquad
\theta_1\neq\theta_2.
```

Part of this multiplicity is algebraic. The scales and the network outputs enter $`K`$, $`L`$, and $`\lambda`$ only through the products in Section 2.5, so many values of $`\theta`$ represent the same coefficient fields.

The split between $`L`$ and $`\lambda`$ is narrower than an arbitrary tradeoff. Both coefficients depend on the meteorology $`X`$ and not on $`C`$, so at a fixed $`X`$ the tendency $`L-\lambda C`$ is affine in $`C`$: the intercept is $`L`$ and the slope is $`-\lambda`$. One concentration field determines only the combination $`L-\lambda C`$. A second field at the same $`X`$ and a different $`C`$ separates the intercept from the slope. In the training set $`X`$ changes from step to step, so this separation is only partial.

The diffusivity is less directly constrained. The SUPG coefficient $`\tau_T`$ depends on $`K`$, and the streamline diffusion acts in the same residual as $`\nabla_S\cdot(K\nabla_S C)`$. A one-step concentration error can be reduced by changing either contribution.

The learned fields are therefore effective coefficients of this discretization. Agreement with the reference concentration does not identify a unique atmospheric diffusivity, emission, or lifetime. Independent observations and a sensitivity analysis of $`(K,L,\lambda)`$ are required for that identification.

### 10.5 Computational Complexity

Each triangle carries three P1 basis functions, so the local advection, diffusion, and SUPG matrices are $`3\times 3`$. For a fixed network width their construction is $`O(1)`$ work per element. The mesh of Section 5 has $`O(N)`$ elements and $`O(N)`$ nodes, and the lumped mass inverse is diagonal, so one explicit step costs

```math
O(N)
```

operations. A rollout of $`T`$ steps, or a pass over $`T`$ training times, costs

```math
O(TN).
```

At fixed resolution the cost is linear in the number of steps. The reverse mode that evaluates $`\nabla_{\theta}\mathcal{L}`$ has the same order in $`N`$ and $`T`$, with a larger constant, because it revisits the assembled element operations. Those element operations are independent across triangles and run as tensor kernels on a GPU.
