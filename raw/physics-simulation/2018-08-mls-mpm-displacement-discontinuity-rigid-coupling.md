# A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling

> Source: https://doi.org/10.1145/3197517.3201293 (ACM Transactions on Graphics, Vol. 37, No. 4, Article 150, August 2018)
> Collected: 2026-07-04
> Published: 2018-08

Authors: Yuanming Hu (MIT CSAIL), Yu Fang (Tsinghua University), Ziheng Ge (University of Science and Technology of China), Ziyin Qu (University of Pennsylvania), Yixin Zhu (University of California, Los Angeles), Andre Pradhana (University of Pennsylvania), Chenfanfu Jiang (University of Pennsylvania)

ACM Reference Format: Yuanming Hu, Yu Fang, Ziheng Ge, Ziyin Qu, Yixin Zhu, Andre Pradhana, and Chenfanfu Jiang. 2018. A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling. ACM Trans. Graph. 37, 4, Article 150 (August 2018), 14 pages. DOI = 10.1145/3197517.3201293

Additional Key Words and Phrases: Material Point Method (MPM), moving least squares, cutting, discontinuity, distance field, rigid coupling

---

## Abstract

Our method allows MPM to handle world space material cutting, complex thin boundaries and natural two-way rigid body coupling. In this paper, we introduce the Moving Least Squares Material Point Method (MLS-MPM). MLS-MPM naturally leads to the formulation of Affine Particle-In-Cell (APIC) [Jiang et al. 2015] and Polynomial Particle-In-Cell [Fu et al. 2017] in a way that is consistent with a Galerkin-style weak form discretization of the governing equations. Additionally, it enables a new stress divergence discretization that effortlessly allows all MPM simulations to run two times faster than before. We also develop a Compatible Particle-In-Cell (CPIC) algorithm on top of MLS-MPM. Utilizing a colored distance field representation and a novel compatibility condition for particles and grid nodes, our framework enables the simulation of various new phenomena that are not previously supported by MPM, including material cutting, dynamic open boundaries, and two-way coupling with rigid bodies. MLS-MPM with CPIC is easy to implement and friendly to performance optimization.

CCS Concepts: • Computing methodologies → Physical simulation;

## 1. Introduction

Since the pioneering work of Terzopoulos et al. [1988], simulating topologically changing materials has been a popular research topic in graphics. Among various topics, fracture and cutting of deformable objects are most intensively explored. The goal of breaking mesh connectivity has led to techniques such as local remeshing [O'Brien et al. 2002; O'Brien and Hodgins 1999], the Virtual Node Algorithm (VNA) [Hegemann et al. 2013; Molino et al. 2005; Wang et al. 2014] and the eXtended Finite Element Method (XFEM) [Koschier et al. 2017]. Maintaining remeshing quality efficiently and robustly can be complicated. While VNA and XFEM reduce some difficulty, they impose additional challenges like floating point arithmetic in degenerate scenarios and self-collision on embedded surfaces.

Compared to mesh-based approaches, meshless animation of solid topology change was shown to be promising by Pauly et al. [2005]. More recently, the Material Point Method (MPM) [Sulsky et al. 1995] emerged as an effective choice for various materials and gained popularity in VFX and in animations such as Disney's Frozen [Stomakhin et al. 2013]. Utilizing both meshless Lagrangian particles and a background Eulerian grid, MPM has become advantageous in simulating multi-physics phenomena, as shown in [Stomakhin et al. 2014] and [Tampubolon et al. 2017]. In contrast to FEM, MPM automatically supports arbitrarily extreme topologically changing dynamics including material split and merge. It also does not suffer from boundary difficulties such as the tensile instability in Smoothed Particle Hydrodynamics (SPH).

Despite its high efficacy in many situations, traditional MPM fails to model sharp separation of material points and cannot represent discontinuous velocities. We show a 2D cutting example in Fig. 2. Directly colliding with a thin level set (Fig. 2a) fails due to the under-resolution of the collision object. Plastic softening (Fig. 2b), which is common for modeling material failure, results in too many debris particles. Finally, particle deletion (Fig. 2c) requires removing a noticeable number of particles, causing visual artifacts. The main issue is that particle kernels in MPM are nonconforming to boundaries. Each particle exchanges data with grid nodes in its entire kernel support across the boundary which naturally causes velocity field smoothing. This issue is more pronounced in MPM than FLIP-based fluids [Zhu and Bridson 2005] due to the wider kernel support of quadratic or cubic B-splines required for solids [Steffen et al. 2008].

### 1.1 Contributions

For resolving these fundamental issues, we develop a Compatible Particle-In-Cell (CPIC) algorithm that allows for material point discontinuity and infinitely thin boundaries based on relative locations between particles and grid nodes. Unlike node-visibility-based algorithms that are common in element-free Galerkin (EFG) crack simulations [Belytschko et al. 1994; Belytschko and Tabbara 1996] or the transparency method used by Pauly et al. [2005], our formulation does not require any expensive ray mesh intersection queries. Additionally, CPIC facilitates two-way rigid-MPM coupling in a straightforward fashion.

Our framework is based on a novel weak form discretization of MPM. We show that the low dissipation Affine PIC [Jiang et al. 2015, 2017b] and Polynomial PIC [Fu et al. 2017] methods can be derived from a Galerkin-style Moving Least Squares (MLS) discretization of the governing equations. We extend the idea and use MLS to further replace the shape functions in the stress divergence term. This leads to a new force computation scheme that does not require evaluating the gradients of nodal shape functions. Compared to traditional MPM, the resulting Moving Least Squares Material Point Method (MLS-MPM) provides almost identical visual results and enables an effortless 2× speed up with easier implementation.

## 2. Related Work

### 2.1 Deformable Objects Fracture and Cutting

Fracture simulation was pioneered by Terzopoulos et al. [1988]. With FEM, the most simple and efficient approach for handling cutting and fracture is to split surfaces along element boundaries [Müller and Gross 2004]. A more accurate strategy splits individual elements, as pioneered by O'Brien et al. for brittle [1999] and ductile fracture [2002] via locally remeshing tetrahedral elements according to the embedded fracture surface. Their algorithm preserves the orientation of fracture surfaces during the remeshing process. Bao et al. [2007] presented a novel algorithm for efficient fracture of nearly rigid materials. Kaufmann et al. [2009] used Discontinuous Galerkin Finite Element Method (DGFEM) for handling discontinuities. Hegemann et al. [2013] minimizes the Griffith's energy for ductile fracture of embedded level sets. Pauly et al. [2005] presented a meshless framework for elastoplastic fracture, where explicit crack surfaces are initiated with stress criteria on particles. Chen et al. [2014] developed an efficient adaptive remeshing method based on gradient descent flow, which automatically refines fracture surfaces. Pfaff et al. [2014] also performed adaptive remeshing for fracturing thin sheets. Hahn and Wojtan [2015; 2016] used Boundary Element Method (BEM) and Lagrangian crackfronts to produce highly detailed fracture surfaces.

For material cutting, the Virtual Node Algorithm (VNA) by Molino et al. [2005] duplicates (instead of splitting) simulation elements that intersect the cutting geometry. The original VNA only allows one cut per face and does not handle degenerate cases. To overcome these shortcomings, Sifakis et al. [2007] improved it to allow arbitrarily generalized cutting surfaces at smaller scales than tetrahedron resolution. Wang et al. [2014] further developed a robust adaptive VNA with robust floating point arithmetic for degenerate intersections. Recently, Koschier et al. [2017] presented a new remeshing-free cutting algorithm with XFEM, which was shown to better preserve physical plausibility such as mass conservation and correctly maintained stiffness properties. We refer to the survey by Wu et al. [2015] for more detailed previous work on cutting.

### 2.2 Fluid Boundaries and Rigid-Fluid Coupling

While there exists a lot of previous work on resolving solid fluid interaction and complex boundaries, we will focus on reviewing the treatment of thin shell rigid boundaries, which is most relevant to our work. Carlson et al. [2004] presented the Rigid Fluid method where rigid bodies are resolved on the Eulerian grid through a rigidity projection. This approach works best when the rigid body is not extremely thin. The first work considering thin solid/fluid coupling is by Guendelman et al. [2005]. They used a robust ray casting algorithm to augment the velocity interpolation and kernel computation near surfaces. Later work further improved the stability [Robinson-Mosher et al. 2008; Shinar et al. 2008] and accuracy [Robinson-Mosher et al. 2009] near boundaries. Chentanez et al. [2006] combined fluid pressure projection and elasticity integration into simultaneous equations and enabled the usage of large time steps. To obtain higher accuracy of boundary handling, Klingner et al. [2006] proposed two-way rigid-fluid coupling based on conforming unstructured meshes and remeshing. Feldman et al. [2005] also adopted boundary conforming tetrahedral meshes for discretizing the domain. However these approaches have not been investigated for treating thin shell, dynamic, rigid bodies. Batty et al. [2007] proposed a variational pressure projection (at sub-grid resolution) to account for partial cell volume. Narain et al. [2010] adopted this formulation for coupling frictional stress of granular media with rigid bodies. Azevedo et al. [2016] extended the cut-cell approach to enable one way coupling between hybrid Lagrangian/Eulerian fluids with arbitrarily thin solid boundary obstacles. They also addressed the treatment of thin gaps between multiple objects. Zarifi et al. [2017] developed positive-definite cut-cell method for strong coupling between elastic objects and incompressible fluids.

Particle-based methods are also popular in fluid simulation. Traditional Smoothed Particle Hydrodynamics (SPH) [Müller et al. 2003] provides very limited control over solid boundaries. Becker et al. [2009] achieved two-way coupling of compressible SPH and rigid bodies by sampling boundary particles on rigid bodies and using a predictor-corrector scheme to compute forces on particles. Akinci et al. [2012] also sampled particles on rigid boundaries, but proposed a more versatile method that handles pressure and friction directly with hydrodynamic forces. Their approach works well for thin shell rigid bodies. Koschier et al. [2017] recently proposed density maps for SPH boundaries. Using precomputed density maps, their approach eliminated the need for sampling rigid boundary particles. Macklin et al. [2013] proposed position-based fluids under the position-based dynamics (PBD) framework [Müller et al. 2007] where collisions against boundaries are formulated as non-penetration constraints. The approach is further extended in [Macklin et al. 2014] for solid-fluid coupling through density constraints.

### 2.3 Material Point Method

MPM [Sulsky et al. 1995] is a hybrid Lagrangian/Eulerian discretization scheme for solid mechanics. It is also recognized as a generalization of the FLIP [Brackbill and Ruppel 1986] method, which is widely used for liquid animation [Zhu and Bridson 2005]. More recently, MPM has been applied to various computer graphics applications including snow [Stomakhin et al. 2013], sand [Daviet and Bertails-Descoubes 2016; Klár et al. 2016], foam [Ram et al. 2015; Yue et al. 2015], cloth [Jiang et al. 2017a], and solid-fluid mixture [Stomakhin et al. 2014; Tampubolon et al. 2017]. Notably, Daviet et al. [2016] presented a semi-implicit frictional boundary condition for coupling MPM sand with rigid bodies. Due to the adoption of a single velocity field, it remains challenging to separate continuum materials in MPM. Wretborn et al. [2017] animated MPM crack propagation by gluing multiple grids together. It assumes pre-fracturing and purely elastic materials. In engineering literature, MPM material discontinuity is sometimes achieved by explicit front tracking [Nairn 2003], which performs multiple ray intersection tests per particle across an explicit mesh. Most other approaches achieve material separation through strain softening or material damaging [Banerjee et al. 2012]. This is similar to element deletion in FEM, and causes mesh dependent volume loss as well as undesirable debris. Gao et al. [2017] developed spatially adaptive MPM. They resolved thin features by locally refining the computational grid and particles. Moutsanidis et al. [2018] modeled strong discontinuities in MPM using a single velocity field. They locally modify interpolation functions near discontinuity.

### 2.4 Moving Least Squares

As a local fitting scheme, Moving Least Squares (MLS) has been widely adopted in computer graphics, including for image deformation [Kanamori et al. 2011; Schaefer et al. 2006], surface reconstruction [Lancaster and Salkauskas 1981; Levin 2004], particle-based simulation [Band et al. 2017; Müller et al. 2004], and data compression [Langlois et al. 2014]. We refer to Levin's book [Levin 1998] for a more detailed introduction to MLS.

MLS is most popular in the areas of deformation and surface reconstruction. The pioneering work of Schaefer et al. [2006] derived a closed-form expression for least-squares image deformation. Kanamori et al. [2011] extended this idea to reduce distortion in wide-angle images. Zhu et al. [2007] generalized it to 3D deformation problems. Sato et al. [2014] proposed a relevant method for deforming fluid flow fields based on physical laws. As for surface reconstruction, Levin et al. [2004] introduced a MLS projection procedure for constructing smooth surfaces from potentially noisy point cloud data. Fleishman et al. [2005] augmented this algorithm with robust statistical tools, yielding piecewise smooth surfaces.

MLS has also been applied to particle-based simulations, especially for interpolating continuous functions on sampled particles. Müller et al. [2004] provided a local MLS approximation to the gradient of the displacement field for evaluating stress, strain and other mechanical values. Pauly et al. [2005] extended their work to modeling fracture surfaces. Martin et al. [2010] used Generalized Moving Least Squares (GMLS) for discretizing the displacement field in elastica. More recently, Band et al. [2017] embedded MLS into SPH boundary handling. Their method allows particles to slip along boundaries without any distortion. Plus, MLS is also powerful in data compression. For example Langlois et al. [2014] presented an eigenmode compression of modal sound based on non-linear optimization of MLS.

MLS is a core idea behind meshless methods such as the element-free Galerkin (EFG) method [Belytschko et al. 1994; Huerta et al. 2004] and the Reproducing Kernel Particle Method (RKPM) [Liu et al. 1995]. In §3 we review the main idea of MLS function reconstruction, and derive APIC, PolyPIC and MLS-MPM from this point of view.

## 3. Moving Least Squares MPM

In this section we derive MLS-MPM as a new spatial discretization that unifies APIC, PolyPIC and force computation consistently with the weak form of the momentum equation. Interestingly, our derivation shows that MPM, although seemingly quite different from purely Lagrangian meshless methods, can be treated as a modified element-free Galerkin (EFG) method [Belytschko et al. 1994], where the background Eulerian grid merely acts as a helper structure for accelerating MLS interpolation from particle neighbor regions.

### 3.1 Discrete MLS in element-free Galerkin

We start with reviewing MLS in purely meshless methods such as element-free Galerkin (EFG) [Belytschko et al. 1994]. Suppose one is given a set of samples at some locations `xi` for a continuous function `ui = u(xi)`, the idea behind MLS [Lancaster and Salkauskas 1981] is that for a fixed `x`, one can approximate `u` at any location `z` in the continuous space near `x` using a polynomial least-squares fit of `u` from the samples in this local region with `u(z) = P^T(z) c(x)`, where `P(z) = [p0(z), p1(z), . . . , pl(z)]^T` forms an `l`-dimensional subspace of polynomials of degree `m`, and `c(x) = [c0(x), c1(x), . . . , cl(x)]^T` are the basis coefficients. In practice, to avoid numerical instabilities caused by large entries in the moment matrix, the polynomial basis can be re-centered around a fixed point `x` by replacing `P^T(z)` with `P^T(z − x)`, leading to

> u(z) = P^T(z − x) c(x).  (1)

In EFG, `c(x)` is evaluated using weighted least squares that minimizes the functional `Jx(c) = Σ_{i∈Bx} ξi(x) (P^T(xi − x) c(x) − ui)²`, where `ξi(x)` is a localized weighting function centered at `xi`, and `Bx` denotes the set of indices satisfying `ξi(x) ≠ 0`. The solution is

> c(x) = M⁻¹(x) b(x),  (2)

where `b(x) = Σ_{i∈Bx} ξi(x) P(xi − x) ui` and `M(x) = Σ_{i∈Bx} ξi(x) P(xi − x) P^T(xi − x)`. Substituting Eq. 2 back into Eq. 1 gives

> u(z) = Σ_{i∈Bx} ξi(x) P^T(z − x) M⁻¹(x) P(xi − x) ui,  (3)

which can also be expressed as `u(z) = Σ_{i∈Bx} Φi(z) ui`, where `Φi(z) = ξi(x) P^T(z − x) M⁻¹(x) P(xi − x)` can be defined as the nodal shape function of `xi` in EFG. Interestingly this is exactly the shape function used in the Reproducing Kernel Particle Method (RKPM) [Liu et al. 1995].

The polynomial subspace is usually composed of monomials up to degree `m`. In 2D this corresponds to `P(x) = [1]^T` for the constant basis, `P(x) = [1, x, y]^T` for linear basis, and `P(x) = [1, x, y, xy, x², y²]` for quadratic basis. Since the constant function is always a basis, we automatically have partition of unity, i.e. `Σi Φi(x) = 1`. With a complete degree-`m` polynomial basis (`l = m`), MLS is `m`-order-consistent and reproduces all polynomials in `P` [Huerta et al. 2004]. Additionally, if `ξi(x)` is of class `C^k`, then `Φi(x)` is of `C^{min(k,m)}`.

### 3.1.1 The case of a linear polynomial basis

In the simple case of a complete linear polynomial basis (`m = l = 1`) as done by Müller et al. [2004] for meshless solids, MLS is a 1st-order-consistent interpolation scheme for scattered data and derivatives. With `P(xi − x) = [1, (xi − x)^T]^T`, Eq. 2 gives the reconstructed function value and its gradient estimation at `x`:

> [û; ∇û] = M⁻¹(x) Q^T Ξ(x) [u1; ...; uN],  (4)

where `N` is the total number of sample data points, `Ξ(x)` is the diagonal weighting matrix with `Ξii = ξi(x)`, and `Q(x) = [P(x1 − x), . . . , P(xN − x)]^T`, `M(x) = Q^T Ξ Q`.

### 3.2 Equivalence of APIC/PolyPIC and MLS on velocities

MPM discretizes the governing equations using interpolation functions on the grid as shape functions and particles as quadrature points. Each particle (subscripted with `p`) has mass `mp`, position `xp`, velocity `vp`, deformation gradient `Fp` and other parameters related to its material constitutive model. A grid (subscripted with `i`) acts as a scratch pad and stores mass `mi` and velocity `vi`. In each time step, particles transfer mass and velocity to the grid. Grid velocity is then integrated over time and transferred back to particles.

APIC [Jiang et al. 2015] and PolyPIC [Fu et al. 2017] are equivalent to applying MLS to velocity `v(x)` with B-splines as the weighting function `ξi(x)`. Unlike EFG or RKPM where reconstruction and data sample locations are colocated, MPM uses Cartesian lattice nodes for data samples without particle neighbor search.

### 3.3 MLS-MPM as a special EFG discretization

#### 3.3.1 Governing equations

We start with the Eulerian governing equations:

> Dρ/Dt + ρ ∇·v = 0   (conservation of mass)  (5)
> ρ Dv/Dt = ∇·σ + ρg  (conservation of momentum)  (6)

where `ρ` is mass density, `v` is velocity, `g = (0, −9.8, 0)^T` is gravity, `σ` is Cauchy stress, and `Dϕ/Dt = ∂ϕ/∂t + v·∇ϕ` denotes the material derivative.

#### 3.3.2 Weak form

Denoting the material domain at time `t^n` with `Ω_{t^n}`, an updated Lagrangian time discretization of the weak form of Eq. 6 following [Jiang et al. 2016] leads to (dropping `g` for simplicity):

> (1/Δt) ∫_{Ω_{t^n}} ρ(x, t^n) (v̂^{n+1}_α(x) − v^n_α(x)) q_α(x, t^n) dx
>   = ∫_{∂Ω_{t^n}} q_α(x, t^n) T_α(x, t^n) ds − ∫_{Ω_{t^n}} q_{α,β}(x, t^n) σ_{αβ}(x, t^n) dx,  (7)

where `q(·, t): Ω_{t^n} → R^d` is an arbitrary vector-valued test function that vanishes at the Dirichlet boundary `∂Ω_D`, `d = 2 or 3`, `T(x, t)` is the traction field along the boundary. `v^n` denotes the current Eulerian velocity at time `n`. `v̂^{n+1}` denotes the updated velocity field after forces are applied.

The main difference between traditional MPM and MLS-MPM is the choice of function space. Traditional MPM uses B-spline basis functions while MLS-MPM uses MLS shape functions (`Φi(x)` in §3.1).

#### 3.3.3 Traditional MPM discretization

MPM discretizes all spatial terms using B-spline grid basis functions `Ni(x)`: `q_α(x, t^n) = Ni(x) q^n_{iα}`, `v^n_α(x) = Nj(x) v^n_{jα}`, and `v̂^{n+1}_α(x, t^n) = Nj(x) v̂^{n+1}_{jα}`. This induces the lumped mass formulation `m^n_i = Σp Ni(x^n_p) mp`.

#### 3.3.4 MLS-MPM momentum term

We divide the continuum domain with particle partitions `Ω_{t^n}_p` and approximate the continuous equations with nodal data samples using the MLS shape function (§3.1):

> Φi(x) = ξi(x^n_p) P^T(x − x^n_p) M⁻¹(x^n_p) P(xi − x^n_p).  (10)

Mass lumping gives `m^n_i = Σp mp Ni(x^n_p)`, which is consistent with traditional MPM. The grid velocity is evolved from `v^n_i` to `v̂^{n+1}_i`. Intuitively, we approximate time `t^{n+1}` velocities around time `t^n` particle locations `x^n_p` using the MLS expression `v̂^{n+1}_α(x) = P^T(x − x^n_p) c_{v̂^{n+1}_α}(x^n_p)`. Evaluating `c_{v̂^{n+1}_α}` corresponds to the grid-to-particle transfer in APIC/PolyPIC.

#### 3.3.5 MLS-MPM stress term

The key contribution of MLS-MPM is on the stress term. For the degree of freedom corresponding to any grid node `î ∈ {1, . . . , N_g}` and component `α̂ ∈ {1, . . . , d}`, choosing the test function

> q_α(x, t^n) = P^T(x − x^n_p) M⁻¹(x^n_p) ξ_î(x^n_p) P(x_î − x^n_p) δ_{α α̂}  (13)

and differentiating,

> q_{α,β}(x, t^n) = (∂P^T(x − x^n_p) / ∂x_β) M⁻¹(x^n_p) ξ_î(x^n_p) P(x_î − x^n_p) δ_{α α̂}.  (14)

Adopting the linear polynomial space `P^T(x − x^n_p) = [1, x1 − x^n_{p1}, x2 − x^n_{p2}, x3 − x^n_{p3}]` and `ξ_î = N_î` (quadratic/cubic B-splines so `M⁻¹` is constant), Eq. 14 becomes

> q_{α,β}(x, t^n) = M⁻¹_p N_i(x^n_p) (x_{î,β} − x^n_{p,β}) δ_{α α̂},  (15)

where `M_p = (1/4) Δx²` for quadratic `Ni(x)` and `(1/3) Δx²` for cubic `Ni(x)`.

Substituting back reveals the `α̂` component force computation on grid node `î`:

> f_{î,α̂} ≈ − Σ_p V^n_p M⁻¹_p σ^n_{p,α̂β} N_î(x^n_p) (x^n_{î,β} − x^n_{p,β}),  (16)

where `V^n_p` is the current volume of particle `p` at time `n`. In contrast, traditional MPM uses `f_{î,α̂} = −Σ_p V^n_p σ^n_{p,α̂β} N_{î,β}(x^n_p)` which requires explicitly differentiating the interpolation function `N_î(x)`.

### 3.4 Deformation gradient and force

Particle-wise `Fp` is updated as `F^{n+1}_p = (I + Δt ∂v̂^{n+1}/∂x (x^n_p)) F^n_p`, where the MLS view gives `∂v̂^{n+1}/∂x = C^{n+1}_p` for linear polynomials, so

> F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p,  (17)

where `C^{n+1}_p` is exactly the affine velocity matrix from APIC. With hyperelasticity (`E = Σ_p V^0_p Ψ_p(Fp)`), it can be shown that

> fi = −∂E/∂xi = −Σ_p Ni(x^n_p) V^0_p M⁻¹_p (∂Ψ/∂F(F^n_p)) (F^n_p)^T (x^n_i − x^n_p),  (18)

which is consistent with the weak form result from Eq. 16 (via `σ = (1/det(F)) (∂Ψ/∂F) F^T` and `det(F) V^0_p = V^n_p`). The MLS-MPM deformation gradient update and force computation directly re-use quantities from APIC and do not require any evaluation of the interpolation function gradient.

### 3.5 Implicit Integration

As in [Stomakhin et al. 2013], implicit time stepping is naturally supported by MLS-MPM. Implicit MPM with Newton's method [Gast et al. 2015] requires computing the action of the energy Hessian on an arbitrary grid increment `δu`:

> −δfi = Σ_p V^0_p A_p (F^n_p)^T M⁻¹_p Ni(x^n_p) (x^n_i − x^n_p),  (19)

where `A_p = ∂²Ψ/∂F∂F : Σ_j M⁻¹_p Nj(x^n_p) δuj (x^n_j − x^n_p)^T F^n_p`. In practice it corresponds to a grid-to-particle gather step (for computing `A_p`) and a particle-to-grid scatter step (for accumulating `δfi`).

## 4. From MPM to MLS-MPM

The essential steps in MLS-MPM (which can be independently used for modifying any existing MPM framework):

1. **Particles to grid.** Use APIC [Jiang et al. 2015] or PolyPIC [Fu et al. 2017] to transfer mass and momentum from the particles to the grid.
2. **Update grid momentum.** Use either symplectic Euler (with force given by Eq. 18) or backward Euler (with force differential given by Eq. 19) to update grid momentum.
3. **Grid to particles.** Use APIC or PolyPIC to transfer velocities and affine/polynomial coefficients from the grid to the particles.
4. **Particle deformation gradient.** Update particle deformation gradient using the MLS approximation to the velocity gradient (Eq. 17).
5. **Update particle plasticity.** Project particle deformation gradient for plasticity (if there is any).
6. **Particle advection.** Particle positions are updated with their new velocities.

The only differences between MLS-MPM and traditional MPM are the force expression in step (2) and the `F` update in step (4). Step (4) in MLS-MPM is simpler than MPM due to the reuse of `C^{n+1}_p` constructed in step (3). Step (2) in MLS-MPM is also easier to implement than MPM, and allows an easy-to-achieve performance gain.

## 5. Method: MLS-MPM with CPIC

Steps from time `t^n` to `t^{n+1}` for MLS-MPM, enhanced with a Compatible Particle-In-Cell (CPIC) algorithm for material discontinuity and rigid-body coupling. The term "rigid body" denotes either a dynamic rigid body or a rigid collision boundary with scripted kinematics motion.

### 5.1 Rigid-rigid collision

This step includes rigid-rigid collision detection/resolution and rigid body articulation. It is independent from the MPM algorithm; any external rigid body dynamics package can be used. The updated velocity and angular velocity of rigid body `r` are `v^*_r ← v^n_r` and `ω^*_r ← ω^n_r`. These are intermediate rigid body velocities that will be further updated to `v^{n+1}_r` and `ω^{n+1}_r` at the end of time step `n`.

### 5.2 Splat grid-wise colored distance field (CDF)

Traditional signed distance functions (SDFs) are convenient for performing inside/outside queries and normal estimations, and are widely used as the implicit surface representation for volumetric collision geometries in both FEM [Irving et al. 2004] and MPM [Stomakhin et al. 2013]. To represent intersecting open boundaries, we extend discrete SDFs to **Colored Distance Fields (CDFs)** with unsigned distance `d(xi)` and color information. The color at each point encodes both the set of nearby surfaces and which side `xi` locates at. As a result CDFs can discretely represent multiple regions using a single Cartesian lattice.

#### 5.2.1 Grid unsigned distance

For each oriented rigid surface `r`, we adaptively sample auxiliary rigid particles on the mesh. We index these points as `r1, r2, . . . , rR`. For computing a narrow-band distance field, each rigid particle `r_η` influences the closest grid node and the surrounding `3×3×3` grid nodes in 3D. We project these 27 grid nodes onto the plane defined by `E(r_η)` and calculate the signed point-plane distance `u_{i,r_η}`. For efficiency, the distance is only considered valid and stored if the projection point lies inside the primitive.

The minimum unsigned distance from `xi` to the boundary is

> di = min_{r,η} |u_{i,r_η}|.

We keep track of the closest rigid body to `xi` using index `r*(xi)` (used in §5.4) and the rigid particle index `r_{η*}(xi)` that results in the smallest point-plane distance for node `i` and rigid body `r` (used in §5.2.2).

#### 5.2.2 Grid color field

The color of each grid node contains its affinity (closeness) to each rigid surface and a tag labeling the side it is on. Affinity `A^r_i` for surface `r` and grid node `i` is `1` if there exists `η` with valid `u_{i,r_η}`, else `0`. The tag `T^r_i` is determined by the signed distance of the closest rigid particle: `T^r_i = sign(u_{i,r_{η*}(xi)})`.

#### 5.2.3 Efficient CDF storage

We store only one unsigned distance (32-bit float) and an extra 32-bit encoding of `A^r_i`, `T^r_i` (2 bits for each rigid body), compressing the CDF into 64 bits per grid node.

### 5.3 Reconstruct particle-wise colored distance field

Once we have the grid CDF, they can be reconstructed at MPM particle locations `xp`.

#### 5.3.1 Particle color field

A particle's affinities to rigid surfaces `A^r_p` are directly inherited from grid affinity `A^r_i`, where grid node `i` is any node within particle `p`'s MPM support kernel. For particle tag `T^r_p`, we take a distance-weighted average:

> T^r_p = sign( Σ_i Ni(xp) di T^r_i ),  (21)

where incorporating `di` in the weight reduces the influence of grid nodes near the rigid body whose tags can be ambiguous due to floating point error.

#### 5.3.2 Particle distance and normal

As a particle approaches the surface boundary, it is not guaranteed to have a complete set of grid CDFs in its entire kernel support. We use the robust MLS reconstruction technique (§3.1). According to the tag information, we locally convert the grid unsigned distances to signed distances, then adopt Eq. 4 to reconstruct particle distance `dp` and its gradient `∇dp`, where particle normal `np = ∇dp / |∇dp|`.

#### 5.3.3 Particle color persistence and penalty force

Particle `p`'s color `A^r_p` and `T^r_p` associated with rigid surface `r` will persist after being obtained, until all nodes in `p`'s kernel lose affinities with `r`. This is important since a particle may slightly penetrate a surface due to numerical advection error, in which case the tag should not flip. When this happens, we get a negative `dp` with a correct normal `np` along which we can fix the penetration. We detect negative `dp` occurrences and keep track of a weak penalty force:

> f^{P,n}_p = −kh dp np,  (22)

where `kh` is the penalty stiffness parameter.

#### 5.3.4 Particle-grid compatibility

A grid node `i` and a particle `p` are **compatible** if and only if for all surfaces shared by the particle and the grid node, all tags are the same (`T^r_i = T^r_p, ∀ r ∈ S_i ∩ S_p`).

### 5.4 CPIC particle-to-grid transfer

`i^+_p` denotes nodes that are compatible with particle `p`, and `i^−_p` for the incompatible nodes. Similarly, `p^+_i` are the particles that are compatible with grid node `i`, and `p^−_i` are the incompatible particles. Near rigid surfaces, particles only transfer to compatible grid nodes:

> m^n_i = Σ_{q ∈ {p^+_i}} Ni(x^n_q) mq,  (23)
> (mv)^n_i = Σ_{q ∈ {p^+_i}} Ni(x^n_q) mq (v^n_q + C^n_q (xi − x^n_q)).  (24)

**Velocity projection operator.** For each rigid body, world-space velocity at position `x` is `V^n_r(x) = v^n_r + ω^n_r × (x − x^n_r)`. The boundary projection operator for projecting an input velocity `v` given normal `n` and boundary condition `B` (sticky, slip, or separate):

> Proj(v, n, B, μ) =
>   0,                       B is sticky
>   vt,                      B is slip
>   ζ v̂t,                    B is separate and v·n ≤ 0
>   v,                       B is separate and v·n > 0  (25)

where `ζ = max(0, |vt| + μ v·n)`, `vt = v − (v·n) n`, `v̂t = vt / |vt|`, and `μ ≥ 0` is the dynamic friction coefficient.

**Velocity projection and impulses on rigid bodies.** Given a particle `p` and rigid body `r`, the velocity contribution to the incompatible grid node `i` is projected to `Proj_r(v^n_p, np, xi) = V^n_r(xi) + Proj(v^n_p − V^n_r(xi), np, Br, μr)`. In CPIC, each incompatible grid node `j ∈ i^−_p` results in an impulse `mp (v^n_p − Proj_{r*}(v^n_p, np, xj)) Nj(x^n_p)` applied to the closest rigid body `r*(xj)` at `xj`.

**MLS-MPM grid momentum update.** Assuming symplectic Euler:

> (m v̂)^{n+1}_i = (mv)^n_i + Δt (m^n_i g + f^n_i),  (26)

where `g` is gravity and `f^n_i` is the MLS-MPM hyperelastic force given by Eq. 18.

### 5.5 CPIC grid-to-particle transfer

For each particle, the velocities on incompatible grid nodes are non-associated with the particle due to the enforcement of discontinuity. We take a ghost velocity approach, where we assume for any node `j ∈ i^−_p`, its velocity is `vj = v^n_p` through a constant extrapolation from particle `p`. Thus the CPIC transfer from grid to particle which gathers contributions from both incompatible and compatible nodes is:

> v^{n+1}_p = Σ_{j ∈ i^−_p} Nj(x^n_p) ṽp + Σ_{j ∈ i^+_p} Nj(x^n_p) v̂^{n+1}_j,  (27)
> C^{n+1}_p = D⁻¹_p [ Σ_{j ∈ i^−_p} Nj(x^n_p) ṽp z^n_{jp}^T + Σ_{j ∈ i^+_p} Nj(x^n_p) v̂^{n+1}_j z^n_{jp}^T ],  (28)

where `z^n_{jp} = xj − x^n_p`. We include ghost velocities on incompatible nodes to prevent potential singularity of `Dp`. The collided particle velocity is `ṽp = Proj_r(v^n_p, n^n_p, xj) + Δt c np`, where `r` denotes the closest rigid boundary to the particle and `c` is non-zero when there is need to push the particle away from the boundary. Particle advection: `x^{n+1}_p = x^n_p + Δt v^{n+1}_p`. With MLS-MPM, `F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p`. Then we apply the penalty impulse `Δt f^{P,n}_p` (Eq. 22) to the particle and the reverse impulse to the rigid body for conservation of momentum.

### 5.6 Rigid body advection

Dynamic rigid body velocities can be updated from the impulses computed in §5.4: `v^{n+1}_r ← v^*_r` and `ω^{n+1}_r ← ω^*_r`. Then the rigid bodies are advected in a standard way.

## 6. A High Performance Implementation

Efficiency is a key concern in MPM since simulating a large number of particles can be time-consuming. The transfer operation from particle to grid (P2G) and that from grid to particle (G2P) are the bottlenecks for traditional MPM, which usually takes more than 85% of time based on our experience. We decompose the performance gain into two parts: performance engineering and algorithmic improvement.

**Performance engineering.** We adopt low-level performance optimization techniques to accelerate the program with no algorithmic change. We use SPGrid [Setaluri et al. 2014] for background grid storage, and adopt techniques including blocked transfer and eight-colored P2G for lock-free multi-threading.

**Algorithmic improvement.** MLS-MPM halves the number of FLOPs needed for each particle. The unification of affine velocity field and deformation gradient eliminates the necessity for evaluating `∇Ni(x^n_p)`, which speeds up both P2G and G2P. During P2G, MLS-MPM fuses the scattering of the affine momentum and particle force contribution into `Ni(x^n_p) Qp(xi − x^n_p)`, where

> Qp = Δt V^0_p M⁻¹_p (∂Ψ/∂F)(F^n_p) (F^n_p)^T + mp Cp,  (29)

so that only one matrix-vector multiplication is needed for the inner loop (27 iterations for 3D and quadratic B-spline); and during G2P, it avoids evaluating `∇Ni(x)` for `∂v/∂x`.

### 6.1 Benchmark and discussion

We set up a benchmark with 8×10⁶ uniformly distributed particles, and measure P2G and G2P time consumption. Results are summarized in Table 2, showing we achieve 3.71× and 14.01× higher performance for P2G and G2P respectively compared to a reliable implementation of the MPM solver in [Tampubolon et al. 2017] (with OpenVDB [Museth 2013]). To further validate this, we measure the floating point unit (FPU) utilization using Intel VTune. Our P2G and G2P implementations lead to 1.93× and 7.38× FPU utilization compared with [Tampubolon et al. 2017].

Notably, the usage of MLS-MPM directly enhances MPM performance by 2× in the case of explicit time integration, regardless of whether low-level performance engineering is performed. Considering its ease of implementation, MLS-MPM can be easily imported to any existing MPM solvers with APIC/PolyPIC transfers.

For implicit integration, efficient Krylov-solver-based implicit MPM usually adopts a matrix-free implementation to avoid reconstructing a sparse matrix in every time step. Each Krylov multiplication is essentially equivalent to a grid-to-particle-to-grid transfer cycle for velocity differentials. Transfers therefore remain the bottleneck. Similarly to the explicit force, our force differential also eliminates the necessity of evaluating kernel gradients and allows algorithmic performance gain. The gain is however less significant, because only in explicit time integration it benefits from unifying affine momentum and particle force contribution.

**Benchmark Table 2** (Intel Core i7-7700K, 4 cores at 4.2GHz, 4×8GB DDR4 at 2400 MHz, Turbo Boost disabled):

| Timing (ms) | Reference | Ours (MPM) | Ours* (MPM) | Ours* (MLS-MPM) |
|---|---|---|---|---|
| P2G (1 thread)  | 4760 (1×)  | 5744 (0.83×) | 2685 (1.77×) | 1283 (3.71×) |
| P2G (4 threads) | 1220 (1×)  | 1525 (0.80×) | 688 (1.77×)  | 328 (3.72×)  |
| G2P (1 thread)  | 8255 (1×)  | 7476 (1.10×) | 1144 (7.21×) | 589 (14.01×) |
| G2P (4 threads) | 2070 (1×)  | 2011 (1.03×) | 313 (6.61×)  | 163 (12.70×) |

We developed our system based on Taichi [Hu 2018]. Our high-performance code will be open-sourced with the publication of this work.

## 7. Results

Our experiments show that MLS-MPM produces visually comparable dynamics with traditional MPM. We also perform two standard hyperelasticity tests: initially stretched oscillating cube and colliding balls. The total energy evolution curves for MLS-MPM and MPM show almost identical numerical dissipation.

We present various examples to demonstrate the efficacy of MLS-MPM with CPIC. Timing, statistics and material parameters are given in Table 3. We show world space cutting of elastic and elastoplastic objects including a progressively cut armadillo, a dissected bunny, a banana and a goat cheese block. Similarly, our method handles thin boundary meshes, as demonstrated with sweeping and stirring granular materials. Two-way coupling with rigid bodies is naturally supported, and shown by dropping rigid blocks onto goo, testing buoyancy in water and hitting paddles with sand. A sand wheel and several water wheels simultaneously demonstrate the robust treatment of infinitely thin boundaries and two-way rigid body coupling.

Two-way coupled rigid-MPM simulation is also useful for robotics and terradynamics. We simulate and validate locomotion for robot navigating in granular media.

CPIC enables powerful new features for MPM at low cost since only a narrow band near the rigid boundaries needs CPIC. In the banana example, each frame takes around 131.9s if the cutter is removed, while it takes 140.5s when cutting is enabled, with only 6% CPIC overhead.

**Example statistics (Table 3, Poisson's ratio ν = 0.3 for all examples):**

- Cutting armadillo: 107.0 sec/frame, Δx = 5.0e-3, Δt = 5e-6, 1.3M particles, density 400, Young's 1e5
- Bunny split: 16.7 sec/frame, 2.0M particles, Young's 1.5e3
- Water wheel: 120.3 sec/frame, 1.4M particles, density 1000, bulk 1e4
- Buoyancy: 122.9 sec/frame, 5.3M particles
- Cheese: 227.1 sec/frame, 1.8M particles, Young's 4e5, yield 10
- Goo blocks: 105.3 sec/frame, 1.8M particles, Young's 5e4, yield 10
- Banana: 140.5 sec/frame, 1.2M particles, Young's 4e5, yield 5
- Sand wheel (2D): 0.3 sec/frame, 4.1K particles, friction angle 45
- Sand sweep: 288.3 sec/frame, 2.6M particles, friction angle 35
- Sand stir: 158.3 sec/frame, 5.2M particles, friction angle 10
- Sand paddles: 20.0 sec/frame, 1.0M particles, friction angle 30
- Robot (fwd/rev): ~115 sec/frame, 3.4M particles, density 2000, Young's 1.8e6, friction angle 45

Material models: elastic = fixed Corotated hyperelasticity [Stomakhin et al. 2013]; weakly compressible water as in [Tampubolon et al. 2017]; plastic = St. Venant-Kirchhoff with von Mises plasticity [Gao et al. 2017]; granular = St. Venant-Kirchhoff with Drucker-Prager plasticity [Klár et al. 2016].

## 8. Limitations and Future Work

While CPIC tackles infinitely thin boundaries, it only resolves features at a scale of grid `Δx`. Thus we cannot handle sub-grid level boundary configurations such as sharp corners and narrow gaps as done by Azevedo et al. [2016] with cut-cells. Our compatibility condition between particles and grids nodes is a binary decision and essentially grid-aligned. One possible future direction for increasing the accuracy would be enforcing a smoother transition region based on sub-grid features. Also, it is hard to reconstruct sharp cutting surfaces from particles. Incorporating embedded meshes as in [Wojtan et al. 2009] would be worth investigating. Fully implicit rigid-MPM strong coupling is not formulated in this work and we leave that as future work.

MLS-MPM provides a new perspective for discretizing the governing equations that is consistent with other meshless approaches. We believe it also builds a foundation for devising higher order MPM schemes for enhanced accuracy and visual vividness. It is also a promising direction to look into reducing the cell-crossing error when multilinear kernels are used. While traditional MPM readily goes unstable in this case, MLS-MPM provides possible solutions due to its freedom in choosing the function space and weighting functions. Efficient spatial adaptivity with [Gao et al. 2017] would be another interesting topic for further study, since MLS-MPM does not need a regular grid or intricate discretization strategies on hanging nodes. Due to its robust nature, moving least squares would work on any unstructured (or even non-manifold) grid. Furthermore, coupling MPM particles and mesh-based solvers (e.g. cloth) with CPIC would be a potential future direction, since the boundary particles can represent arbitrary codimension-1 manifolds.
