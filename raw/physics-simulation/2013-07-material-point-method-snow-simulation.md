# A Material Point Method for Snow Simulation

> Source: https://doi.org/10.1145/2461912.2461948 (ACM Transactions on Graphics, Vol. 32, No. 4, Article 102, July 2013)
> Collected: 2026-07-03
> Published: 2013-07

Authors: Alexey Stomakhin, Craig Schroeder, Lawrence Chai, Joseph Teran, Andrew Selle (University of California Los Angeles; Walt Disney Animation Studios)

ACM Reference Format: Stomakhin, A., Schroeder, C., Chai, L., Teran, J., Selle, A. 2013. A Material Point Method for Snow Simulation. ACM Trans. Graph. 32, 4, Article 102 (July 2013), 12 pages. DOI = 10.1145/2461912.2461948.

---

## Abstract

Snow is a challenging natural phenomenon to visually simulate. While the graphics community has previously considered accumulation and rendering of snow, animation of snow dynamics has not been fully addressed. Additionally, existing techniques for solids and fluids have difficulties producing convincing snow results. Specifically, wet or dense snow that has both solid- and fluid-like properties is difficult to handle. Consequently, this paper presents a novel snow simulation method utilizing a user-controllable elasto-plastic constitutive model integrated with a hybrid Eulerian/Lagrangian Material Point Method. The method is continuum based and its hybrid nature allows us to use a regular Cartesian grid to automate treatment of self-collision and fracture. It also naturally allows us to derive a grid-based semi-implicit integration scheme that has conditioning independent of the number of Lagrangian particles. We demonstrate the power of our method with a variety of snow phenomena including complex character interactions.

## 1. Introduction

Snow dynamics are amazingly beautiful yet varied. Whether it is powder snow fluttering in a skier's wake, foot steps shattering an icy snow crust or even packing snow rolled into balls to make a snowman, it is snow's rich repertoire that makes it simultaneously compelling for storytelling and infuriatingly difficult to model on a computer. Artists typically use simpler techniques combined in various ways to achieve snow effects [Kim and Flores 2008; Cooney et al. 2010; Klohn et al. 2012], but these approaches are often tweaked for one type of snow. This suggests the need for a specialized solver that handles difficult snow behaviors in a single solver.

Specialized solvers for specific phenomena are frequently used in graphics and computational physics because achieving maximum resolution (and thus visual quality) requires efficiency. While a fluid simulator can produce solid-like elastic effects (and vice versa), it is not the most optimal strategy. When solids and fluids are needed simultaneously, researchers have developed two-way coupled systems to get good accuracy and performance for both phenomena. Unfortunately, snow has continuously varying phase effects, sometimes behaving as a rigid/deforming solid and sometimes behaving as a fluid. Thus, instead of discrete coupling we must simultaneously handle a continuum of material properties efficiently in the same domain, even though such a solver may not be most efficient for a single discrete phenomenon.

We present two main contributions that achieve these aims. First, we develop a semi-implicit Material Point Method (MPM) [Sulsky et al. 1995] specifically designed to efficiently treat the wide range of material stiffnesses, collisions and topological changes arising in complex snow scenes. To our knowledge, this is the first time MPM has been used in graphics. MPM methods combine Lagrangian material particles (points) with Eulerian Cartesian grids. Notably, there is no inherent need for Lagrangian mesh connectivity. Many researchers in graphics have experimented with hybrid grid and particle methods. For example, Zhu and Yang [2010] simulate sand as a fluid using a PIC/FLIP incompressible fluid technique. In fact, MPMs were designed as a generalization of the PIC/FLIP solvers to computational solids. As with PIC/FLIP, MPMs implicitly handle self-collision and fracture with the use of the background Eulerian grid. This is essential given the many topological changes exhibited by practical snow dynamics. Our second contribution is a novel snow constitutive model designed for intuitive user control of practical snow behavior. This is also designed to achieve our goal of describing the many phases of snow behavior with one constitutive relation.

## 2. Related work

**Geometric snow modeling.** The bulk of graphics snow research is devoted to modeling accumulation [Feldman and O'Brien 2002; Fearing 2000a; Fearing 2000b; Nishita et al. 1997]. These techniques can efficiently and accurately create snow-covering effects but neglect treatment of snow dynamics. Some authors have extended these techniques to handle rapid animation and interactions with external objects. Often these methods use simplified modeling primitives like height-fields, and these are now a popular technique for games and feature films.

**Granular materials.** Traditionally, snow in graphics is thought of as a granular material, but we are not aware of any graphics paper that specifically simulates snow dynamics. Granular material behavior is mostly determined by inter-granular friction, and there are two main ways of handling this: considering each grain and its interactions explicitly or considering grains in an aggregate continuum fashion. Zhu and Bridson [2005] introduced a FLIP-based method for simulating sand as an incompressible fluid. McAdams et al. [2009] used incompressible FLIP to model hair collision behavior. Subsequently, Narain et al. [2010] modified the incompressibility constraint to avoid cohesion errors. Similarly, the MPM method was designed to extend FLIP to solid mechanics problems that require compressibility.

**Elasto-plastic continuum modeling.** The computer graphics work on elasto-plastic simulation is relevant because we treat snow using a constitutive model. Terzopoulos and Fleischer [1988] pioneered modeling of deformable plasticity and fracture in graphics. O'Brien et al. [2002] considered ductile fracture using remeshing and a multiplicative plasticity model. Pauly et al. [2005] use a point-based elasto-plastic model to handle fracture. Irving et al. [2004] and Stomakhin et al. [2012] consider improving robustness of large (and plastic) deformation by correcting constitutive models for tetrahedral inversion. Unlike many of the above techniques, we avoid using a persistent topology, and instead use points as our dominant representation.

**Engineering modeling of snow.** There is extensive engineering literature related to the modeling and simulation of snow. Although the complex mechanical behavior of snow strongly depends on numerous physical conditions, we found that an elasto-plastic constitutive relation worked well for generating realistic dynamics for a wide range of visual phenomena. This representation, as well as finite-element-based discretization, is very common in the engineering literature [Meschke et al. 1996; Cresseri and Jommi 2005; St Lawrence and Bradley 1975; Dutykh et al. 2011; Cresseri et al. 2010; Brown 1980; Nicot 2004].

## 3. Paper overview

Snow dynamics modeling is difficult due to snow's variability, usually stemming from environmental factors (freshness, water/ice content, etc.). Our model ignores root causes, and we instead concentrate on deriving an empirical model based on phenomenological observations. Even so, our snow constitutive model is based on theory and models devised for engineering applications. The model is kept efficient, allowing us to capture sufficient geometric detail with tractable computation time.

The material point method is the center of our technique. At its core, MPM relies on the continuum approximation, avoiding the need to model every snow grain. While an MPM method typically uses a Cartesian grid to make topology changes and self-collisions automatic, it outperforms purely Eulerian methods by tracking mass (and other conserved quantities) through non-diffusive Lagrangian particles.

## 4. Material point method

The Material Point Method (MPM) [Sulsky et al. 1995] is a hybrid Eulerian-Lagrangian approach for simulating continuum physics. Lagrangian material points store mass, momentum and deformation information. An Eulerian background Cartesian grid acts as a scratch pad for solving the momentum equation. Interpolation between particles and grid is performed using cubic B-spline weighting functions:

N(x) = { (1/2)|x|³ − x² + 2/3,  0 ≤ |x| < 1
       { −(1/6)|x|³ + x² − 2|x| + 4/3,  1 ≤ |x| < 2
       { 0, otherwise

For more compact notation, we use w_ip = N^h_i(x_p) and ∇w_ip = ∇N^h_i(x_p). These interpolation functions naturally compute forces at the nodes of the Eulerian grid. Therefore, we must first transfer the mass and momentum from the particles to the grid so that we can update the velocities at the grid nodes. This updated velocity is then transferred back to the particles in either a FLIP or PIC type manner.

### 4.1 Full method

1. **Rasterize particle data to the grid.** The mass is transferred using the weighting functions m^n_i = Σ_p m_p w^n_ip. Velocity is also transferred to the grid, but weighting with w^n_ip does not result in momentum conservation. Instead, we use normalized weights for velocity v^n_i = Σ_p v^n_p m_p w^n_ip / m^n_i. This contrasts with most incompressible FLIP implementations.
2. **Compute particle volumes and densities.** First timestep only. We estimate a cell's density as m^0_i/h^3, weight back to the particle as ρ^0_p = Σ_i m^0_i w^0_ip / h^3. We can now estimate a particle's volume as V^0_p = m_p / ρ^0_p.
3. **Compute grid forces** using equation (6) with x̂_i = x_i.
4. **Update velocities on grid** to v⋆_i using equation (10).
5. **Grid-based body collisions** on v⋆_i.
6. **Solve the linear system** in equation (9) for semi-implicit integration. For explicit time integration, simply let v^{n+1}_i = v⋆_i.
7. **Update deformation gradient.** F^{n+1}_p = (I + Δt ∇v^{n+1}_p) F^n_p, where ∇v^{n+1}_p = Σ_i v^{n+1}_i (∇w^n_ip)^T. Section 7 gives a detailed description of the update rule for elastic and plastic parts of F.
8. **Update particle velocities.** v^{n+1}_p = (1 − α) v^{n+1,PIC}_p + α v^{n+1,FLIP}_p, where the PIC part is v^{n+1,PIC}_p = Σ_i v^{n+1}_i w^n_ip and the FLIP part is v^{n+1,FLIP}_p = v^n_p + Σ_i (v^{n+1}_i − v^n_i) w^n_ip. We typically used α = 0.95.
9. **Particle-based body collisions** on v^{n+1}_p.
10. **Update particle positions** using x^{n+1}_p = x^n_p + Δt v^{n+1}_p.

## 5. Constitutive model

Snow material behavior is complicated by the fact that it contains a combination of water and ice which strongly affects its behavior. One might be tempted to think that snow behaves like sand. However, one major difference is that snow is typically compressible while sand is not. In addition, its behavior changes dramatically with a number of environmental factors including temperature, humidity, density and snow age, making snow constitutive modeling a challenging and open research problem.

We found the methodology employed in [Meschke et al. 1996] to be most relevant to computer graphics because it is concerned with the large strains typical of visually compelling scenes. In this work, the authors use a specially designed finite-strain multiplicative plasticity law employing the Drucker-Prager plasticity model [Drucker and Prager 1952]. While this model is designed to match the stress-strain relation of snow under a number of realistic conditions, we found that a more simplified treatment of finite-strain multiplicative plasticity coupled with a common graphics model for hyperelasticity was sufficient for visual realism. The most salient features of our approach are the use of principal stretches rather than principal stresses in defining our plastic yield criteria as well as a simplification of hardening behavior that only requires modification of the Lamé parameters in the hyperelastic energy density. While principal-stress-based plasticity is more appropriate for physical accuracy, principal-stretch-based yield gives the user more control over the visual behavior of the simulation.

In multiplicative plasticity theory it is customary to separate F into an elastic part F_E and a plastic part F_P so that F = F_E F_P. We define our constitutive model in terms of the elasto-plastic energy density function

Ψ(F_E, F_P) = μ(F_P)‖F_E − R_E‖²_F + λ(F_P)/2 · (J_E − 1)²,                       (1)

with the elastic part given by the fixed corotated energy density from [Stomakhin et al. 2012] and the Lamé parameters being functions of the plastic deformation gradients

μ(F_P) = μ_0 e^{ξ(1 − J_P)} and λ(F_P) = λ_0 e^{ξ(1 − J_P)},                       (2)

where J_E = det F_E, J_P = det F_P, F_E = R_E S_E by the polar decomposition, λ_0, μ_0 are the initial Lamé coefficients and ξ is a dimensionless plastic hardening parameter. Additionally we define the portion of deformation that is elastic and plastic using the singular values of the deformation gradient. We define a critical compression θ_c and stretch θ_s as the thresholds to start plastic deformation (or fracture). Namely, the singular values of F_E are restricted to the interval [1 − θ_c, 1 + θ_s].

Our material is elastic in the regime of small deformations as dictated by the F_E dependence in (1). When the deformation exceeds a critical threshold (either stretch or compress) it starts deforming plastically. This also affects the material properties in accordance with (2), making it stronger under compression (packing) and weaker under stretch (fracture), allowing us to achieve realistic snow phenomena.

| Parameter | Notation | Value |
|-----------|----------|-------|
| Critical compression | θ_c | 2.5 × 10⁻² |
| Critical stretch | θ_s | 7.5 × 10⁻³ |
| Hardening coefficient | ξ | 10 |
| Initial density (kg/m³) | ρ_0 | 4.0 × 10² |
| Initial Young's modulus (Pa) | E_0 | 1.4 × 10⁵ |
| Poisson's ratio | ν | 0.2 |

Table 2: In our model we found these parameters to be a useful starting point for producing simulations.

To simulate different types of snow, we found the following intuition useful. θ_c and θ_s determine when the material starts breaking (larger = chunky, smaller = powdery). The hardening coefficient determines how fast the material breaks once it is plastic (larger = brittle, smaller = ductile). Dry and powdery snow has smaller critical compression and stretch constants, while the opposite is true for wet and chunky snow. Icy snow has a higher hardening coefficient and Young's modulus, with the opposite producing muddy snow.

## 6. Stress-based forces and linearization

The total elastic potential energy can be expressed in terms of the energy density Ψ as ∫_{Ω_0} Ψ(F_E(X), F_P(X)) dX, where Ω_0 is the undeformed configuration of the material. The MPM spatial discretization of the stress-based forces is equivalent to differentiation of a discrete approximation of this energy with respect to the Eulerian grid node material positions. However, we do not actually deform the Eulerian grid so we can think of the change in the grid node locations as being determined by the grid node velocities. That is, if x_i is the position of grid node i, then x̂_i = x_i + Δt v_i would be the deformed location of that grid node given the current velocity v_i of the node.

The MPM approximation to the total elastic potential can be written as Φ(x̂) = Σ_p V^0_p Ψ(F̂^E_p(x̂), F^{P,n}_p), where V^0_p is the volume of material originally occupied by particle p, F^{P,n}_p is the plastic part of F at particle p at time t^n and F̂^E_p is the elastic part related to x̂.

With this convention, the MPM spatial discretization of the stress-based forces is given as

−f_i(x̂) = ∂Φ/∂x̂_i (x̂) = Σ_p V^0_p · ∂Ψ/∂F_E (F̂^E_p(x̂), F^{P,n}_p) (F^{E,n}_p)^T ∇w^n_ip.       (5)

That is, f_i(x̂) is the force on grid node i resulting from elastic stresses. This is often written in terms of the Cauchy stress σ_p = (1/J^n_p) · ∂Ψ/∂F_E (F̂^E_p(x̂), F^{P,n}_p) (F^{E,n}_p)^T as

f_i(x̂) = −Σ_p V^n_p σ_p ∇w^n_ip,                                                   (6)

where V^n_p = J^n_p V^0_p is the volume of the material occupied by particle p at time t^n.

We highlight this relation of the MPM spatial discretization to the elastic potential because we would like to evolve our grid velocities v_i implicitly in time. With this convention, we can take an implicit step on the elastic part of the update by utilizing the Hessian of the potential with respect to x̂. The action of this Hessian on an arbitrary increment δu can be expressed as

−δf_i = Σ_j ∂²Φ/∂x̂_i∂x̂_j (x̂) δu_j = Σ_p V^0_p A_p (F^{E,n}_p)^T ∇w^n_ip,             (7)

where

A_p = ∂²Ψ/∂F_E∂F_E (F_E(x̂), F^{P,n}_p) : (Σ_j δu_j (∇w^n_jp)^T F^{E,n}_p)            (8)

and the notation A = C : D is taken to mean A_ij = C_ijkl D_kl with summation implied on indices kl.

### 6.1 Semi-implicit update

We think of the elasto-plastic response as defined from the material positions of the Eulerian grid nodes x̂_i = x_i + Δt v_i. However, as noted in the previous section, we never deform this grid. Therefore, we can think of x̂ = x̂(v) as defined by v. Using these derivatives, we form our implicit update using

v^{n+1}_i = v^n_i + Δt m^{−1}_i ((1 − β) f^n_i + β f^{n+1}_i) ≈ v^n_i + Δt m^{−1}_i (f^n_i + β Δt Σ_j ∂f^n_i/∂x̂_j v^{n+1}_j).

This leads to a (mass) symmetric system to solve for v^{n+1}_i:

Σ_j (I δ_ij + β Δt² m^{−1}_i ∂²Φ^n/∂x̂_i∂x̂_j) v^{n+1}_j = v⋆_i,                     (9)

where the right hand side is

v⋆_i = v^n_i + Δt m^{−1}_i f^n_i                                                       (10)

and β chooses between explicit (β = 0), trapezoidal (β = 1/2), and backward Euler (β = 1).

## 7. Deformation gradient update

We start off by temporarily defining F̂^{E,n+1}_p = (I + Δt ∇v^{n+1}_p) F^{E,n}_p as in (4) and F̂^{P,n+1}_p = F^{P,n}_p, so that initially all the changes get attributed to the elastic part of the deformation gradient

F^{n+1}_p = (I + Δt ∇v^{n+1}_p) F^{E,n}_p F^{P,n}_p = F̂^{E,n+1}_p F̂^{P,n+1}_p.         (11)

The next step is to take the part of F̂^{E,n+1}_p that exceeds the critical deformation threshold and push it into F̂^{P,n+1}_p. We compute the singular value decomposition F̂^{E,n+1}_p = U_p Σ̂_p V^T_p and then clamp the singular values to the permitted range Σ_p = clamp(Σ̂_p, [1 − θ_c, 1 + θ_s]). The final elastic and plastic components of the deformation gradient are computed as

F^{E,n+1}_p = U_p Σ_p V^T_p  and  F^{P,n+1}_p = V_p Σ^{−1}_p U^T_p F^{n+1}_p.           (12)

It can be easily verified that F^{n+1}_p = F^{E,n+1}_p F^{P,n+1}_p.

## 8. Body collisions

We process collisions against collision bodies twice each time step. The first time is on the grid velocity v⋆_i immediately after forces are applied to grid velocities. In the case of semi-implicit integration, this contributes to the right hand side of the linear system, and degrees of freedom corresponding to the colliding grid nodes are projected out during the solve. We apply collisions once more to particle velocities v^{n+1}_p just before updating positions to account for the minor discrepancies between particle and grid velocities due to interpolation. In each case, collision processing is performed the same way. All of our collisions are inelastic.

Collision objects are represented as level sets, which makes collision detection (φ ≤ 0) trivial. In case of a collision the local normal n = ∇φ and object velocity v_co are computed. First, the particle/grid velocity v is transformed into the reference frame of the collision object, v_rel = v − v_co. If the bodies are separating (v_n = v_rel · n ≥ 0), then no collision is applied. Let v_t = v_rel − n v_n be the tangential portion of the relative velocity. If a sticking impulse is required (‖v_t‖ ≤ −μ v_n), then we simply let v'_rel = 0, where the prime indicates that the collision has been applied. Otherwise, we apply dynamic friction, and v'_rel = v_t + μ v_n v_t / ‖v_t‖, where μ is the coefficient of friction. Finally, we transform the collided relative velocity back into world coordinates with v' = v'_rel + v_co.

We used two types of collision objects: rigid and deforming. In the rigid case, we store a stationary level set and a potentially time-varying rigid transform, which we can use to compute φ, n, and v_co at any point. In the deforming case, we load level set key frames and interpolate them similarly to [Selle et al. 2008].

Finally, we utilize a sort of sticky collision in situations where we want snow to stick to vertical or under-hanging surfaces. In this case, Coulomb friction is insufficient since the normal relative velocity would be zero (vertical) or positive (under-hanging and separating due to gravity). We achieve this effect by setting v'_rel = 0 unconditionally for collisions against these surfaces.

## 9. Rendering

Researchers have measured scattering properties by applying scattering and radiative transport theory (see [Wiscombe and Warren 1980]), and this has been popular in graphics as well (see [Nishita et al. 1997]). Our discrete Cartesian grid measures density relative to the material points, giving us a way of showing visual variation between loose and tightly packed snow. This gives us a rendering advantage over a surface or a purely point-based method.

At render time, we rasterize the final simulated material points to the simulation grid using the same kernels from Section 4, but improved anti-aliasing could be obtained with better kernels or a completely different grid. We employ a volumetric path tracer to solve the volume scattering equation using a Henyey-Greenstein phase function that approximates the Mie scattering theory of ice crystals. We typically use a mean-cosine of g = 0.5 to obtain forward scattering, an extinction coefficient σ_t = 724 m⁻¹ and scattering albedo σ_s/σ_t = [0.9, 0.95, 1.0] where σ_s is the scattering coefficient.

## 10. Results

We have simulated a variety of examples that demonstrate the power of our method. Our constitutive model's combination of compressibility, plasticity and hardening automatically handles fracture and packing snow's characteristic sticky effect. In particular, we show a variety of snowball simulations illustrating fracture. We can also handle sculpted initial snow shapes fracturing. Snow's sticky effect is produced when originally disparate pieces of snow are compressed together, which we demonstrate with a growing snowball clobbering a snowman.

Next we demonstrate the characteristic tumbling motion of snow being plowed. The simulation was performed on a translating grid to save computation. Also, we show the practicality of our method for computer animation by simulating snow interacting with animated characters. In particular, a character trudging through snow, and a character digging in snow with an ice ax.

For all of our examples we randomly seeded particles into the volumes we needed to fill in with snow and gave them the same initial parameters. We found that using 4 − 10 particles per grid cell (for initially packed snow) produced plausible results. In addition, we found that we did not need to perform any reseeding of particles, and we also optimized grid operations to occur only on nodes where particles' interpolation radii overlapped. Thus our computation remained proportional to the number of particles and equivalently the number of occupied grid cells.

In some cases we used spatially varying constitutive parameters defined per particle to get more realistic results. For instance, the snowballs were made harder and heavier on the outside with stiffness varied with a noise pattern to get chunky fracture. This mimics our experiments with snowballs in the real world. Similarly, for the walking character, the top layer was stiffer and crunchier to mimic the effect of a night-time temperature drop.

Though simple, the explicit update scheme requires very restrictive time steps for stability; it would often require Δt ≃ 10⁻⁵ to get plausible simulation behavior. By contrast, our semi-implicit method is less restrictive, allowing Δt ≃ 0.5 × 10⁻³ for all of the examples presented in this paper. The semi-implicit update step yields a (mass) symmetric system (9) which we solved using the conjugate residual method. In practice we found only 10-30 iterations were necessary with no preconditioning independent of grid resolution or number of particles.

## 11. Discussion and conclusion

**Comparison to FLIP.** Incompressible FLIP [Zhu and Bridson 2005] has become an extremely popular method in graphics for simulating liquids for many of the same reasons MPM is useful: it is simple to implement, it conserves mass, and it hybridizes grids and particles so that the best features of each representation are gained. The basic essence of both approaches is the use of a background grid as a scratch-pad for calculations that involve non-local transfer of information to accelerate and stabilize computation. The main difference between the two methods is that incompressible FLIP enforces incompressibility as a constraint whereas MPM allows dynamics governed by more general constitutive models. Zhu and Bridson [2005] integrate some notion of stress and strain (together with a rigid grouping technique) to get some constitutive modeling of sand; however, it is not as versatile as the MPM method. One can view MPM [Sulsky et al. 1995] and Incompressible FLIP [Zhu and Bridson 2005] as generalizations of FLIP [Brackbill and Ruppel 1986] beyond its original use in compressible flow. Interestingly, Zhu and Bridson mention MPM in their paper but discount it as being too slow. Our method addresses this criticism of MPM by using semi-implicit time integration and parallelism.

**Limitations.** Our model has generated a large number of compelling examples, but there remains much work to be done. A lot of our parameters were tuned by hand, and it would be interesting to calibrate to measured models. We also neglect interactions with the air, which are important for powder snow and avalanches. Aliasing at render time is sometimes a difficulty, and this could be handled by better filtering or employing more sophisticated rasterization techniques. For example, we hope to experiment with the anisotropic kernel approach of [Yu and Turk 2010]. We are also interested in extending our work to sand simulation or even general fracture. Moreover, using adaptive sparse grids would save memory for uninfluenced nodes which would save memory but not affect computation as we already do not iterate over such nodes.
