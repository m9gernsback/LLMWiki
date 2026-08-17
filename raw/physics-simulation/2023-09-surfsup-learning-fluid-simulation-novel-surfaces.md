# SURFS UP: Learning Fluid Simulation for Novel Surfaces

> Source: arXiv:2304.06197v2 [cs.LG] (https://arxiv.org/abs/2304.06197)
> Collected: 2026-07-04
> Published: 2023-09-08 (v2); originally submitted 2023-04-12

Authors: Arjun Mani\*, Ishaan Preetam Chandratreya\* (Columbia University); Elliot Creager (University of Toronto, Vector Institute); Carl Vondrick, Richard Zemel (Columbia University). \*Authors contributed equally.

Project page: surfsup.cs.columbia.edu

---

## Abstract

Modeling the mechanics of fluid in complex scenes is vital to applications in design, graphics, and robotics. Learning-based methods provide fast and differentiable fluid simulators, however most prior work is unable to accurately model how fluids interact with genuinely novel surfaces not seen during training. We introduce SURFS UP, a framework that represents objects implicitly using signed distance functions (SDFs), rather than an explicit representation of meshes or particles. This continuous representation of geometry enables more accurate simulation of fluid-object interactions over long time periods while simultaneously making computation more efficient. Moreover, SURFS UP trained on simple shape primitives generalizes considerably out-of-distribution, even to complex real-world scenes and objects. Finally, we show we can invert our model to design simple objects to manipulate fluid flow.

## 1. Introduction

Across engineering and science, the simulation of fluid dynamics has become an invaluable tool, and it will be a crucial component for building visual systems that are capable of understanding and interacting with real-world environments. Recently, a new class of simulators has emerged that learn the dynamics of physical systems from data [13, 32, 25]. These simulators offer several advantages over classical simulators by increasing speed, reducing reliance on hand-crafted dynamics models, and providing differentiable rollouts for solving inverse problems. Recent approaches based on graph neural networks (GNNs) have in particular shown impressive accuracy and generalization on a wide range of fluids represented as particle or mesh-based systems [25, 23].

In a wide variety of applications areas, fluid simulation must properly handle interaction with solid structures to attain practical relevance. Many problems involving fluid simulation are fundamentally about object design; for example, designing aerodynamic shapes for cars and airplanes. In robotics too, an intelligent robot would have to understand fluid-surface interactions; for example, to carry a mug of hot coffee to a person without spilling the liquid from the container. In both cases, the need to accurately model how fluids interact with novel solid surfaces — with new shapes, configurations, orientations, and so on — motivates an challenging out-of-distribution (OOD) generalization subproblem for fluid simulation.

In this paper, we tackle this problem by introducing Surface implicit sUbstitution for particles (SURFS UP), a framework for simulating the interactions of fluids and surfaces by representing surfaces using implicit representations [19]. Current GNN-based approaches represent surfaces explicitly, discretizing them into particles and augmenting the graph accordingly [25]. Implicit representations, in particular signed distance functions which represent surfaces as zero-level sets of functions, offer several compelling advantages. They can smoothly represent continuous surfaces, provide rich geometric information (e.g. whether a point is in the interior/exterior of the object), and can scale easily to large objects and scenes. Due to these properties, many state-of-the-art generative models for 3D shapes learn shapes with signed distance functions. We argue that these properties are useful not just for statics but also dynamics: in order to accurately model fluid-surface interactions for potentially complex surfaces, smooth and informative representations of local surface geometry are needed. In turn, we posit that these locally informative representations will enable fluid simulators to appropriately model interaction with never-before-seen surfaces.

Concretely, we propose an approach that integrates signed distance representations of surfaces [22, 19] with graph neural network models [26, 25]. Our architecture follows the encode-process-decode paradigm [25], where the particles in the physical system at time T are encoded into a graph, followed by several message-passing steps, and finally a decoder predicts the dynamics (accelerations). We represent the surface using its signed distance function, and exploit geometric properties of SDFs to model the distance and orientation of fluid particles with respect to the surface.

Experiments show that our approach can model fluid-surface interactions over long rollouts with a high degree of accuracy and visual realism. SURFS UP can model surfaces far beyond its training domain; when trained on simple primitive shapes (e.g. spheres, cones, toruses), we generalize zero-shot to complex real-world objects and scenes represented using neural implicit generative models (Fig. 1). We compare to a method which represents the surface as particles inside the graph network simulator, and show that our model achieves better generalization and efficiency, and can better handle complex surface geometry. Finally, we demonstrate the potential of SURFS UP to solve inverse problems across two object design tasks. Overall, our paper bridges learned physical models for dynamics and 3D implicit representations, and takes a step towards AI models which can understand and help design the physical world.

## 2. Related Work

**Learning Differentiable Simulators.** Using machine learning for predicting and modeling complex physical systems is a rapidly growing area of research. Learned physics simulators have been shown to accurately simulate colliding rigid objects, deformable objects, fluids, and other complex systems [13, 3, 12, 32, 25, 21]. Recent progress in learned fluid simulation has been driven by the Lagrangian viewpoint, which tracks the motion of fluid particles over time. Graph neural networks (GNNs) have in particular emerged as effective forward models for fluid simulation, and have demonstrated better stability and generalization compared to grid-based, convolutional approaches [13, 14, 27, 25]. Sanchez-Gonzalez et al. [25] introduced a GNN architecture which can accurately and generalizably model fluid behavior over long rollouts; most subsequent work builds off their approach [23, 16]. However, most of these works generally consider simple surfaces; e.g. only cube-shaped containers for fluids. There has been little work focused on fluid-surface interactions; Mayr et al. [16] introduce an approach specifically for triangularized meshes. All these approaches use particles or meshes to represent surfaces; we will argue that implicit representations enable learning more accurate, generalizable physical dynamics.

Some works have explored the possibility of using learned fluid simulators for solving inverse problems [27, 12, 2]. Allen et al. [2] showed that graph network simulators can be used to solve design tasks by rolling out fluid trajectories and using gradient-based optimization. In 3D, they show that a 2D plane with a learned height field can be used to split a stream of fluid to fall into several locations on the ground. SDFs have the advantage of being able to learn geometry in a more smooth and unconstrained way, which could help solve inverse problems.

**3D Implicit Representations.** Implicit representations have become state-of-the-art for generative models of 3D objects [17, 22, 6, 29, 30]. These models represent the surface as a function F(x). There are several choices for F. Park et al. [22] show that signed distance functions F(x) are particularly effective and informative representations. Compared to point clouds [1, 28] or voxels [7, 34], models based on SDF representations can smoothly represent complex geometry, are compact and efficient, and can be learned effectively [29, 6]. Follow-up work has studied learning "dual" generative models that jointly learn an unconstrained representation and one composed of primitive shapes [10, 33].

**Implicit Representations for Physical Dynamics.** Some classical particle-based fluid simulators based on the Smoothed Particle Hydrodynamics (SPH) formalism [20] have transitioned from particle-based to implicit surface representations [11, 9, 4]. In these simulators implicit surfaces allow for smoother fluid motion with less artifacts [11]. For general-purpose learned simulators (GNNs), there is little prior work using implicit rather than particle-based representations of surfaces. Another line of work combines implicit generative models with physical simulators [18, 24]. Mezghanni et al. [18] generate more physically stable SDF shapes by backpropagating gradients through a physical simulation layer. Their simulation mainly considers Newtonian dynamics. Our contribution is an effective, generalizable forward model for fluids that represents surfaces accurately and efficiently, and can also be used for solving inverse problems.

## 3. Method

### 3.1. Setup: Particle-Based Fluid Simulation

We address the problem of learning the physical dynamics of fluids interacting with surfaces. Given the state of a physical system X⁰ and some initial conditions (e.g. gravity, other external forces), rolling out a fluid simulation over T steps produces a sequence of states X⁽¹⁾, ..., X⁽ᵀ⁾. In this paper, we focus on particle-based simulation; the state of the system at time t is represented by a set of particles X⁽ᵗ⁾ = (p₁⁽ᵗ⁾, ..., pₙ⁽ᵗ⁾), where pᵢ is the position of particle i in 3D space. A rollout over T steps is produced by repeatedly applying a forward model Sθ : X⁽ᵗ⁾ → X⁽ᵗ⁺¹⁾, which takes in the particle positions at time t (and optionally a short history t − 1, ...) and produces the next-step particle positions. While the forward model can be used to directly predict X⁽ᵗ⁺¹⁾, most methods instead predict intermediate values Y, typically next-state accelerations for each particle, which can then be numerically integrated (e.g. Euler integration) to produce X⁽ᵗ⁺¹⁾; concretely, our task is to learn the parameters θ of this forward model fθ : X⁽ᵗ⁾ → Y.

### 3.2. Graph Networks for Particle-Based Simulation

Graph neural networks lend themselves naturally to particle-based simulation, since they compute pairwise interactions between nodes and aggregate these interactions. Graph Network-based Simulators (GNS), a model architecture introduced by Sanchez-Gonzalez et al. [25], have in particular shown state-of-the-art performance on simulating fluids over long rollouts. These methods follow an "encode-process-decode" paradigm. First, the state X⁽ᵗ⁾ is encoded into a graph, where nodes vᵢ are instantiated using a set of features (e.g. previous velocities, particle type, etc.); nodes vᵢ, vⱼ are then connected with an edge eᵢⱼ if their distance is less than a connectivity radius ε. Each node and edge is associated with an embedding. The "processor" stage then passes the encoded graph through M message-passing steps. Each message-passing step takes the current graph {(vᵢ, vⱼ, eᵢⱼ)}⁽ᵐ⁾. An edge module first computes the updated edge embeddings eᵢⱼ⁽ᵐ⁺¹⁾ = fₑ(vᵢ⁽ᵐ⁾, vⱼ⁽ᵐ⁾, eᵢⱼ⁽ᵐ⁾); then the edge embeddings are aggregated to compute updated node embeddings vᵢ⁽ᵐ⁺¹⁾ = fₙ(vᵢ⁽ᵐ⁾, Σⱼ∈N(i) eᵢⱼ⁽ᵐ⁾), where N(i) are the set of neighbors of node i. fₑ and fₙ are generally MLPs with 2-3 hidden layers, and the weights are shared across edges/nodes (although differing across message passing steps). Finally, the "decoder" step applies an MLP f_D to the final node embeddings to predict the accelerations {yᵢ}.

In our problem, we further assume that there exists some rigid surface S that interacts with the fluid throughout the simulation. The GNS approach handles surfaces by discretizing the surface into particles (i.e. a point cloud) and adding these particles {sᵢ} to the graph (denoting them by a different particle type, and masking during position updates) [25]. Follow-up work for mesh-based simulation handles surfaces similarly by representing the surface as an irregular mesh and adding nodes for mesh vertices [23].

### 3.3. Modeling Fluid-Surface Interactions with SDFs

We propose to model the interactions of fluids and surfaces with signed distance function (SDF) representations of surfaces. An SDF represents a watertight surface as a function F(p) = s, which takes a spatial point p ∈ ℝ³ and outputs its distance s to the closest corresponding point on the surface. The function is "signed", such that it takes on positive values for points outside the surface and negative values in the surface interior. The surface of the object is implicitly represented as the zero-level set F(p) = 0. Explicit representations of the surface can be constructed by applying meshing algorithms such as Marching Cubes [15].

Almost every surface can be described by an SDF. For several primitive shapes SDFs can be written down analytically (e.g. spheres, cones, cylinders); boolean operations on these shapes such as unions and intersections give rise to more complex shapes [31]. SDFs can also be represented discretely as voxel grids; or more recently for finer geometry, as neural SDFs Fθ(p) which learn to accurately approximate F from mesh-based supervision.

#### 3.3.1 Locality and Geometric Information for Fluid-Surface Interactions

A key insight of our method is that fluid-surface interactions are inherently about local rather than global surface geometry. The interaction of a fluid with a surface depends on a small local region of the surface, over which the geometry can have limited variation. This suggests that an effective representation of local surface geometry, trained on a variety of object shapes, can generalize OOD to shapes that may look different globally. By contrast, particles are not an effective representation of surface geometry; for any moderately complex surface, discretization leads to artifacts such as non-smooth fluid motion and even penetration of the surface boundary (we confirm this empirically).

By contrast, we argue that SDFs are a smooth, richly informative representation of local surface geometry for learning generalizable fluid-surface interactions. Given a solid surface represented as an SDF F(p), we can use properties of the SDF to inform the behavior of a fluid particle as it reaches the surface. The value of the SDF F(p) gives the distance from the particle at point p to the closest point on the surface p′. Moreover, the SDF gradient ∇F(p) provides the unit-norm displacement vector from the particle to its closest surface point (p−p′)/‖p−p′‖. This can be shown by observing that the SDF decreases most quickly on the line from p to p′. Thus, the SDF and its gradient provide the distance and orientation of the fluid particle w.r.t. to its closest surface point; as the particle approaches the surface, its acceleration will more closely approach ∇F(p) and it will tend to rebound. Moreover, since the gradient varies smoothly because of the continuity of F, these features do not suffer from artifacts.

Higher order derivatives of the SDF can also be used to gain geometric information. For example, we could march to the surface by computing p − F(x)∇F(x). At the surface, the Hessian ∇²F(x) is the shape operator; its eigenvalues provide the principal directions of surface curvature κ₁ and κ₂, and the mean curvature is H = ½Tr(∇²F). We can also estimate the surface curvature via finite differences by slightly perturbing the gradient vector on each axis and computing the SDF. In this paper, we only use the SDF and its gradient as features without curvature information; this can be seen as an effective theory where the relevant "local region" of the surface is a single closest point on the surface. As we show, modeling surfaces using SDF representations helps our fluid simulator generalize beyond the available training data by modeling fluid-surface interactions for unseen surfaces.

### 3.4. Model

Having developed our ideas about SDFs and modeling fluid-surface interactions, we now describe our approach, which we call Surface implicit sUbstitution for particles (SURFS UP). We learn a forward predictor fθ : X⁽ᵗ⁾, F → Y, which takes as input a set of particle positions and a surface implicitly parametrized by an SDF F. We adopt the encode-process-decode paradigm for our model, but make two key changes. In the encoder step, for each fluid particle pᵢ we add the value of the SDF F(pᵢ) and its gradient ∇F(pᵢ) to the initial node representations, such that the new representation is v′ᵢ⁽⁰⁾ = [vᵢ⁽⁰⁾, F(pᵢ), ∇F(pᵢ)]. This is the way that the surface is encoded into the model; subsequently no particles representing the surface are added to the graph. The updated node embeddings are then passed through the "processor" with several message-passing steps and then decoded to predict the accelerations as standard. The other modification we make is to weight particles close to the surface higher during training when predicting dynamics. This has the effect of teaching the model to prioritize modeling fluid-surface interactions accurately. Since the model is predicting next-step accelerations, our loss becomes:

> L = Σ_{F(pᵢ) > α} ‖aᵢ⁽ᵗ⁾ − âᵢ⁽ᵗ⁾‖² + Σ_{F(pᵢ) ≤ α} λ ‖aᵢ⁽ᵗ⁾ − âᵢ⁽ᵗ⁾‖²  (1)

In our experiments, we set α based on the "neighborhood radius" of the classical simulator we train against, and set λ = 5. We found that this weighting helped the model learn surface interactions more quickly without sacrificing overall accuracy on fluid prediction. Note that the SDF allows loss weighting to be implemented in a very natural way, by simple thresholding. Our approach is shown in Fig. 3.

### 3.5. Other Advantages of SDF Representations

We have argued for SDFs from the perspective of achieving smooth, information-rich representations of local surface geometry. Here we mention other advantages of SDFs, each of which we demonstrate in our experimental results.

**Efficient message passing in the GNN.** By modeling surfaces implicitly, we reduce the number of unique particles needed to compose the GNN's state. This allows us to perform more lightweight and computationally efficient simulation, as well as run the model for more message-passing steps. This advantage becomes especially clear for large objects/scenes or objects with complex surface geometry.

**Shape Design with SDFs.** SDFs are a useful paradigm for shape design and assembly. This is because compositions of shapes can be generated by union, intersection, and difference operations; e.g. the union of two SDFs F₁ and F₂ is min(F₁, F₂). The construction of shapes using primitives and these operations is known as Constructive Solid Geometry (CSG), and is implemented in many CAD packages for object design [8]. Moreover the recent emergence of neural SDF models as state-of-the-art 3D shape representations, offers another compelling avenue for shape design with end-to-end learning. These suggest that good forward models with SDFs could be leveraged for design problems.

## 4. Experiments

### 4.1. Fluid Domains

We evaluate our approach on complex prediction tasks involving fluids interacting with a variety of surfaces. Our main contribution here is a 3D fluid dataset consisting of water interacting with a range of primitive shapes, across shape parameters, positions, and orientations. For the ground-truth simulator we use SPlisHSPlasH [5], a 3D-particle-based fluid simulator based on the SPH technique.

**PrimShapes Dataset.** We train SURFS UP on a 3D water dataset, where the fluid interacts with various shapes. We initialize a block of fluid directly above the shape, then let it fall due to gravity. The entire scene takes place in a 1×1×2 m container. A random rotation is applied to the base shape which sits on the bottom of the container, and the initial position of the shape is also randomized. We extract 800 time-steps from the ground-truth fluid rollout (with Δt = 0.005); this corresponds to 4000 steps for the classical simulator, which requires very small time-steps for stability [25].

We use five "primitive" shapes in our dataset: spheres, boxes, cylinders, cones, and toruses. These shapes have SDFs with analytical forms. (E.g. the simplest form is the origin-centered, radius-r sphere with SDF F(p) = ‖p‖₂ − r; the others tend to be more complex). We emphasize that SURFS UP is trained only on simulations containing these primitive shapes and generalizes zero-shot to complex objects and scenes. Our key insight is that accurate fluid-surface simulation depends on understanding local surface geometry, of which a significant diversity is expressed by these shapes (like curvature, holes, differently-sloped faces, corners). Leveraging this and the properties of SDFs, SURFS UP can generalize to interactions with surfaces of entirely novel global geometry. Our training and test set consists of 1000 and 100 simulations respectively.

#### 4.1.1 Generalization Test-Sets

We create a range of qualitative and quantitative evaluation scenarios to test our model's generalization ability. The first three below assess generalization to novel analytical SDFs (e.g. unions min(f₁, f₂) or differences max(f₁, −f₂)), and the last to real-world shapes represented as neural SDFs fθ.

- **Prim-OOD (60 simulations).** This contains the same shapes with OOD shape parameters from the training set (e.g. cylinder with higher radius r and lower height h).
- **Prim-Unions (40).** This test set includes all possible pairwise unions which 'merge' two of the primitive shapes.
- **Funnels (12).** We examine the model's ability to handle analytical "differences" of shapes by creating funnels, formed by carving an inverted cone out of a cylinder.
- **'Complex' Scenes (7).** As the key, challenging test of our model's generalization, we simulate fluid interacting with several complex real-world objects. To do so, we leverage neural SDFs of shapes, which can represent complex shapes with high accuracy and fidelity (Sec. 3.3). Instead of an analytical SDF f(p), we use a trained neural SDF fθ(p) to generate our SDF features during our forward pass. To test our model's ability to generalize zero-shot to complex objects/scenes, we train a single SIREN model [30] for 7 fine-grained objects (including the coral, lion, and room scenes shown in Fig. 1, Fig. 4). For each object we create a fluid scene using the ground-truth simulator, and evaluate SURFS UP on this small Complex-Scenes dataset. To represent the geometry at an appropriate scale, these objects are scaled 2x in the fluid scene compared to previous datasets. To test our model on families of shapes, which gives us the capacity to solve inverse problems, we train a variational DeepSDF model [22] for the ShapeNet chair and bowl categories.

### 4.2. Training Details

For all experiments, we train our model on the PrimShapes dataset. The training data is pairs X⁽ᵗ⁾, X⁽ᵗ⁺¹⁾ from the ground-truth simulator. We use a graph network (GN) architecture with 10 message-passing steps and train with Adam for 2M steps.

### 4.3. Metrics and Baseline

Although we train on next-step prediction, we measure performance on full rollouts. We use mean Chamfer distance between the predicted particles P and ground-truth G to measure overall rollout agreement (averaging across timesteps). Compared to MSE, Chamfer distance is permutation-invariant and therefore a better measure of similarity between fluid flows [25]. This metric, however, can be noisy since it averages over long rollouts on chaotic systems with many particles. Since we focus on the quality of fluid-surface interactions, we also compute a "Chamfer surface" metric that focuses on prediction errors near the surface. For each time-step, we consider the predicted point cloud only near the surface (where F(p) < α for threshold α) and measure the Chamfer distance of Pα to G, summing over particles; we do this symmetrically for G. Intuitively this focuses on discrepancies between P and G for fluid motion near the surface.

Since surface penetration is a serious failure mode, we also measure the number of particles inside the surface through the rollout (summing over the number of time-steps). Additionally, we compute the average SDF value for particles inside the surface, indicating the extent of surface penetration (since SDFs become increasingly negative deeper into the surface interior).

**Baseline.** Our main comparison is to the graph network simulator (GNS) proposed by Sanchez Gonzalez et al. [25]. Their approach represents surfaces explicitly through discretization into particles, which are added to the graph and participate in the message-passing. To implement this baseline, we convert all the SDFs in our datasets to meshes using Marching Cubes [15]. From this mesh we uniformly sample 2000 surface particles (comparable to the number of fluid particles in our simulations) and add them to the graph. In all our experiments we compare our implicit SURFS UP approach to this baseline with explicit surface particles.

While the baseline method could in principle be extended to include local surface information (e.g. using surface normal estimates for each particle as additional features, or mesh connectivity), we omit such an extension here. This is because any explicit representation of large surfaces quickly becomes computationally infeasible, especially for large objects/scenes or complex geometry. Whereas the simulation quality of SURFS UP scales with the capacity of the SDF network fθ, the baseline quality scales with the number of particles. We show in Sec 5 that SURFS UP still outperforms (with lower computational cost and inference time) a baseline with more particles.

### 4.4. Quantitative Results (Table 1)

| Testing Set | Chamfer SURFS UP | Chamfer GNS | Chamfer Surface SURFS UP | Chamfer Surface GNS | Number Inside SURFS UP | Number Inside GNS | Inside Mean SDF SURFS UP | Inside Mean SDF GNS |
|---|---|---|---|---|---|---|---|---|
| Primitives | 0.0297 | 0.0285 | 4.704 | 5.451 | 0 | 2000 | -1.04e-11 | -2.48e-05 |
| Primitives-OOD | 0.0321 | 0.0343 | 10.951 | 18.445 | 324 | 33006 | -1.65e-06 | -0.0006 |
| Primitives-Unions | 0.0380 | 0.0348 | 24.553 | 26.307 | 10000 | 63000 | -4.46e-05 | -0.001 |
| Funnels | 0.0362 | 0.0521 | 9.990 | 13.663 | 2 | 7204 | -2.51e-09 | -0.001 |
| Complex-Scenes | 0.0638 | 0.2658 | 50.521 | 276.176 | 40513 | 257722 | -0.0011 | -0.026 |

## 5. Results

SURFS UP can accurately predict fluid behavior over long rollouts, interacting with a range of complex surfaces (Fig. 4). Across the different analytical primitive shapes in our test sets and different orientations, we can generate accurate and visually realistic predictions of fluid behavior. Our key result is the following: we find that SURFS UP can perform effective simulation with surfaces that are significantly out-of-distribution, and even generalize to complex real-world shapes and scenes. This demonstrates that SURFS UP can leverage the rich geometric information provided by the SDF for generalizing to novel surfaces expressed as neural SDFs.

**Quantitative Results and Comparison to Baseline.** We evaluate SURFS UP on rollouts from ID and OOD test sets of shapes with analytical SDFs, and on complex scenes, with comparison to the GNS baseline. Across all test sets, our model's fluid predictions display significantly lower surface penetration than the baseline (e.g. 324 vs. 33006 particles on average for the primitives+OOD test set). Moreover, for those few particles which have penetrated the surface, the average SDF value for our method is nearly zero; this implies that any particle that penetrates the boundary (F(p) < 0) is quickly projected outward to the region F(p) > 0. On Chamfer distance near the surface, which measures overall accuracy of fluid-surface interactions beyond surface penetration, our method consistently improves over the baseline. Overall Chamfer distance between the two models is generally comparable. This is unsurprising given that small differences in particle positions along long time-horizons, potentially far from the surface, can accumulate error.

**Generalizing to Complex Scenes.** We evaluate SURFS UP on chairs and bowls from ShapeNet, and fine-grained objects and scenes in the real world. Remarkably SURFS UP trained only with primitive shapes generalizes zero-shot to complex shapes/scenes represented as neural SDFs. This is notable because our chosen real-world objects differ widely, and second, neural SDFs are imperfect compared to analytical SDFs (e.g. not fulfilling the property ‖∇f‖ = 1). Despite these challenges, SURFS UP produces rollouts with accurate and realistic fluid dynamics, capturing fine-grained behavior near complex surfaces. Our method also avoids unintuitive artifacts, such as surface penetration, seen in the GNS baseline. For the coral scene, our method's fluid rollouts accurately capture and percolate through the fine tentacle structure of the coral. Our method also scales accurately to large scenes such as the room scene. By contrast, the baseline's predictions consistently exhibit penetration of the furniture surfaces in the scene due to insufficient resolution.

**Efficiency of Simulation.** We study comparing SURFS UP as we increase the number of surface particles for the GNS baseline (which in our experiments is afforded 2000 surface particles). Note that there is a tradeoff between performance and computational cost (memory, time) for the baseline; more particles improves surface resolution while also increasing graph sizes. We examine a scene in the Primitives-Unions test set (union of a sphere and box), for which GNS's predictions display significant surface penetration, and increase surface particles from 2000 to 5000. Correspondingly GNS's fluid predictions improve, with less surface penetration. However, the baseline with 5000 particles still shows an order magnitude more penetration than our method (12285 vs. 490 particles). Moreover its computational cost, measured as the maximum particle graph size (# edges) during the rollout, almost doubles with 5000 surface particles. In contrast SURFS UP achieves near-zero surface-penetration with constant, smaller fluid graphs, overcoming the baseline's cost-performance tradeoff. We similarly analyze the room scene, increasing the number of surface particles to 5K and 10K. Remarkably, SURFS UP here outperforms even a 10000-particle baseline (Ours 125.39 vs. baseline 194.98 Chamfer Surface). This suggests fundamental advantages in scaling for simulation with implicit surfaces.

**Scaling up SURFS UP.** As a final benchmark of unusual size and complexity, we assessed SURFS UP on a natural scene with complex topography (Puncak Jaya mountains, Indonesia). This scene was 40 × 27 × 6 m³ in size (6840 m³ compared to roughly 10 m³ for previous scenes), and contained 68,600 fluid particles (order magnitude more than previous scenes). The predictions of SURFS UP correctly handle complex features such as slopes, confluences, and valleys between the mountains. Note that while GNS would require O(1m) particles to represent this scene, we leave the network size for SIREN unchanged from smaller scenes. These results demonstrate the potential of our method for large-scale, realistic dynamics.

**Inverse Design.** Finally, we evaluate SURFS UP on its potential to solve object design tasks. We show the ability of our model to design both parametrized shapes, by optimizing the shape parameters with gradients, as well as shapes represented by neural SDF models.

*Parametrized Design Tasks.* We consider the funnel, which is an inverted capped cone carved out of a cylinder, for which we have derived an analytical SDF. This shape is parametrized by the cylinder radius R, height H, cone height h = H; and the radii r₁ and r₂ of the bottom and top circles that "cap" the cone, with r₁ > r₂. In our setup, we drop a block of fluid directly onto the object. We consider two tasks: designing a bowl where the task is to contain the fluid inside the object, and a funnel where the task is to concentrate the water onto a location onto the ground. We optimize r₁ (which we call the "capture radius" that captures fluid into the object) and r₂ (the "filter radius" which decides how much water to filter onto the ground). For the funnel, the desired solution is large r₁ and small r₂, and for the bowl we want r₂ → 0. If our learned model is performing well, the model should be able to discover these solutions.

We roll out our model for 50 (bowl) and 75 (funnel) timesteps. Our reward measures the log probability of a Gaussian centered at the desired location of the fluid particles. For the bowl task, we use the bottom of the object, i.e. N((0., 0., h), Σ), where h is the object height. For the funnel we use a 2D Gaussian N((0., 0.), Σ) and measure the reward on particles that reach the ground during training. For a given design, we roll out our model and obtain gradients, which we use to iteratively refine the design. Qualitative results show that starting from a sub-optimal design with low r₁ and r₂ > 0, our model successfully converges for the bowl; similarly the funnel converges from a suboptimal to an optimal solution. This shows that over long rollouts and hundreds of message-passing steps with dense fluid-surface interactions, our model's gradients are useful for solving inverse design problems.

*Latent Space Design.* We further examined whether SURFS UP could directly optimize in the latent space of a DeepSDF model, trained on ShapeNet chairs. For this investigation, as a proof-of-concept we aimed to discover a novel chair that traps and contains falling water (i.e. maximizes the "bowl reward" above). Given a DeepSDF model fθ(p, z) with latent code z₀, we iteratively refine the design by rolling out our simulator for 100 time-steps, computing a reward, and updating z via gradient-based optimization. Across multiple trials, our model converges from an sub-optimal initial chair to a final design that can contain water and retains the semantics of a chair.

## 6. Conclusion

In this paper, we have taken a first step towards integrating implicit 3D representations into the dynamical simulation of physical models. SURFS UP realizes this approach by incorporating the implicit representation of solid surfaces (via SDFs) into a graph neural network fluid simulator. As such, SURFS UP is able to accurately model how fluids interact with surfaces, including highly complex surfaces unseen in training. We find that promoting this type of OOD generalization is helpful in both forward and inverse contexts.

**Acknowledgements.** The authors thank Huy Ha for help with visualizations of fluid rollouts, Jan Bender for helpful feedback on SPlisHSPlasH, and Kelsey Allen, Tobias Pfaff, and Alvaro Sanchez-Gonzalez for advice on graph network simulators. They thank Max Helman for early setup work on SPlisHSPlasH. This research is partially supported by the NSF STC for Learning the Earth with Artificial Intelligence and Physics, and the NSF NRI Award #1925157. AM is supported by the NSF fellowship.

## References

[1] Panos Achlioptas, Olga Diamanti, Ioannis Mitliagkas, and Leonidas J Guibas. Learning representations and generative models for 3d point clouds. arXiv preprint arXiv:1707.02392, 2017.

[2] Kelsey R Allen, Tatiana Lopez-Guevara, Kimberly Stachenfeld, Alvaro Sanchez-Gonzalez, Peter Battaglia, Jessica Hamrick, and Tobias Pfaff. Physical design using differentiable learned simulators. arXiv preprint arXiv:2202.00728, 2022.

[3] Peter Battaglia, Razvan Pascanu, Matthew Lai, Danilo Jimenez Rezende, et al. Interaction networks for learning about objects, relations and physics. Advances in neural information processing systems, 29, 2016.

[4] Jan Bender and Dan Koschier. Divergence-free smoothed particle hydrodynamics. In Proceedings of the 14th ACM SIGGRAPH / Eurographics Symposium on Computer Animation, SCA '15, page 147–155, 2015.

[5] Jan Bender and Dan Koschier. Divergence-free smoothed particle hydrodynamics. In Proceedings of the 14th ACM SIGGRAPH / Eurographics Symposium on Computer Animation, SCA '15, page 147–155, 2015.

[6] Siddhartha Chaudhuri, Daniel Ritchie, Jiajun Wu, Kai Xu, and Hao Zhang. Learning generative models of 3d structures. In Computer Graphics Forum, volume 39, pages 643–666. Wiley Online Library, 2020.

[7] Christopher B Choy, Danfei Xu, JunYoung Gwak, Kevin Chen, and Silvio Savarese. 3d-r2n2: A unified approach for single and multi-view 3d object reconstruction. In Proceedings of the European Conference on Computer Vision (ECCV), 2016.

[8] James D Foley, Foley Dan Van, Andries Van Dam, Steven K Feiner, and John F Hughes. Computer graphics: principles and practice, volume 12110. Addison-Wesley Professional, 1996.

[9] Christoph Gissler, Andreas Peer, Stefan Band, Jan Bender, and Matthias Teschner. Interlinked sph pressure solvers for strong fluid-rigid coupling. ACM Transactions on Graphics (TOG), 38(1):1–13, 2019.

[10] Zekun Hao, Hadar Averbuch-Elor, Noah Snavely, and Serge Belongie. Dualsdf: Semantic shape manipulation using a two-level representation. pages 7631–7641, 2020.

[11] Dan Koschier and Jan Bender. Density maps for improved sph boundary handling. In Proceedings of the ACM SIGGRAPH/Eurographics Symposium on Computer Animation, pages 1–10, 2017.

[12] Yunzhu Li, Jiajun Wu, Russ Tedrake, Joshua B Tenenbaum, and Antonio Torralba. Learning particle dynamics for manipulating rigid bodies, deformable objects, and fluids. In ICLR, 2019.

[13] Yunzhu Li, Jiajun Wu, Jun-Yan Zhu, Joshua B Tenenbaum, Antonio Torralba, and Russ Tedrake. Propagation networks for model-based control under partial observation. In 2019 International Conference on Robotics and Automation (ICRA), pages 1205–1211. IEEE, 2019.

[14] Zhijian Liu, William T Freeman, Joshua B Tenenbaum, and Jiajun Wu. Physical primitive decomposition. In Proceedings of the European Conference on Computer Vision (ECCV), pages 3–19, 2018.

[15] William E Lorensen and Harvey E Cline. Marching cubes: A high resolution 3d surface construction algorithm. ACM siggraph computer graphics, 21(4):163–169, 1987.

[16] Andreas Mayr, Sebastian Lehner, Arno Mayrhofer, Christoph Kloss, Sepp Hochreiter, and Johannes Brandstetter. Boundary graph neural networks for 3d simulations. arXiv preprint arXiv:2106.11299, 2021.

[17] Lars Mescheder, Michael Oechsle, Michael Niemeyer, Sebastian Nowozin, and Andreas Geiger. Occupancy networks: Learning 3d reconstruction in function space. In Proceedings IEEE Conf. on Computer Vision and Pattern Recognition (CVPR), 2019.

[18] Mariem Mezghanni, Théo Bodrito, Malika Boulkenafed, and Maks Ovsjanikov. Physical simulation layer for accurate 3d modeling. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13514–13523, 2022.

[19] Mateusz Michalkiewicz, Jhony K Pontes, Dominic Jack, Mahsa Baktashmotlagh, and Anders Eriksson. Implicit surface representations as layers in neural networks. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4743–4752, 2019.

[20] J. J. Monaghan. Smoothed particle hydrodynamics. Annual Review of Astronomy and Astrophysics, 30:543–574, Jan. 1992.

[21] Damian Mrowca, Chengxu Zhuang, Elias Wang, Nick Haber, Li F Fei-Fei, Josh Tenenbaum, and Daniel L Yamins. Flexible neural representation for physics prediction. Advances in neural information processing systems, 31, 2018.

[22] Jeong Joon Park, Peter Florence, Julian Straub, Richard Newcombe, and Steven Lovegrove. Deepsdf: Learning continuous signed distance functions for shape representation. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 165–174, 2019.

[23] Tobias Pfaff, Meire Fortunato, Alvaro Sanchez-Gonzalez, and Peter Battaglia. Learning mesh-based simulation with graph networks. In International Conference on Learning Representations, 2020.

[24] Edoardo Remelli, Artem Lukoianov, Stephan Richter, Benoit Guillard, Timur Bagautdinov, Pierre Baque, and Pascal Fua. Meshsdf: Differentiable iso-surface extraction. In Advances in Neural Information Processing Systems, volume 33, pages 22468–22478. Curran Associates, Inc., 2020.

[25] Alvaro Sanchez-Gonzalez, Jonathan Godwin, Tobias Pfaff, Rex Ying, Jure Leskovec, and Peter Battaglia. Learning to simulate complex physics with graph networks. In International Conference on Machine Learning, pages 8459–8468. PMLR, 2020.

[26] Franco Scarselli, Marco Gori, Ah Chung Tsoi, Markus Hagenbuchner, and Gabriele Monfardini. The graph neural network model. IEEE transactions on neural networks, 20(1):61–80, 2008.

[27] C. Schenck and D. Fox. Spnets: Differentiable fluid dynamics for deep neural networks. In Proceedings of the Second Conference on Robot Learning (CoRL), 2018.

[28] Dong Wook Shu, Sung Woo Park, and Junseok Kwon. 3d point cloud generative adversarial network based on tree structured graph convolutions. 2019.

[29] Vincent Sitzmann, Eric R. Chan, Richard Tucker, Noah Snavely, and Gordon Wetzstein. Metasdf: Meta-learning signed distance functions. In Proc. Neurips, 2020.

[30] Vincent Sitzmann, Julien N.P. Martel, Alexander W. Bergman, David B. Lindell, and Gordon Wetzstein. Implicit neural representations with periodic activation functions. In Proc. NeurIPS, 2020.

[31] Shubham Tulsiani, Hao Su, Leonidas J. Guibas, Alexei A. Efros, and Jitendra Malik. Learning shape abstractions by assembling volumetric primitives. In Computer Vision and Pattern Recognition (CVPR), 2017.

[32] Benjamin Ummenhofer, Lukas Prantl, Nils Thuerey, and Vladlen Koltun. Lagrangian fluid simulation with continuous convolutions. In International Conference on Learning Representations, 2019.

[33] Subeesh Vasu, Nicolas Talabot, Artem Lukoianov, Pierre Baqué, Jonathan Donier, and Pascal Fua. Hybridsdf: Combining deep implicit shapes and geometric primitives for 3d shape representation and manipulation. In International Conference on 3D Vision, 2022.

[34] Zhirong Wu, S. Song, A. Khosla, Fisher Yu, Linguang Zhang, Xiaoou Tang, and J. Xiao. 3d shapenets: A deep representation for volumetric shapes. In 2015 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 1912–1920, 2015.
