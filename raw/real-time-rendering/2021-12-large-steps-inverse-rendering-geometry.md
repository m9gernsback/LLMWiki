# Large Steps in Inverse Rendering of Geometry

> Source: PDF in raw/real-time-rendering/ (ACM Trans. Graph. 40, 6, Article 248; https://doi.org/10.1145/3478513.3480501)
> Collected: 2026-07-22
> Published: 2021-12

Authors: Baptiste Nicolet (École Polytechnique Fédérale de Lausanne, EPFL, Switzerland); Alec Jacobson (University of Toronto, Canada); Wenzel Jakob (EPFL, Switzerland)

## Abstract

Inverse reconstruction from images is a central problem in many scientific and engineering disciplines. Recent progress on differentiable rendering has led to methods that can efficiently differentiate the full process of image formation with respect to millions of parameters to solve such problems via gradient-based optimization.

At the same time, the availability of cheap derivatives does not necessarily make an inverse problem easy to solve. Mesh-based representations remain a particular source of irritation: an adverse gradient step involving vertex positions could turn parts of the mesh inside-out, introduce numerous local self-intersections, or lead to inadequate usage of the vertex budget due to distortion. These types of issues are often irrecoverable in the sense that subsequent optimization steps will further exacerbate them. In other words, the optimization lacks robustness due to an objective function with substantial non-convexity.

Such robustness issues are commonly mitigated by imposing additional regularization, typically in the form of Laplacian energies that quantify and improve the smoothness of the current iterate. However, regularization introduces its own set of problems: solutions must now compromise between solving the problem and being smooth. Furthermore, gradient steps involving a Laplacian energy resemble Jacobi's iterative method for solving linear equations that is known for its exceptionally slow convergence.

We propose a simple and practical alternative that casts differentiable rendering into the framework of preconditioned gradient descent. Our preconditioner biases gradient steps towards smooth solutions without requiring the final solution to be smooth. In contrast to Jacobi-style iteration, each gradient step propagates information among all variables, enabling convergence using fewer and larger steps.

Our method is not restricted to meshes and can also accelerate the reconstruction of other representations, where smooth solutions are generally expected. We demonstrate its superior performance in the context of geometric optimization and texture reconstruction.

CCS Concepts: Computing methodologies → Rendering; Shape modeling.

Additional Key Words and Phrases: differentiable rendering, geometry reconstruction, Laplacian mesh processing

## 1 Introduction

Differentiable rendering is an emerging tool for solving challenging inverse problems involving light transport. Methods in this area propagate derivatives through the full process of image formation to minimize a user-provided objective function defined on a high-dimensional space of scene parameters. The resulting derivatives encode the complex and ambiguous relationship of rendered pixels to light sources, the material, and the shape of observed objects. Physically based variants furthermore account for interreflection to compute derivatives due to indirectly observed objects. Compared to existing 3D reconstruction techniques, the main allure of differentiable rendering lies in its comparative lack of assumptions and potential to outperform standard methods in challenging situations.

Yet, the availability of derivatives is no panacea: gradient-based optimization of a non-convex objective can easily converge to local minima representing low-quality solutions. Notably, this situation almost always occurs when the scene contains mesh-based geometric representations. Optimizing a crude initial guess (e.g. a sphere) will necessarily require large-scale deformation, which manifests in the form of silhouette gradients that "pull" a sparse set of polygons into a target configuration, for example towards silhouettes observed in a reference photograph. A large gradient step could then turn part of the object inside-out, introduce numerous local self-intersections, or distort the triangulation so that the given vertex budget is not effectively used.

When the optimization relies on a pure rendering loss, such issues are essentially irrecoverable: geometric distortion is generally invisible in renderings, and unobserved inverted geometry does not generate gradients at all! Since there is no inherent correction mechanism, later gradient steps are likely to compound existing issues. Seen in another way, this fragility indicates that the non-convex objective is simply not amenable to gradient-based optimization. Such issues are not restricted to sparse shape-related gradients: for example, noisy derivatives of Monte Carlo methods can cause many similar problems.

A common way to mitigate such robustness issues is to make the optimization aware of the mesh quality, typically by imposing regularization in the form of Laplacian or bi-Laplacian smoothness energies. This certainly helps to stabilize the optimization, but it also introduces a new set of problems: solutions must now compromise between satisfying the original objective and being smooth. Regularization also requires a weighting factor, which adds a challenging hyper-parameter choice. In cases where the output contains both smooth and non-smooth regions, there may not be a good global setting for this parameter.

A third issue appears when first-order gradients are used to optimize a discrete Laplacian energy. In this case, each variable generates derivative terms that only affect variables in a local neighborhood: the 1-ring in the case of common discrete Laplacian operators for meshes. Such local information exchange along edges has been studied in iterative methods for solving sparse linear systems including the Jacobi and Gauss-Seidel methods. Both are known for their exceptionally slow convergence precisely due to this inherent locality.

We propose a simple and practical alternative to Laplacian regularization for differentiable rendering that is more robust, less sensitive to hyperparameter choices, and which accelerates convergence at equal time. Our method can be alternatively interpreted as casting differentiable rendering into the framework of Sobolev preconditioned gradient descent or as a re-parameterization of the input geometry resembling differential coordinates [Sorkine 2006]. Our preconditioned optimization biases gradient steps towards smooth solutions, but it does so without requiring the final solution to be smooth. In contrast to Jacobi-style iteration, each gradient step propagates information among all variables, enabling convergence using fewer and larger steps.

Our method solves a sparse linear system at every iteration, which has negligible cost compared to the primal and differential rendering phases. It works on any domain with a suitable discrete Laplacian operator, and we experimentally evaluate its performance in the context of geometric optimization and texture reconstruction.

The name of our submission is inspired by an influential article by Baraff and Witkin [1998] that pioneered the use of implicit timesteps to improve the robustness of cloth simulation. Our method admits a similar interpretation as an implicit timestep of a diffusion process.

## 2 Background and Related Work

### 2.1 Differentiable Rendering

Rendering is increasingly used as a sub-component within methods that rely on optimization to accomplish a particular task. For example, methods in the analysis-by-synthesis category [Patow and Pueyo 2003] reconstruct the shape and appearance of objects from images, using rendered candidate images to update a virtual scene representation. Embedded within a neural encoder-decoder architecture, a rendering step can convert latent scene representations into images that are consumed by convolutional layers [Genova et al. 2018]. The scene could itself be represented by a neural network that is queried many times during the rendering process [Mildenhall et al. 2020]. All of these applications involve high-dimensional parameter domains requiring first-order optimization, which has led to renewed interest in rendering methods with an explicit differentiation operation.

Suppose that a rendering algorithm is represented as a function R that maps an input vector of scene parameters x ∈ R^n to a rendered image y ∈ R^p. If R accounts for global illumination, an individual scene parameter can often affect the entire image, hence the Jacobian matrix J_R = ∂R/∂x ∈ R^{p×n} is generally dense. Both of n and p could be in the millions, making explicit computation or storage of this matrix infeasible. Instead, differentiable rendering algorithms realize efficient matrix-vector products involving this matrix without ever constructing it. Typically, reverse-mode propagation [Griewank and Walther 2008] is desired, which converts an image-space derivative δy into a parameter derivative δx via the product δx = J_R^T δy.

Work on differentiable rendering algorithms falls into two broad categories: starting with the early work of Loper et al. [2014], rasterization-based methods account for primary visibility and local shading [Kato et al. 2018; Liu et al. 2019; Ravi et al. 2020; Laine et al. 2020]. They achieve excellent performance but do not support indirect effects like shadows and interreflection.

### 2.2 Physically based methods

Another line of work targets derivatives of physically based light simulations [Gkioulekas et al. 2016; Li et al. 2018; Zhang et al. 2019; Nimier-David et al. 2019]. Efficient differentiation schemes in this area exploit the physical reciprocity of light along with reversible steps of the computation [Nimier-David et al. 2020; Vicini et al. 2021]. Visibility-induced discontinuities pose a challenge in physically-based methods and require special treatment to avoid bias [Li et al. 2018; Loubet et al. 2019; Bangaru et al. 2020; Zhang et al. 2020]. Finally, integrals evaluated within rendering algorithms change following differentiation, and recent work [Zeltner et al. 2021; Zhang et al. 2021] has investigated specialized Monte Carlo sampling strategies that account for this.

This article focuses on shape reconstruction, where global illumination plays a lesser role, and we therefore use the differentiable rasterizer of Laine et al. [2020] in our experiments. Section 4 also investigates the behavior of our method in a physically based renderer based on Monte Carlo integration.

### 2.3 The Laplace Operator

The Laplace operator is the workhorse of modern geometry processing. The Laplacian Δ is one of the elementary differential operators; it arises in countless physical problems including the diffusion of heat, electrostatic potentials, and incompressible fluid flow. On an n-dimensional Euclidean domain:

    Δf = ∂²f/∂x₁² + ⋯ + ∂²f/∂xₙ².   (1)

The Laplacian possesses a well-studied set of eigenvalues and eigenfunctions. On a 1D interval such as [0, 1], the eigenfunctions are sinusoidal oscillations, whose frequency increases as i → ∞:

    λ_i = −i²π²,   f_i(x) = √2 cos(iπx).   (i = 0, …)   (2)

They provide a convenient orthonormal frequency basis of the underlying domain, and this behavior also carries over to other kinds of Laplacian operators, e.g. on curved surfaces. This is the foundation of Fourier analysis on such general domains.

Two other aspects are relevant: the first eigenvalue λ₀ equals zero, which simply shows that Δ maps constant functions to zero. Next, the eigenvalue λ_i has a quadratic dependence on the index i. In other words, Δ greatly amplifies the magnitude of high-frequency signals. Conversely, a hypothetical inverse operator "Δ⁻¹" would greatly attenuate the magnitude of high frequencies. This frequency-dependent attenuation will be a key ingredient of our method.

Laplacians and smoothness. The Dirichlet energy E(f) can be used to quantify the overall smoothness of a function f on a Euclidean domain Ω. It is defined proportional to the integrated squared norm of the function's gradient:

    E(f) := ½ ∫_Ω ‖∇f‖² dx,   (3)

which can be cast into an inner product involving the Laplacian:

    = ½ ∫_Ω ∇f·∇f dx = C − ½ ∫_Ω f·Δf dx = C − ½ ⟨f, Δf⟩.   (4)

where the effectively constant term C depends only on the boundary conditions; it is therefore usually ignored in definitions of the Dirichlet energy.

The heat equation is a partial differential equation of the form

    ∂f(t, x)/∂t = Δ_x f(t, x),   (5)

where the Laplacian is taken with respect to the spatial coordinates. This equation models the diffusion of heat within a solid material. As t → ∞, f becomes progressively smoother and eventually approaches an equilibrium. This equilibrium solution is uniquely defined and has the smallest possible Dirichlet energy.

### 2.4 Discrete Laplacians

Consider a polygonal mesh M = (V, E) with a set of n vertices and m edges. A generalized discrete Laplacian operator L on this mesh can be defined as follows:

    (L)_ij = −w_ij            if (i, j) ∈ E
             Σ_{(i,k)∈E} w_ik  if i = j
             0                otherwise         (6)

The weights w_ij ∈ R discretize the first derivative along an edge, and the signed addition of multiple first derivatives within L extends the notion of a second derivative to signals on M.

Analogous to the smooth Dirichlet energy E(f) = −½⟨f, Δf⟩, we can now also define a Dirichlet energy in terms of L:

    E(f) = ½⟨f, Lf⟩ = ½ fᵀ Lf.   (7)

It generalizes the notion of smoothness to discrete signals f that are sampled at vertices of the curved domain M. The missing negation is due to a different sign convention used for graph Laplacians.

Common Mesh Laplacians. Various weights w_ij can be chosen to obtain Laplacian operators with slightly different properties. The combinatorial Laplacian is based only on the topology of the input graph and sets w_ij = 1 for all edges (i, j) ∈ E. Previous works [Nealen et al. 2006; Botsch and Kobbelt 2004b] have observed its good properties for mesh optimization. The cotangent Laplacian [Pinkall and Polthier 1993; Dziuk 1988] derived by integrating the Laplace-Beltrami operator over Voronoi regions yields a more accurate discretization of the mean curvature flow, albeit with adverse effects on mesh quality [Kazhdan et al. 2012].

### 2.5 Sobolev Preconditioning

Section 3.4 interprets our method as a form of Sobolev preconditioned gradient descent [Neuberger 1985; Karátson and Lóczi 2005; Osher et al. 2018; Park et al. 2021] applied to inverse rendering. In geometry processing, existing works use the Laplacian and related operators in place of more complex mesh-energy Hessians during a Newton-type descent [Kovalsky et al. 2016; Zhu et al. 2018; Yu et al. 2021; Claici et al. 2017; Rabinovich et al. 2017]. Most recently, Wang and Solomon [2021] propose a modification of the Adam optimizer [Kingma and Ba 2014] by reparametrizing harmonic functions in terms of the Laplacian's underlying metric, resulting in an — albeit quite different — form of Sobolev preconditioned Adam optimizer.

### 2.6 Active Surface Models

Our method is also related to Active Surface Models that optimize a deformable mesh subject to extrinsic forces and an intrinsic smoothness energy [Terzopoulos et al. 1988]. Motivated by this approach, Wickramasinghe et al. [2021] applied semi-implicit regularization to a graph neural network for surface reconstruction and volume segmentation. In contrast, our goal is to accelerate convergence without the typical compromises that regularization entails.

## 3 Method

Our goal is to determine a methodology for taking large descent steps in mesh optimization problems using differentiable rendering. We explain our proposed technique by considering a model problem:

    minimize over x ∈ R^{n×3}   Φ(R(x)),   (8)

where x ∈ R^{n×3} collects mesh vertex positions along rows, and Φ is a loss function measuring the reconstruction accuracy of images produced by a renderer R (we use an L1 loss in our experiments). The relevant property is that both R and Φ are differentiable almost everywhere. We assume here that R renders images with known camera poses.

### 3.1 Conventional Gradient Descent

Given initial mesh vertex positions, we may attempt to optimize the problem in Equation 8 by applying gradient descent:

    x ← x − η ∂Φ/∂x,   (9)

where η > 0 is the scalar step length or learning rate.

Differentiation of R produces two very different gradient terms: shading gradients and silhouette gradients (Fig. 2). Shading gradients account for discrepancies in surface normals and tend to be small and uniformly distributed when measured on mesh vertices. Meanwhile, silhouette gradients account for gross discrepancies and concentrate large but sparse gradient terms on vertices composing the shape's silhouette in each image (under mild assumptions, a set of size O(√n)). Naively following silhouette gradients quickly leads to an unrecoverable tangled mesh, where shading gradients have no opportunity to help improve. Decreasing the step-size η will delay this process, but the mesh nevertheless becomes highly distorted by the time silhouettes are resolved enough for shading gradients to dominate.

A toy example illustrates the problematic nature of sparse gradients: a 1D "mesh" made of evenly-spaced line segments on [−1, +1] is optimized to match a reference shape covering [−1/2, +1/2]. The first step of gradient descent pulls the outermost vertices inward, but it moves them too far so that they end up within the "interior" of the 1D shape. A subsequent gradient step targets the next outer pair of vertices, and this pattern repeats to yield a tangled shape with multiple inverted elements.

### 3.2 Regularization

In geometry processing, the conventional approach to tame tangled meshes is to append a Laplacian regularization objective, altering Equation 8 to:

    minimize over x ∈ R^{n×3}   Φ(R(x)) + (λ/2) tr(xᵀ L x),   (10)

where L ∈ R^{n×n} is a sparse, symmetric positive definite Laplacian matrix that discretizes Dirichlet energy [Solomon et al. 2014]. Without loss of generality, L also could be a power of the Laplacian, such as squared Laplacian energy or bi-Laplacian. The parameter λ > 0 balances between the original objective and regularization. The gradient descent update changes to:

    x ← x − η (∂Φ/∂x + λ L x).   (11)

For large λ, the regularization term dominates and the descent behaves as a forward Euler integration of mean curvature flow, known to be unstable even for mild step sizes [Desbrun et al. 1999]. For small λ, the effect of the regularization is diminished by this scale factor, but also by the same root cause of the forward Euler instability: the gradient contribution L x ∈ R^{n×3} is a highly local action. Mesh Laplacians have the connectivity of an adjacency matrix. Under favorable assumptions, O(√n) gradient descent iterations will be necessary to propagate information of any one vertex to all other vertices of a mesh. Appending a regularization term diffuses sparse gradients, but only locally and dependently on the mesh resolution.

### 3.3 Second-order Optimization

If Laplacian regularization is such a disappointment for gradient descent, then why is it so popular in geometry processing? The answer is that in that subfield it is much more common to apply second-order optimization such as Newton's method. If all other objective terms are quadratic convex functions of x — like tr(xᵀ L x) — then a single step of Newton's method leads to the global optimum. Applying Newton's method to the regularized problem in Equation 10 gives:

    x ← x − η (∂²Φ/∂x² + λ L)⁻¹ (∂Φ/∂x + λ L x),   (12)

where the Hessian of the regularization term is simply the Laplacian matrix L. Examining the toy 1D example, a single Newton iteration suffices to smoothly move all vertices into essentially the right place. Unfortunately, the Hessian of the differentiable rendering term is far too complicated:

    ∂²Φ/∂x² = (∂²Φ/∂R²)(∂R/∂x) + (∂Φ/∂R)(∂R/∂x)².   (13)

These second-order terms are computationally expensive and delicate to compute. They are unavailable in many automatic differentiation systems. If the renderer R accounts for global illumination, transparency, or has differentiable lighting parameters, the resulting matrix ∂²Φ/∂x² ∈ R^{n×n} may be dense. Requiring O(n²) storage and O(n³) computation for linear solving per iteration, this is intractable for even modest mesh resolutions.

The role of (∂²Φ/∂x² + λ L)⁻¹ can be understood as diffusing the (potentially sparse and concentrated) gradient updates over the entire domain. Our key idea is to achieve this diffusion without incurring the cost of a full-blown second-order optimization.

### 3.4 Modified Gradient Descent

Our proposed modification of the gradient descent update is to precondition the original objective gradients with a convex combination of the identity matrix I and the mesh Laplacian L:

    x ← x − η (I + λ L)⁻ᵖ ∂Φ/∂x.   (14)

where p ≥ 1 further controls the amount of diffusion and later enables a useful reparameterization interpretation. For now, it suffices to consider p = 1, though ultimately our final update rule will be most analogous to p = 2. Since I + λ L is sparse, the associated linear system can be solved efficiently.

We prefer the combinatorial Laplacian mainly for its computational efficiency: thanks to the purely topological dependence, a potentially expensive factorization of Equation 14 can be reused across iterations. (We did not observe singularities or noticeable qualitative differences between cotangent and combinatorial Laplacian in our experiments.)

There are various ways of interpreting our proposed approach.

Quasi-Newton method. Our formulation can be viewed as a modification of the full Newton's update in Equation 12, where the exact Hessian of the original objective in the gradient preconditioner is replaced with the identity I:

    x ← x − η (I + λ L)⁻¹ (∂Φ/∂x + λ L x),   (15)

the remaining difference being the presence of the regularization in the gradient term +λ L x. This modified update accelerates convergence of the regularized update from Equation 11 and will therefore still converge to a regularized solution. In contrast, our goal is to benefit from accelerated convergence without compromising on minimizing Φ, hence we furthermore replace the last term in parentheses with the pure rendering gradient ∂Φ/∂x. In this way, we may view our descent as a form of Sobolev or inverse-Laplacian preconditioning.

Diffusion reparameterization. A single implicit Euler timestep of coordinate-wise heat diffusion of any vector-valued quantity u ∈ R^{n×3} over the mesh as a graph has the form

    argmin_x  ½‖x − u‖² + λ ½ tr(xᵀ L x),   (16)

whose solution is revealed by the Euler-Lagrange equation:

    x = (I + λ L)⁻¹ u.   (17)

In this view, λ may be seen as the temporal duration of diffusion. For a fixed Laplacian L, the Jacobian of x as a function of the introduced variables u is:

    ∂x/∂u = (I + λ L)⁻¹.   (18)

Thus, an alternative interpretation of our update in Equation 14 is conventional gradient descent based on a reparameterized problem min Φ(R(x(u))) involving a single-step of implicit heat diffusion via the chain rule:

    u ← u − η (∂x/∂u)(∂Φ/∂x).   (19)

Together with Equation 17, the corresponding update rule for the positions x reduces to

    x ← (I + λ L)⁻¹(u − η (∂x/∂u)(∂Φ/∂x)) = x − η (I + λ L)⁻² ∂Φ/∂x,   (20)

which is equivalent to Equation 14 with p = 2.

These reparameterized coordinates u bear some resemblance to the differential coordinates of Lipman et al. [2004] and Sorkine [2005] defined as u = L x. Descent can also be applied in the parameterization by x = L⁻¹ u, which corresponds to the asymptotic case λ → ∞ (special care must be taken to handle the rank deficiency of L).

Compared to gradient descent, our method diffuses concentrated silhouette gradients and smoothly moves the entire mesh. Compared to Laplacian regularization, we do not modify the original objective function and consequently are less sensitive to the hyper-parameter λ. This means that the step size η can be significantly larger without fear of instability or mesh tangling.

### 3.5 Momentum and Variance

Practical usage of gradient descent often benefits from introducing momentum terms. We apply momentum modifications to the update of the parameters u which linearly control the mesh positions via Equation 17.

The classic momentum variant:

    g ← (I + λ L)⁻ᵖ ∂Φ/∂x,
    m₁ ← β₁ m₁ + (1 − β₁) g,
    u ← u − η m₁ / (1 − β₁ᵏ),   (21)

The widely used Adam optimizer [Kingma and Ba 2014] extends this with a component-wise preconditioning scheme based on second-order moments:

    m₂ ← β₂ m₂ + (1 − β₂) g²,
    u ← u − η [m₁/(1 − β₁ᵏ)] / (√(m₂/(1 − β₂ᵏ)) + ε),   (22)

We observed that aggressive steps resulting from this component-wise preconditioner tend to disturb the smoothness of the result. We therefore prefer a more uniform adaptation and refer to this update rule as UniformAdam, which differs from AdaMax [Kingma and Ba 2014] that applies the infinity norm over time. Our final update rules:

    g ← (I + λ L)⁻¹ ∂Φ/∂x,
    m₁ ← β₁ m₁ + (1 − β₁) g,
    m₂ ← β₂ m₂ + (1 − β₂) g²,
    u ← u − [η/(1 − β₁ᵏ)] · [1/√(‖m₂‖_∞/(1 − β₂ᵏ))] · m₁,   (23)

where x(u) = (I + λ L)⁻¹ u, and g² is the component-wise square.

### 3.6 Comparison of Gradient-based Optimizers

Figure 4 compares six different gradient-based optimization schemes. Preconditioning based on second-order moments leads to differences between optimization on x versus optimization of u due to the component-wise division in Equations 22 and 23. The results shown in this paper are based on an optimization of the parametric representation u.

### 3.7 Remeshing

Our method is easily combined with a remeshing step applied once or periodically during the optimization. Figures 3 and 5 showcase results obtained with the technique of Botsch and Kobbelt [2004b], by isotropically remeshing the shape with a target edge length equal to half of the current average value. Isotropic remeshing is harmonious with our use of the combinatorial Laplacian L, as both operations prefer regular surface tessellations. We remesh at manually specified timesteps and decrease the step size by a factor of 0.8 each time to improve stability; finding the optimal schedule and incorporating curvature adaptivity are both interesting directions for future work.

### 3.8 Numerical Solution

Our method requires the solution of a sparse linear system based on the connectivity of the input mesh. This system is strictly positive definite for finite λ > 0, and the addition of an identity leads to good numerical conditioning. We experimented with two approaches: the conjugate gradient method, and a direct solver based on a fill-in reducing sparse Cholesky factorization.

We use CHOLMOD [Chen et al. 2008] for the second approach, using the simplicial method and nested dissection (NESDIS) ordering. Our reliance on a combinatorial Laplacian is beneficial here, since the Cholesky factor can be reused across iterations. Remeshing steps must, however, update the factorization. The overhead introduced by the factorization is on the order of a few optimization steps (see Table 1). Solving linear systems using the direct solver was always multiple orders of magnitude faster in our experiments. However, we observed in synthetic experiments that the computation time of the one-time factorization step grows super-linearly as a function of mesh size, and there could be a point where the conjugate gradient method becomes competitive.

## 4 Results

Large timesteps. Figure 6 optimizes the 3D mesh of a sphere from a single viewpoint so that it matches a reference image of a larger sphere. The geometry is purely emissive, which leads to rendered images that are essentially binary; we intentionally disable shading to isolate the effect of the sparse silhouette gradients. Our method converges within a few hundred iterations. We then vary the λ parameter of the regularization baseline to show configurations where there is too little, just enough, and too much regularization. With regularization, descent eventually converges to a spherical shape of the right size, but the geometry is highly non-uniform. The shape collapses to a point when the regularization term dominates the optimization objective. Due to the fundamental compromise between the two loss terms, the optimization eventually stagnates in a λ-dependent stalemate.

Mesh reconstruction. Figure 7 provides a comprehensive comparison of methods in a reconstruction of six meshes using both shading and silhouette gradients and observation from multiple views. In some cases, the initial state of the optimization was specially adapted to the topology of the desired output. For example, the Bob optimization uses a toroidal initialization. One and four holes have been cut into the spherical initializations of the Planck and T-shirt optimizations, respectively. The descent step size was optimized on a per-shape basis to achieve the best reconstruction quality at equal time. For the regularization baselines, we additionally optimized the regularization weight λ on a per-shape basis, while our method uses a fixed λ in all cases. The regularization baselines obtain the best results using a traditional Adam optimizer with additional component-wise preconditioning, while the results of our method use UniformAdam.

In general, we find that our method reliably converges to high-quality meshes, while the effects of regularization are more nuanced and problem-dependent. In addition to regularization via the combinatorial Laplacian (L), we also examine the behavior of a bi-Laplacian (L²) that captures a stronger notion of smoothness. However, even with a tuned weight and step size, we found convergence at equal time inferior to the original Laplacian L. Starting with a maximally smooth initialization (e.g. a perfect icosphere), our method gradually decreases smoothness as needed to introduce spatial detail, whereas regularization-based techniques begin with a vertical cliff introduced when geometric gradients attempt to pull the silhouette into place.

Influence of the number of viewpoints. Figure 8 compares the reconstruction quality of our method and a regularized baseline as the number of available viewpoints increases. More views encode additional information; each viewpoint contributes information about its respective set of silhouette vertices, which reduces the sparsity of these problematic gradients. Still, we observe noticeable changes and instability in baseline reconstructions even when the number of viewpoints is relatively large.

Influence of the λ parameter. Our method has a tunable parameter λ that controls the implicit time step of the diffusion process. For λ = ∞, preconditioning computes the steady-state solution of the heat equation, while λ = 0 disables our method. We generally use values in the range 15–50. Extremely large values (or λ = ∞) significantly dampen high-frequencies, which can impede our method's ability to reconstruct fine details.

Texture reconstruction using Monte Carlo sampling. Taking stock of its assumptions and requirements, we can recognize that our method's operating range extends beyond mesh reconstruction: any optimization involving sparse or noisy gradients potentially stands to benefit given a suitable Laplacian operator to quantify smoothness on an underlying domain. This includes albedo textures, displacement or normal maps, 3D volumes (e.g. participating media), temporally varying data, and potentially even alternative implicit geometric representations like signed distance functions.

Figure 10 analyzes the benefits of our method in texture reconstruction. We use Mitsuba 2 [Nimier-David et al. 2019] to optimize the textured back wall (1024×1024 pixels) of a Cornell box-like scene with diffuse inter-reflection. The texture starts out with a constant 50% gray value. Renderings use a resolution of 108×108 pixels at 4 samples/pixel, of which only 76×76 pixels show the back wall. Due to the constant injection of variance, both naïve and regularized optimization via Adam converge slowly, producing texture reconstructions contaminated by severe amounts of fine-scale noise. Our approach attenuates this fine-scale noise before it reaches the texture, which accelerates convergence.

Implementation details. All experiments were performed on a Linux Ryzen 3990X workstation using a TITAN RTX graphics card. We implemented our shape reconstruction pipeline on top of the nvdiffrast differentiable rasterizer by Laine et al. [2020], along with a spherical harmonics shading model [Ramamoorthi and Hanrahan 2001] evaluated in PyTorch [Paszke et al. 2019]. In our case, relatively few fixed viewpoints are used in experiments. At each iteration, we render the tentative shape reconstruction from this set of viewpoints in one large batch and compute the error as the mean absolute error (MAE) across pixels of all viewpoints. Following initialization, all steps of the computation run on the GPU: we upload the sparse Cholesky factor onto the GPU and use NVIDIA's cuSPARSE library for sparse forward- and back-substitution via the routine csrsm2_solve [Naumov 2011]. We found it performance-critical to ensure the use of single precision arithmetic due to the roughly 16× lower double precision throughput on current NVIDIA GPUs.

Performance. Figure 11 decomposes the per-iteration cost. The additional cost of preconditioning using a sparse Cholesky factorization is negligible compared to the (significant) time spent on the primal and adjoint rendering phases. Iterative solution of the linear system using conjugate gradients is feasible, albeit at significantly higher per-iteration cost.

Table 1 (selected values). Shape | Views | |V| | Fact. (ms) | η₁ (baseline) | η₂ (ours):
Bob 16 / 2,145 / 7 / 1e-2 / 6e-2;
Bunny 16 / 10,242 / 52 / 1e-2 / 2e-1;
Cranium 16 / 10,242 / 52 / 1e-2 / 1e-1;
Dragon (start) 25 / 12 / 1 / – / 1e-1;
Dragon (end) 25 / 76,774 / 492 / – / 1.1e-2;
Nefertiti 25 / 40,492 / 285 / 1e-2 / 1e-1;
Planck 16 / 10,205 / 54 / 1e-2 / 6e-2;
T-Shirt 16 / 10,252 / 37 / 1e-2 / 6e-2;
Suzanne 13 / 10,242 / 52 / 1e-2 / 4e-2.

## 5 Conclusion

Differentiable rendering is a promising new tool for solving challenging inverse problems. Yet, inversion of even a few nontrivial parameters leads to ambiguous and non-convex objectives, causing gradient-based optimization to simply explode or find absurd solutions leveraging this ambiguity. To render this framework practical, we must inject knowledge about the expected nature of a solution, which has traditionally involved regularization that necessarily compromises on solving the original problem. Our method represents a large step towards robust geometry optimization using a preconditioner that alleviates issues arising from the derivative of the visibility in a scene.

Our method is computationally cheap, easy to implement, and substantially improves the quality of reconstructions at equal time. At the same time, it is not flawless: distortion and self-intersections can still occur. It cannot change the topology by punching holes or melding overlapping geometry. Unconditionally robust geometric optimization will clearly require further innovation.

Our approach also shows how going to second order in a subset of the problem can greatly improve the robustness within an overall first-order optimization. Real-world usage of differentiable rendering requires simultaneous optimization of camera pose, geometry, and textures, which tightly couples the degrees of freedom. Generalizing such partial use of second-order optimization to other parameter combinations is a promising direction for future work.
