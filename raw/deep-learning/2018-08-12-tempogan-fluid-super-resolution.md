# tempoGAN: A Temporally Coherent, Volumetric GAN for Super-resolution Fluid Flow

> Source: ACM Transactions on Graphics, Vol. 37, No. 4, Article 95 (August 2018), https://doi.org/10.1145/3197517.3201304
> Collected: 2026-07-03
> Published: 2018-08

Authors: You Xie, Aleksandra Franz, Mengyu Chu, Nils Thuerey — Technical University of Munich.

## Abstract

We propose a temporally coherent generative model addressing the super-resolution problem for fluid flows. Our work represents a first approach to synthesize four-dimensional physics fields with neural networks. Based on a conditional generative adversarial network that is designed for the inference of three-dimensional volumetric data, our model generates consistent and detailed results by using a novel temporal discriminator, in addition to the commonly used spatial one. Our experiments show that the generator is able to infer more realistic high-resolution details by using additional physical quantities, such as low-resolution velocities or vorticities. Besides improvements in the training process and in the generated outputs, these inputs offer means for artistic control as well. We additionally employ a physics-aware data augmentation step, which is crucial to avoid overfitting and to reduce memory requirements. In this way, our network learns to generate advected quantities with highly detailed, realistic, and temporally coherent features. Our method works instantaneously, using only a single time-step of low-resolution fluid data. We demonstrate the abilities of our method using a variety of complex inputs and applications in two and three dimensions.

CCS Concepts: Computing methodologies → Neural networks; Physical simulation.
Additional Key Words and Phrases: physics-based deep learning, generative models, computer animation, fluid simulation.

## 1 Introduction

Generative models were highly successful in the last years to represent and synthesize complex natural images [Goodfellow et al. 2014]. These works demonstrated that deep convolutional neural networks (CNNs) are able to capture the distribution of, e.g., photos of human faces, and generate novel, previously unseen versions that are virtually indistinguishable from the original inputs. Likewise, similar algorithms were shown to be extremely successful at generating natural high-resolution images from a coarse input [Karras et al. 2017]. However, in their original form, these generative models do not take into account the temporal evolution of the data, which is crucial for realistic physical systems. In the following, we will extend these methods to generate high-resolution volumetric data sets of passively advected flow quantities, and ensuring temporal coherence is one of the core aspects that we will focus on below. We will demonstrate that it is especially important to make the training process aware of the underlying transport phenomena, such that the network can learn to generate stable and highly detailed solutions.

Capturing the intricate details of turbulent flows has been a long-standing challenge for numerical simulations. Resolving such details with discretized models induces enormous computational costs and quickly becomes infeasible for flows on human space and time scales. While algorithms to increase the apparent resolution of simulations can alleviate this problem [Kim et al. 2008], they are typically based on procedural models that are only loosely inspired by the underlying physics. In contrast to all previous methods, our algorithm represents a physically-based interpolation, that does not require any form of additional temporal data or quantities tracked over time. The super-resolution process is instantaneous, based on volumetric data from a single frame of a fluid simulation. We found that inference of high-resolution data in a fluid flow setting benefits from the availability of information about the flow. In our case, this takes the shape of additional physical variables such as velocity and vorticity as inputs, which in turn yield means for artistic control. A particular challenge in the field of super-resolution flow is how to evaluate the quality of the generated output. As we are typically targeting turbulent motions, a single coarse approximation can be associated with a large variety of significantly different high-resolution versions. As long as the output matches the correlated spatial and temporal distributions of the reference data, it represents a correct solution. To encode this requirement in the training process of a neural network, we employ so-called generative adversarial networks (GANs). These methods train a generator, as well as a second network, the discriminator that learns to judge how closely the generated output matches the ground truth data. In this way, we train a specialized, data-driven loss function alongside the generative network, while making sure it is differentiable and compatible with the training process. We not only employ this adversarial approach for the smoke density outputs, but we also train a specialized and novel adversarial loss function that learns to judge the temporal coherence of the outputs.

We additionally present best practices to set up a training pipeline for physics-based GANs. E.g., we found it particularly useful to have physics-aware data augmentation functionality in place. The large amounts of space-time data that arise in the context of many physics problems quickly bring typical hardware environments to their limits. As such, we found data augmentation crucial to avoid overfitting. We also explored a variety of different variants for setting up the networks as well as training them, and we will evaluate them in terms of their capabilities to learn high-resolution physics functions below.

To summarize, the main contributions of our work are:

- a novel temporal discriminator, to generate consistent and highly detailed results over time,
- artistic control of the outputs, in the form of additional loss terms and an intentional entangling of the physical quantities used as inputs,
- a physics aware data augmentation method,
- and a thorough evaluation of adversarial training processes for physics functions.

To the best of our knowledge, our approach is the first generative adversarial network for four-dimensional functions, and we will demonstrate that it successfully learns to infer solutions for flow transport processes from approximate solutions.

## 2 Related Work

In the area of computer vision, deep learning techniques have achieved significant breakthroughs in numerous fields such as classification [Krizhevsky et al. 2012], object detection [Girshick et al. 2014], style transfer [Luan et al. 2017], novel view synthesis [Flynn et al. 2016], and additionally, in the area of content creation.

One of the popular methods to generate content are so called generative adversarial networks (GANs), introduced by Goodfellow et al. [Goodfellow et al. 2014]. Depending on the kind of input data they take, GANs can be separated into unconditional and conditional ones. The formers generate realistic data from samples of a synthetic data distribution like Gaussian noise. The DC-GAN [Radford et al. 2016] is a good example of an unconditional GAN. The conditional GANs were introduced by Mirza and Osindero [2014], and provide the network with an input that is in some way related to the target function in order to control the generated output. Therefore, conditional variants are popular for transformation tasks, such as image translations problems [Isola et al. 2017] and super resolution problems [Ledig et al. 2016].

In the field of super-resolution techniques, researchers have explored different network architectures. E.g., convolutional networks [Dong et al. 2016] were shown to be more effective than fully connected architectures. These networks can be trained with smaller tiles and later on be applied to images of arbitrary sizes [Isola et al. 2017]. Batch normalization [Lim et al. 2017] significantly improves results by removing value shifting in hidden layers, and networks employing so-called residual blocks [Kim et al. 2016; Lim et al. 2017] enable the training of deep networks without strongly vanishing gradients.

In term of loss functions, pixel-wise loss between the network output and the ground truth data used to be common, such as the L1 and L2 loss [Dong et al. 2016]. Nowadays, using the adversarial structure of GANs, or using pre-trained networks, such as the VGG net [Simonyan and Zisserman 2014] often leads to higher perceptual qualities [Johnson et al. 2016; Mathieu et al. 2015].

Our method likewise uses residual blocks in conjunction with a conditional GAN architecture to infer three-dimensional flow quantities. Here, we try to use standard architectures. While our generator is similar to approaches for image super-resolution [Ledig et al. 2016], we show that loss terms and discriminators are crucial for high-quality outputs.

While most works have focused on single images, several papers have addressed temporal changes of data sets. One way to solve this problem is by directly incorporating the time axis, i.e., by using sequences of data as input and output. E.g., Saito et al. propose a temporal generator in their work [Saito et al. 2017], while Yu et al. [Yu et al. 2017] proposed a sequence generator that learns a stochastic policy. In these works, results need to be generated sequentially, while our algorithm processes individual frames independently, and in arbitrary order, if necessary.

An alternative here is to generate single frame data with additional loss terms to keep the results coherent over time. Bhattacharjee etc. [2017] achieved improved coherence in their results for video frame prediction, by adding specially designed distance measures as a discontinuity penalty between nearby frames. For video style transfer, a L2 loss on warped nearby frames helped to alleviate temporal discontinuities, as shown by Ruder et al. [2016]. Due to the three-dimensional data sets we are facing, we also adopt the single frame view. However, in contrast to all previous works, we propose the use of a temporal discriminator. We will show that relying on data-driven, learned loss functions in the form of a discriminator helps to improve results over manually designed losses. Once our networks are trained, this discriminator can be discarded. Thus, unlike, e.g., aggregation methods, our approach does not influence runtime performance.

More recently, deep learning algorithms have begun to influence computer graphics algorithms. E.g., they were successfully used for efficient and noise-free renderings [Bako et al. 2017; Chaitanya et al. 2017], the illumination of volumes [Kallweit et al. 2017], for modeling porous media [Mosser et al. 2017], and for character control [Peng et al. 2017]. First works also exist that target numerical simulations. E.g., a conditional GAN was used to compute solutions for smaller, two-dimensional advection-diffusion problems [Farimani et al. 2017; Long et al. 2017]. Others have demonstrated the inference of SPH forces with regression forests [Ladicky et al. 2015], proposed CNNs for fast pressure projections [Tompson et al. 2016], learned space-time deformations for interactive liquids [Prantl et al. 2017], and modeled splash statistics with NNs [Um et al. 2017]. Closer to our line of work, Chu et al. [2017] proposed a method to look up pre-computed patches using CNN-based descriptors. Despite a similar goal, their methods still require additional Lagrangian tracking information, while our method does not require any modifications of a basic solver. In addition, our method does not use any stored data at runtime apart from the trained generator model.

As our method focuses on the conditional inference of high-resolution flow data sets, i.e. solutions of the Navier-Stokes (NS) equations, we also give a brief overview of the related work here, with a particular focus on single-phase flows. After the introduction of the stable fluids algorithm [Stam 1999], a variety of extensions and variants have been developed over the years. E.g., more accurate Eulerian advection schemes [Kim et al. 2005; Selle et al. 2008] are often employed, an alternative to which are Lagrangian versions [Magnus et al. 2011; Rasmussen et al. 2003]. While grids are more commonly used, particles can achieve non-dissipative results for which a Eulerian grid would require a significant amount of refinement. Furthermore, procedural turbulence methods to increase apparent resolutions are popular extensions [Kim et al. 2008; Narain et al. 2008; Schechter and Bridson 2008]. In contrast to our work, the different advection schemes and procedural turbulence methods require a calculation of the high-resolution transport of the density field over the full simulation sequence. Our method infers an instantaneous solution to the underlying advection problem based only on a single snapshot of data, without having to compute a series of previous time steps.

## 3 Adversarial Loss Functions

Based on a set of low-resolution inputs, with corresponding high-resolution references, our goal is to train a CNN that produces a temporally coherent, high-resolution solution with adversarial training.

### 3.1 Generative Adversarial Networks

GANs consist of two models, which are trained in conjunction: the generator G and the discriminator D. Both will be realized as convolutional neural networks in our case. For regular ones, i.e., not conditional GANs, the goal is to train a generator G(x) that maps a simple data distribution, typically noise, x to a complex desired output y, e.g., natural images. Instead of using a manually specified loss term to train the generator, another NN, the discriminator, is used as complex, learned loss function [Goodfellow et al. 2014]. This discriminator takes the form of a simple binary classifier, which is trained in a supervised manner to reject generated data, i.e., it should return D(G(x)) = 0, and accept the real data with D(y) = 1. For training, the loss for the discriminator is thus given by a sigmoid cross entropy for the two classes "generated" and "real":

LD(D,G) = Ey∼py(y)[−log D(y)] + Ex∼px(x)[−log(1 − D(G(x)))]
        = Em[−log D(ym)] + En[−log(1 − D(G(xn)))],    (1)

where n is the number of drawn inputs x, while m denotes the number of real data samples y.

In contrast to the discriminator, the generator is trained to "fool" the discriminator into accepting its samples and thus to generate output that is close to the real data from y. In practice, this means that the generator is trained to drive the discriminator result for its outputs to one. Instead of directly using the negative discriminator loss, GANs typically use

LG(D, G) = Ex∼px(x)[−log(D(G(x)))] = En[−log(D(G(xn)))]    (2)

as the loss function for the generator, in order to reduce diminishing gradient problems [Goodfellow 2016]. As D is realized as a NN, it is guaranteed to be sufficiently differentiable as a loss function for G. In practice, both discriminator and generator are trained in turns and will optimally reach an equilibrium state.

As we target a super-resolution problem, our goal is not to generate an arbitrary high-resolution output, but one that corresponds to a low-resolution input, and hence we employ a conditional GAN. In terms of the dual optimization problem described above, this means that the input x now represents the low-resolution data set, and the discriminator is provided with x in order to establish and ensure the correct relationship between input and output, i.e., we now have D(x,y) and D(x, G(x)) [Mirza and Osindero 2014]. Furthermore, previous work [Zhao et al. 2015] has shown that an additional L1 loss term with a small weight can be added to the generator to ensure that its output stays close to the ground truth y. This yields λL1 En ‖G(x) − y‖1, where λL1 controls the strength of this term.

### 3.2 Loss in Feature Spaces

In order to further control the coupled, non-linear optimization process, the features of the underlying CNNs can be constrained. This is an important issue, as controlling the training process of GANs is known as a difficult problem. Here, we extend previous work on feature space losses, which were shown to improve realism in natural images [Dosovitskiy and Brox 2016], and were also shown to help with mode collapse problems [Salimans et al. 2016]. To achieve this goal, an L2 loss over parts or the whole feature space of a neural network is introduced for the generator. I.e., the intermediate results of the generator network are constrained w.r.t. a set of intermediate reference data. While previous work typically makes use of manually selected layers of pre-trained networks, such as the VGG net, we propose to use features of the discriminator as constraints instead.

Thus, we incorporate a novel loss term of the form

Lf = En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2,    (3)

where j is a layer in our discriminator network, and Fj denotes the activations of the corresponding layer. The factor λj_f is a weighting term, which can be adjusted on a per layer basis. It is particularly important in this case that we can employ the discriminator here, as no suitable, pre-trained networks are available for three-dimensional flow problems.

Interestingly, these weights yield different and realistic results both for positive as well as negative choices for the weights. For λf > 0 these loss terms effectively encourage a minimization of the mean feature space distances of real and generated data sets, such that generated features resemble features of the reference. Surprisingly, we found that training runs with λf < 0 also yield excellent, and often slightly better results. As we are targeting conditional GANs, our networks are highly constrained by the inputs. Our explanation for this behavior is that a negative feature loss in this setting encourages the optimization to generate results that differ in terms of the features, but are still similar, ideally indistinguishable, in terms of their final output. This is possible as we are not targeting a single ground-truth result, but rather, we give the generator the freedom to generate any result that best fits the collection of inputs it receives. From our experience, this loss term drives the generator towards realistic detail.

### 3.3 Temporal Coherence

While the GAN process described so far is highly successful at generating highly detailed and realistic outputs for static frames, these details are particularly challenging in terms of their temporal coherence. Since both the generator and the discriminator work on every frame independently, subtle changes of the input x can lead to outputs G(x) with distinctly different details for higher spatial frequencies.

When the ground truth data y comes from a transport process, such as frame motion or flow motion, it typically exhibits a very high degree of temporal coherence, and a velocity field vy exists for which yt = A(yt−1, vt−1_y). Here, we denote the advection operator (also called warp or transport in other works) with A, and we assume without loss of generality that the time step between frame t and t−1 is equal to one. Similarly, in order to solve the temporal coherence problem, the relationship G(xt) = A(G(xt−1), vt−1_G(x)) should hold, which assumes that we can compute a motion vG(x) based on the generator input x. While directly computing such a motion can be difficult and unnecessary for general GAN problems, we can make use of the ground truth data for y in our conditional setting. I.e., in the following, we will use a velocity reference vy corresponding to the target y, and perform a spatial down-sampling to compute the velocity vx for input x.

Equipped with vx, one possibility to improve temporal coherence would be to add an L2 loss term of the form:

L2,t = ‖G(xt) − A(G(xt−1), vt−1_x)‖²_2    (4)

We found that extending the forward-advection difference with backward-advection improves the results further, i.e., the following L2 loss is clearly preferable over Eq. (4):

L2,t = ‖G(xt) − A(G(xt−1), vt−1_x)‖²_2 + ‖G(xt) − A(G(xt+1), −vt+1_x)‖²_2    (5)

where we align the next frame at t + 1 by advecting with −vt+1_x. While this L2,t based loss improves temporal coherence, our tests show that its effect is relatively small. One side effect of this loss term is that it can easily be minimized by simply reducing the values of G(x). However, we do not want to drive the generator towards darker outputs, but rather make it aware of how the data should change over time.

Instead of manually encoding the allowed temporal changes, we propose to use another discriminator Dt, that learns from the given data whose changes are admissible. In this way, the original spatial discriminator, which we will denote as Ds(x, G(x)) from now on, guarantees that our generator learns to generate realistic details, while the new temporal discriminator Dt mainly focuses on driving G(x) towards solutions that match the temporal evolution of the ground-truth y.

Specifically, Dt takes three frames as input. We will denote such sets of three frames with a tilde in the following. As real data for the discriminator, the set ỸA contains three consecutive and advected frames, thus ỸA = {A(yt−1, vt−1_x), yt, A(yt+1, −vt+1_x)}. The generated data set contains correspondingly advected samples from the generator: G̃A(X̃) = {A(G(xt−1), vt−1_x), G(xt), A(G(xt+1), −vt+1_x)}. Similar to our spatial discriminator Ds, the temporal discriminator Dt is trained as a binary classifier on the two sets of data:

LDt(Dt, G) = Em[−log Dt(ỸA)] + En[−log(1 − Dt(G̃A(X̃)))]    (6)

where set X̃ also contains three consecutive frames, i.e., X̃ = {xt−1, xt, xt+1}. Note that unlike the spatial discriminator, Dt is not a conditional discriminator. It does not "see" the conditional input x, and thus Dt is forced to make its judgment purely based on the given sequence.

In Fig. 4 (in the paper), a comparison of the different loss variants for improving temporal coherence is shown. While L2,t reduces overall density content, the result with Dt is clearly closer to the ground truth. The large and jagged values of the regular GAN and the L2,t loss indicate undesirable temporal changes, while Dt and the ground-truth y match closely in terms of their time derivatives.

A simpler variant of the temporal discriminator employs the discriminator without aligning the set of inputs with advection operations, i.e.,

LD′t(D′t, G) = Em[−log D′t(Ỹ)] + En[−log(1 − D′t(G̃(X̃)))]    (7)

with Ỹ = {yt−1, yt, yt+1} and G̃(X̃) = {G(xt−1), G(xt), G(xt+1)}. This version improves results compared to L2,t, but does not reach the level of quality of LDt. Additionally, we found that LDt often exhibits a faster convergence during the training process. This is an indication that the underlying neural networks have difficulties aligning and comparing the data by themselves when using LD′t. This intuition is illustrated in Fig. 5, where we show example content of the regular data sets Ỹ and the advected version ỸA side by side: the advected one leads to clear improvements in terms of aligning the features of the data sets, despite only using the approximated coarse velocity fields vx. Our experiments show that this alignment successfully improves the backpropagated gradients such that the generator learns to produce more coherent outputs.

It is worth pointing out that our formulation for Dt in Eq. (6) means that the advection step is an inherent part of the generator training process. While vx can be pre-computed, it needs to be applied to the outputs of the generator during training. This in turn means that the advection needs to be tightly integrated into the training loop. The results indicate that if this is done correctly, the loss gradients of the temporal discriminator are successfully passed through the advection steps to give the generator feedback such that it can improve its results.

In the general case, advection is a non-linear function, the discrete approximation for which we have abbreviated with A(yt, vt_y) above. Given a known flow field vy and time step, we can linearize this equation to yield a matrix My = A(yt, vt_y) = yt+1. E.g., for a first order approximation, M would encode the Euler-step lookup of source positions and linear interpolation to compute the solution. While we have found first order scheme (i.e., semi-Lagrangian advection) to work well, M could likewise encode higher-order methods for advection.

We have implemented this process as an advection layer in our network training, which computes the advection coefficients, and performs the matrix multiplication such that the discriminator receives the correct sets of inputs. When training the generator, the same code is used, and the underlying NN framework can easily compute the necessary derivatives. In this way, the generator actually receives three accumulated, and aligned gradients from the three input frames that were passed to Dt.

### 3.4 Full Algorithm

While the previous sections have explained the different parts of our final loss function, we summarize and discuss the combined loss in the following section. We will refer to our full algorithm as tempoGAN. The resulting optimization problem that is solved with NN training consists of three coupled non-linear sub-problems: the generator, the conditional spatial discriminator, and the un-conditional temporal discriminator. The generator has to effectively minimize both discriminator losses, additional feature space constraints, and a L1 regularization term. Thus, the loss functions can be summarized as:

LDt(Dt, G) = − Em[log Dt(ỸA)] − En[log(1 − Dt(G̃A(X̃)))]
LDs(Ds, G) = − Em[log Ds(x, y)] − En[log(1 − Ds(x, G(x)))]
LG(Ds, Dt, G) = − En[log Ds(x, G(x))] − En[log Dt(G̃A(X̃))]
             + En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2 + λL1 En ‖G(x) − y‖1    (8)

Our generator has to effectively compete against two powerful adversaries, who, along the lines of "the enemy of my enemy is my friend", implicitly cooperate to expose the results of the generator.

Algorithm 1: tempoGAN training algorithm

```
1: for number of training steps do
2:   for kDs do
3:     Compute data-augmented mini batch x, y
4:     Update Ds with ∇Ds [LDs(Ds, G)]
5:   for kDt do
6:     Compute data-augmented mini batch X̃, Ỹ
7:     Compute advected frames ỸA and G̃A(X̃)
8:     Update Dt with ∇Dt [LDt(Dt, G)]
9:   for kG do
10:    Compute data-augmented mini batch x, y, X̃
11:    Compute advected frames G̃A(X̃)
12:    Update G with ∇G [LG(Ds, Dt, G)]
```

## 4 Architecture and Training Data

While our loss function theoretically works with any realization of G, Ds and Dt, their specifics naturally have significant impact on performance and the quality of the generated outputs. A variety of network architectures has been proposed for training generative models, and in the following, we will focus on pure convolutional networks for the generator, i.e., networks without any fully connected layers. A fully convolutional network has the advantage that the trained network can be applied to inputs of arbitrary sizes later on.

We have experimented with a large variety of generator architectures, and while many simpler networks only yielded sub-optimal results, we have achieved high quality results with generators based on the popular U-net [Isola et al. 2017; Ronneberger et al. 2015], as well as with residual networks (res-nets) [Lim et al. 2017]. The U-net concatenates activations from earlier layers to later layers (so called skip connections) in order to allow the network to combine high- and low-level information, while the res-net processes the data using by multiple residual blocks. Each of these residual blocks convolves the inputs without changing their spatial size, and the result of two convolutional layers is added to the original signal as a "residual" correction. In the following, we will focus on the latter architecture, as it gave slightly sharper results in our tests.

We found the discriminator architecture to be less crucial. As long as enough non-linearity is introduced over the course of several hidden layers, and there are enough weights, changing the connectivity of the discriminator did not significantly influence the generated outputs. Thus, in the following, we will always use discriminators with four convolutional layers with leaky ReLU activations (leaky tangent of 0.2 for the negative half space) followed by a fully connected layer to output the final score. As suggested by Odena et al. [2016], we use the nearest-neighbor interpolation layers as the first two layers in our generator, instead of deconvolutional ones, and in the discriminator networks, the kernel size is divisible by the corresponding stride.

### 4.1 Data Generation and Training

We use a randomized smoke simulation setup to generate the desired number of training samples. For this we employ a standard fluids solve [Stam 1999] with MacCormack advection and MIC-preconditioned CG solver. We typically generate around 20 simulations, with 120 frames of output per simulation. For each of these, we randomly initialize a certain number of smoke inflow regions, another set of velocity inflows, and a randomized buoyancy force. As inputs x, we use a down-sampled version of the simulation data sets, typically by a factor of 4, while the full resolution data is used as ground truth y. Note that this setup is inherently multi-modal: for a single low resolution configuration, an infinitely large number of correct high resolution exists. We do not explicitly sample the high resolution solution space, but the down-sampling in conjunction with data augmentation lead to ambiguous low- and high-resolution pairs of input data. To prevent a large number of primarily empty samples, we discard inputs with average smoke density of less than 0.02.

We use the same modalities for all training runs: we employ the commonly used ADAM optimizer (parameterized with β = 0.5) with an initial learning rate of 2·10−4 that decays to 1/20th for second half of the training iterations. All parameters were determined experimentally. The number of training iterations is typically on the order of 10k. We use 20% of the data for testing and the remaining 80% for training. Our networks did not require any additional regularization such as dropout or weight decay. Due to the typically limited amount of GPU memory, especially for 3D data sets, we perform multiple training steps for each of the components.

While the coupled non-linear optimization can yield different results even for runs with the same parameters due to the non-deterministic nature of parallelized operations, we found the results to be stable in terms of quality. In particular, we did not find it necessary to change the weights of the different discriminator loss terms. For training and running the trained networks, we use Nvidia GeForce GTX 1080 Ti GPUs (each with 11GB Ram) and Intel Core i7-6850K CPUs, while we used the tensorflow and mantaflow software frameworks for deep learning and fluid simulation implementations, respectively.

### 4.2 Input Fields

On first sight, it might seem redundant and unnecessary to input flow velocity v and vorticity w in addition to the density ρ. After all, we are only interested in the final output density, and many works on GANs exist, which demonstrate that detailed images can be learned purely based on image content.

However, over the course of numerous training runs, we noticed that giving the networks additional information about the underlying physics significantly improves convergence and quality of the inferred results. From left to right in Fig. 7, networks receive (ρ), (ρ, v), and (ρ, v, w). Note that these fields are only given to the generator, while the discriminator always only receives (ρ) as input. The version with only density passed to the generator, G(ρ), fails to reconstruct smooth and detailed outputs. Even after 40000 iterations, the results exhibit strong grid artifacts and lack detailed structures. In contrast, both versions with additional inputs start to yield higher quality outputs earlier during training. While adding v is crucial, the addition of w only yields subtle improvements, which is why we will use (ρ, v) to generate our final results below.

We believe that the insight that auxiliary fields help improving training and inference quality is a surprising and important one. The networks do not get any explicit guidance on how to use the additional information. However, it clearly not only learns to use this information, but also benefits from having this supporting information about the underlying physics processes. While larger networks can potentially alleviate the quality problems of the density-only version, we believe it is highly preferable to instead construct and train smaller, physics-aware networks. This not only shortens training times and accelerates convergence, but also makes evaluating the trained model more efficient in the long run. The availability of physical inputs turned out to be a crucial addition in order to successfully realize high-dimensional GAN outputs for space-time data.

### 4.3 Augmenting Physical Data

Data augmentation turned out to be an important component of our pipeline due to the high dimensionality of our data sets and the large amount of memory they require. Without sufficient enough training data, the adversarial training yields undesirable results due to overfitting. While data augmentation is common practice for natural images, we describe several aspects below that play a role for physical data sets.

The augmentation process allows us to train networks having millions of weights with data sets that only contain a few hundred samples without overfitting. At the same time, we can ensure that the trained networks respect the invariants of the underlying physical problems, which is crucial for the complex space-time data sets of flow fields that we are considering. E.g., we know from theory that solutions obey Galilean invariance, and we can make sure our networks are aware of this property not by providing large data sets, but instead by generating data with different inertial frames on the fly while training.

In order to minimize the necessary size of the training set without deteriorating the result quality, we generate modified data sets at training time. We focus on spatial transformations, which take the form of x̃(p) = x(Ap), where p is a spatial position, and A denotes an 4×4 matrix. For applying augmentation, we distinguish three types of components of a data set:

- **passive**: these components can be transformed in a straight forward manner as described above. An example of passive components are the advected smoke fields ρ.
- **directional**: the content of these components needs to be transformed in conjunction with the augmentation. A good example is velocity, whose directions need to be adjusted for rotations and flips, i.e., ṽ(p) = A3×3 v(Ap), where A3×3 is the upper left 3×3 matrix of A.
- **derived**: finally, derived components would be invalid after applying augmentation, and thus need to be re-computed. A good example are physical quantities such as vorticity, which contain mixed derivatives that cannot be easily transformed into a new frame of reference. However, these quantities typically can be calculated anew from other fields after augmentation.

For matrix A, we consider affine transformation matrices that contain combinations of randomized translations, uniform scaling, reflections, and rotations. Here, only those transformations are allowed that do not violate the physical model for the data set. While shearing and non-uniform scaling could easily be added, they violate the NS momentum equation and thus should not be used for flow data. We have used values in the range [0.85, 1.15] for scaling, and rotations by [−90, 90] degrees. We typically do not load derived components into memory for training, as they are re-computed after augmentation. Thus, they are computed on the fly for a training batch and discarded afterwards.

## 5 Results and Applications

### 5.1 3D Results

We have primarily used the 2D rising plume example in the previous sections to ensure the different variants can be compared easily. In Fig. 9, we demonstrate that these results directly extend to 3D. We apply our method to a three-dimensional plume with resolution 64³, which in this case was generated by down-sampling a 256³ simulation such that we can compare our result to this reference solution. For this input data, the 256³ output produced by our tempoGAN exhibits small scale features that are at least as detailed as the ground truth reference. The temporal coherence is especially important in this setting, which is best seen in the accompanying video.

We also apply our trained 3D model to two different inputs with higher resolutions. In both cases, we use a regular simulation augmented with additional turbulence to generate an interesting set of inputs for our method. A first scene with 150×100×100 is shown in Fig. 10, where we generate a 600×400×400 output with our method. The output closely resembles the input volumes, but exhibits a large number of fine details. Note that our networks were only trained with down-sampled inputs, but our models generalize well to regular simulation inputs without re-sampling. Our method also has no problems with obstacles in the flow, as shown in Fig. 11. This example has resolutions of 256×180×180 and 1024×720×720 for input and output volumes.

### 5.2 Fine Tuning Results

GANs have a reputation for being particularly hard to influence and control, and influencing the outcome of simulation results is an important topic for applications in computer graphics. In contrast to procedural methods, regular GAN models typically lack intuitive control knobs to influence the generated results. While we primarily rely on traditional guiding techniques to control the low-resolution input, our method offers different ways to adjust the details produced by our tempoGAN algorithm.

A first control knob for fine-tuning the results is to modify the data fields of the conditional inputs. As described in Sec. 4.2, our generator receives the velocity in addition to the density, and it internally builds tight relationships between the two. We can use these entangled inputs to control the features produced in the outputs. To achieve this, we modify the velocity components passed to the generator with various procedural functions. Fig. 12 shows the results of original input and several modified velocity examples and the resulting density configurations. We have also experimented with noise fields instead [Mirza and Osindero 2014], but found that the trained networks completely ignored these fields. Instead, the strongly correlated velocity fields naturally provide a much more meaningful input for our networks, and as a consequence provide means for influencing the results.

In addition, Fig. 13 demonstrates that we can effectively suppress the generation of small scale details by setting all velocities to zero. Thus, the network learns a correlation between velocity magnitudes and amount of features. This is another indicator that the network learns to extract meaningful relationships from the data, as we expect turbulence and small-scale details to primarily form in regions with large velocities. Three-dimensional data can similarly be controlled, as illustrated in Fig. 14.

In Sec. 3.2, we discussed the influence of the λf parameter for small scale features. For situations where we might not have additional channels such as the velocity above, we can use λf to globally let the network generate different features. However, as this only provides a uniform change that is encoded in the trained network, the resulting differences are more subtle than those from the velocity modifications above.

### 5.3 Additional Variants

In order to verify that our network can not only work with two- or three-dimensional data from a Navier-Stokes solver, we generated a more synthetic data set by applying strong wavelet turbulence to a 4× up-sampled input flow. We then trained our network with down-sampled inputs, i.e., giving it the task to learn the output of the wavelet turbulence algorithm. Note that a key difference here is that wavelet turbulence normally requires a full high-resolution advection over time, while our method infers high-resolution data sets purely based on low-resolution data from a single frame.

Our network successfully learns to generate structures similar to the wavelet turbulence outputs, shown in Fig. 17. However, this data set turned out to be more difficult to learn than the original fluid simulation inputs. The training runs required two times more training data than the regular simulation runs, and we used a feature loss of λ1,...,4_f = 10−5. We assume that these more difficult training conditions are caused by the more chaotic nature of the procedural turbulence, and the less reasonable correlations between density and velocity inputs.

We additionally were curious how well our network works when it is applied to a generated output, i.e., a recursive application. The result can be found in Fig. 18, where we applied our network to its own output for an additional 2× upsampling. Thus, in total this led to an 8× increase of resolution. While the output is plausible, and clearly contains even more fine features such as thin sheets, there is a tendency to amplify features generated during the first application.

### 5.4 Training Progress

With the training settings given in Appendix B, our training runs typically converged to stable solutions of around 1/2 for the discriminator outputs after sigmoid activation. While this by itself does not guarantee that a desirable solution was found, it at least indicates convergence towards one of the available local minima.

However, it is interesting how the discriminator loss changes in the presence of the temporal discriminator. Fig. 19 shows several graphs of discriminator losses over the course of a full training run. A large value means the discriminator does "worse", i.e., it has more difficulty distinguishing real samples from the generated ones. In Fig. 19a) it is visible that the spatial discriminator loss decreases when the temporal discriminator is introduced. Our interpretation of the lower loss for the spatial discriminator network is that the existence of a temporal discriminator in the optimization prevents the generator from using the part of the solution space with detailed, but flickering outputs. Hence, the generator is driven to find a solution from the temporally coherent ones, and as a consequence has a harder time, which in turn makes the job easier for the spatial discriminator. Conversely, the existence of a spatial discriminator does not noticeably influence the temporal discriminator. This is also intuitive, as the spatial discriminator does not influence temporal changes. We found that a generator trained only with Dt typically produces fewer details than a generator trained with both. In conjunction, our tests indicate that the two discriminators successfully influence different aspects of the solution space, as intended. Lastly, Fig. 19c) shows that activating the negative feature loss from Sec. 3.2 makes the task for the generator slightly harder, resulting in a lowered spatial discriminator loss.

### 5.5 Performance

Training our two- and three-dimensional models is relatively expensive. Our full 2D runs typically take around 14 hours to complete (1 GPU), while the 3D runs took ca. 9 days using two GPUs. However, in practice, the state of the model after a quarter of this time is already indicative of the final performance. The remainder of the time is typically spent fine-tuning the network.

When using our trained network to generate high-resolution outputs in 3D, the limited memory of current GPUs poses a constraint on the volumes that can be processed at once, as the intermediate layers with their feature maps can take up significant amounts of memory. However, this does not pose a problem for generating larger final volumes, as we can subdivide the input volumes, and process them piece by piece. We generate tiles with a size of 136³ on one GPU, with a corresponding input of size 34³. Our 8 convolutional layers with a receptive field of 16 cells mean that up to four cells of an input could be influenced by a boundary. In practice, we found 3 input cells to be enough in terms of overlap. Generating a single 136³ output took ca. 2.2 seconds on average. Thus, generating a 256³ volume from an 64³ input took 17.9s on average. Comparing the performance of our model with high resolution simulations is inherently difficult, due to the substantially different implementations and hardware platforms (CPU vs. GPU). However, for the example of Fig. 10 we estimate that fluid simulation at the full resolution would take ca. 31.5 minutes per frame of animation on average, while the evaluation of all volume tiles with our evaluation pipeline took ca. 3.9 minutes.

The cost for the trained model scales linearly with the number of cells in the volume, and in contrast to all previous methods for increasing the resolution of flow simulations, our method does not require any additional tracking information. It is also fully independent for all frames. Thus, our method could ideally be applied on the fly before rendering a volume, after which the high resolution data could be discarded.

### 5.6 Limitations and Discussion

One limitation of our approach is that the network encodes a fixed resolution difference for the generated details. While the initial up-sampling layers can be stripped, and the network could thus be applied to inputs of any size, it will be interesting to explore different up-sampling factors beyond the factor of four which we have used throughout. With our current implementation, our method can also be slower than, e.g., calculating the advection for a high resolution grid. However, a high-res advection would typically not lead to different dynamics than those contained in the input flow, and require a sequential solve for the whole animation sequence. Our networks have so far also focused on buoyant smoke clouds. While obstacle interactions worked in our tests, we assume that networks trained for larger data sets and with other types of interactions could yield even better results.

Our three-dimensional networks needed a long time to train, circa nine days for our final model. Luckily, this is a one-time cost, and the network can be flexibly reused afterwards. However, if the synthesized small-scale features need to be fine-tuned, which we luckily did not find necessary for our work, the long runtimes could make this a difficult process. The feature loss weights clearly also are data dependent, e.g., we used different settings for simulation and wavelet turbulence data.

## 6 Conclusions

We have realized a first conditional GAN approach for four-dimensional data sets, and we have demonstrated that it is possible to train generators that preserve temporal coherence using our novel time discriminator. The network architecture of this temporal discriminator, which ensures that the generator receives gradient information even for complex transport processes, makes it possible to robustly train networks for temporal evolutions. We have shown that this discriminator improves the generation of stable details as well as the learning process itself. At the same time, our fully convolutional networks can be applied to inputs of arbitrary size, and our approach provides basic means for art direction of the generated outputs. We also found it very promising to see that our CNNs are able to benefit from coherent, physical information even in complex 3D settings, which led to reduced network sizes.

Overall, we believe that our contributions yield a robust and very general method for generative models of physics problems, and for super-resolution flows in particular. It will be highly interesting as future work to apply our tempoGAN to other physical problem settings, or even to non-physical data such as video streams.

## Acknowledgments

This work was funded by the ERC Starting Grant realFlow (StG-2015-637014). We would like to thank Wei He for helping with making the videos, and all members of the graphics labs of TUM, IST Austria and ETH Zurich for the thorough discussions.
