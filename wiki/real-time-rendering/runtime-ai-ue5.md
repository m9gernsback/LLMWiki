# Runtime AI in Unreal Engine 5

> Sources: 砥才人, 2026-02-08
> Raw: [../../raw/real-time-rendering/2026-02-08-ue-ai-tech-stack-survey-2026.md](../../raw/real-time-rendering/2026-02-08-ue-ai-tech-stack-survey-2026.md)

## Overview

Runtime AI in UE5 covers the real-time perception, decision-making, and embodied intelligence systems that run during gameplay. The key distinction is between development-time AI (cloud models like GPT-5.3/Claude 4.6 with 300-500ms latency) and runtime AI (local models under 50ms, necessary for maintaining 60 FPS). UE5 provides a comprehensive framework including StateTree, Mass Entity, Behavior Trees, AISense, and Smart Objects.

## Runtime vs. Development AI

| Factor | Cloud Models (GPT-5.3/Claude 4.6) | Local Models (Llama 4/DeepSeek) |
|--------|-----------------------------------|--------------------------------|
| Latency | 300-500ms | < 50ms |
| Frame impact | Breaks 60 FPS experience | No impact |
| Cost | $5-25/M tokens | $0-0.5/M tokens |
| 10K players × 5 calls/min | Unsustainable | Manageable |
| Offline capability | No | Yes |
| Behavioral determinism | Load-dependent | Predictable |

## Runtime Model Selection (Feb 2026)

| Model | Parameters | Local | Latency | Cost | Recommendation |
|-------|-----------|-------|---------|------|---------------|
| DeepSeek V3.2 | 671B/37B active | Yes | 50-100ms | $0.28/M | Highest |
| Llama 4 Scout | 109B/17B active | Yes | 50-100ms | Free | Highest |
| Mistral Large 3 | Unknown | Yes | 50-100ms | $0.5/M | High |

DeepSeek V3.2 advantages: DSA (DeepSeek Sparse Attention) architecture, ~10× cheaper than GPT-5, INT4/FP8 quantization-friendly.

## StateTree + Mass Entity

StateTree is Epic's high-performance hierarchical state machine designed for Mass Entity — the system enabling tens of thousands of AI entities on screen simultaneously.

Key advantages:
- **Data locality**: StateTree's data layout is extremely CPU cache-friendly
- **Hybrid architecture**: Combines behavior tree flexibility with state machine clarity
- **Use cases**: Open-world crowds, traffic flows, large-scale battlefield units

## Intelligent Intent: Semantic Routing

Intelligent Intent maps natural language commands (e.g., "search the red house") to executable behavior sequences through semantic routing:

```
Natural Language → Lightweight Embedding Model → Semantic Matching → Intent Classification → StateTree/BehaviorTree Action
```

## UE5 AI Framework Comparison

| Framework | Layer | Best For | Recommendation |
|-----------|-------|----------|---------------|
| StateTree | Decision | Mass Entity (large-scale AI) | Highest |
| BehaviorTree | Decision | Complex behavior logic, task-based AI | High |
| AISense | Perception | Vision/hearing/smell/damage perception | Medium |
| Smart Objects | Interaction | Scene object intelligent interaction | High |

Core components:

| Function | UE5 Class | Typical Use |
|----------|-----------|------------|
| State machine | UStateTreeComponent | AI behavior state switching |
| Behavior tree | UBehaviorTreeComponent | Complex logic orchestration |
| Vision perception | UAISense_Sight | NPC vision detection |
| Hearing perception | UAISense_Hearing | Footstep/gunshot detection |
| Scene interaction | USmartObjectSubsystem | Door/chair/machine interaction |

## Embodied AI

Embodied AI emphasizes agents that perceive and interact with the physical environment — not just a "brain" but a "body."

**Case Study: Arc Raiders (Embark Studios)**
- Physical learning: AI agents learn to walk and fight autonomously in Unreal Engine
- Goal-oriented: Self-correcting behavior capability
- RL-driven: Real-time joint torque computation via reinforcement learning

**Cervo**: Embark's open-source Rust RL inference library, integrated with UE5 via FFI.

## Neural Navigation

| Technology | Characteristics | Use Case |
|------------|----------------|---------|
| Traditional NavMesh | Offline baked, struggles with dynamic destruction | Static scenes |
| Neural NavMesh | ML model real-time terrain traversability assessment | Dynamic destruction scenes |
| Auto-NavLinks | AI auto-identifies jump points, climb points | Complex terrain |

## See Also

- [NNE (Neural Network Engine)](nne-neural-network-engine.md)
- [Neural Animation & Physics](neural-animation-physics-ue5.md)
- [AI Development Tools for UE5](../llm-serving/ai-dev-tools-ue5.md)
