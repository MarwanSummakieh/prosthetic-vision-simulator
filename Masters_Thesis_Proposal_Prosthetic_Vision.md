# Master's Thesis Proposal

## Title

**Real-Time Depth-Based Walkable-Space Encoding for Simulated Prosthetic
Vision in Indoor Navigation**

## Vision

This project investigates whether real-time depth sensing (RGB-D/LiDAR)
combined with Human-Centered AI can improve navigation for blind users
by transforming complex spatial information into a simplified
phosphene-based representation.

Rather than attempting to recreate natural vision, the system will
prioritize navigation-relevant information such as free space, nearby
obstacles, and hazards.

------------------------------------------------------------------------

## Research Question

**Can real-time depth-based walkable-space simplification improve the
usability, safety, and cognitive workload of simulated prosthetic vision
during indoor navigation?**

### Sub-questions

-   Does scene simplification reduce collisions compared to raw
    depth-to-phosphene mapping?
-   What is the trade-off between AI complexity and real-time latency?
-   Does simplification reduce cognitive load?
-   Do users trust simplified feedback more than raw feedback?
-   Can the system operate fast enough for real-time walking assistance?

------------------------------------------------------------------------

# Objectives

## Technical Objectives

-   Build a real-time perception pipeline.
-   Capture live RGB-D/LiDAR data.
-   Detect walkable space and nearby obstacles.
-   Convert the scene into a low-resolution phosphene map.
-   Measure latency and frame rate.

## Human-Centered Objectives

Evaluate whether simplified representations improve:

-   Navigation performance
-   Safety
-   Cognitive workload
-   User confidence
-   Trust in AI assistance

------------------------------------------------------------------------

# Scope

Focus only on indoor walking assistance.

The system will communicate:

-   Walkable areas
-   Nearby obstacles
-   Dangerous regions
-   Directional guidance

The system will not attempt full object recognition or medical-grade
neural stimulation.

------------------------------------------------------------------------

# System Architecture

Sensor (RGB-D / LiDAR) ↓ Depth Processing ↓ Walkable-Space Detection ↓
Scene Simplification ↓ Phosphene Encoding ↓ Simulated Prosthetic Vision
↓ User Evaluation

------------------------------------------------------------------------

# Development Plan

## Phase 1 -- Literature Review

Study:

-   Simulated Prosthetic Vision
-   Cortical and Retinal Prostheses
-   Scene Simplification
-   RGB-D and LiDAR Navigation
-   Human-Centered AI
-   Cognitive Load
-   Trust in AI

Deliverable: - Research gap and system requirements.

------------------------------------------------------------------------

## Phase 2 -- Prototype

Develop:

-   Sensor interface
-   Live depth visualization
-   Raw phosphene renderer
-   Simplified phosphene renderer
-   Latency logging

Deliverable: - Functional prototype.

------------------------------------------------------------------------

## Phase 3 -- AI Model

Baseline:

-   Rule-based walkable-space detection

Advanced:

-   Lightweight segmentation model
-   Comparison with baseline

Deliverable: - Walkability prediction pipeline.

------------------------------------------------------------------------

## Phase 4 -- Human Study

Participants perform indoor navigation tasks using:

1.  Raw phosphene feedback
2.  Rule-based simplified feedback
3.  AI-generated simplified feedback

Metrics:

-   Completion time
-   Number of collisions
-   Wrong turns
-   Walking speed
-   NASA-TLX
-   SUS
-   Trust questionnaire
-   End-to-end latency

------------------------------------------------------------------------

# Datasets

Initial:

-   NYU Depth V2

Extended:

-   ScanNet
-   SUN RGB-D

Final validation:

-   Custom recordings using the selected depth sensor.

------------------------------------------------------------------------

# Expected Contributions

-   A real-time depth-to-phosphene pipeline.
-   A walkability-focused scene simplification strategy.
-   Evaluation of latency versus usability.
-   Human-centered analysis of trust and cognitive load.
-   Design recommendations for future assistive visual prosthesis
    systems.

------------------------------------------------------------------------

# Risks

-   Latency introduced by complex AI models.
-   Generalization from sighted participants to blind users.
-   Sensor limitations (lighting, reflective surfaces, stairs).
-   Ethical constraints around medical interpretation.

------------------------------------------------------------------------

# Success Criteria

The project will be considered successful if it demonstrates:

-   Stable real-time performance.
-   Improved navigation compared with raw phosphene mapping.
-   Reduced cognitive workload.
-   Positive usability and trust scores.
-   A reproducible, documented research pipeline.
