# TWIST2 Policy Training Suggestion

## Recommendation

The best first version is a **hierarchical policy**:

1. Keep the released low-level controller fixed.
2. Train a high-level policy on teleop episodes to predict the next whole-body target for that controller.
3. Use controller-side data as an auxiliary signal, not as the primary control output.

This is a better fit than trying to learn torques or joint-level low-level actions end to end from scratch because:

- the repo already has a strong low-level controller
- teleop demonstrations naturally define high-level intent
- controller data helps stabilize training and align the learned policy with what the deployed stack actually executes

## What to learn

### Primary target

Train a policy that predicts:

- future whole-body mimic target
- hand action
- neck action
- optional base velocity command

In TWIST2 terms, the cleanest target is the **future whole-body command stream** that the low-level policy can track.

## Inputs from recorded episodes

From `server_data_record.py`, each recorded step can include:

- `rgb`
- `state_body`
- `state_hand_left`
- `state_hand_right`
- `state_neck`
- `action_body`
- `action_hand_left`
- `action_hand_right`
- `action_neck`
- `t_img`
- `t_state`
- `t_action`

These are enough to build a training dataset for visuomotor imitation.

## Proposed training pipeline

### Stage 0: dataset normalization

Convert raw episodes into aligned training tuples:

- observations:
  - image frames
  - proprio state
  - previous action history
- targets:
  - next action
  - short action horizon
  - optional future state summary

Important preprocessing:

- align image and action timestamps
- resample all modalities to a single frequency
- drop invalid frames
- normalize joint spaces and hand/neck channels separately
- split episodes into fixed windows

### Stage 1: state-only behavior cloning

Before adding vision, train a small policy on:

- proprio history
- previous actions

to predict:

- `action_body`
- `action_hand_*`
- `action_neck`

Why:

- this verifies the dataset and supervision path
- it gives us a non-visual baseline
- it exposes label/latency issues early

### Stage 2: vision-conditioned behavior cloning

Add RGB input and train a policy on:

- stacked RGB frames
- proprio history
- previous actions

to predict a short horizon of future commands.

Recommended output parameterization:

- 8 to 16 future action steps
- predict deltas relative to current pose where helpful
- separate output heads for body, hands, and neck

This should be the main first-pass policy.

### Stage 3: controller-aware distillation

Use controller data to make the learned policy easier to deploy with the frozen low-level stack.

Two good options:

1. Predict high-level whole-body targets and let the low-level controller execute them.
2. Add an auxiliary loss to match the executed controller-side body action and resulting next state.

This lets teleop data teach intent while controller data teaches feasibility.

### Stage 4: closed-loop fine-tuning

After offline training works:

- run the policy in sim
- collect rollout errors
- optionally use DAgger-style relabeling or filtered replay

I would not start with offline RL. Start with imitation first.

## Model suggestion

Start simple:

- image encoder: small ResNet or ViT backbone
- proprio encoder: MLP
- temporal model: 1D transformer or GRU
- decoder heads:
  - body action head
  - left hand head
  - right hand head
  - neck head

If we want something diffusion-like later, add that only after the supervised baseline works.

## Concrete target choices

### Option A: imitate recorded robot actions

Targets:

- `action_body`
- `action_hand_left`
- `action_hand_right`
- `action_neck`

Pros:

- directly available in the current recorder
- simplest pipeline

Cons:

- may bake in low-level execution artifacts

### Option B: imitate future tracked state

Targets:

- future `state_body`
- future hand state
- future neck state

Pros:

- more stable semantics
- more directly represents desired motion

Cons:

- requires turning predicted future state into control commands

### Option C: hybrid target

Targets:

- action imitation loss
- next-state prediction loss
- optional velocity-command loss

This is my recommendation.

## My recommendation in one line

Train a **vision-conditioned, horizon-predicting imitation policy** that outputs whole-body plus hand plus neck commands, while keeping the released low-level controller frozen.

## Minimum viable version

The first version should:

1. load recorded episodes
2. create fixed-length windows
3. train a state-only baseline
4. train a vision-conditioned BC model
5. export predictions in the same action structure used by TWIST2 deployment

## What not to do first

- do not learn torques directly
- do not replace the released low-level controller immediately
- do not start with diffusion unless we need multimodal futures later
- do not start with offline RL before imitation works

## Success criteria

Offline:

- low prediction error on held-out episodes
- accurate hand open/close timing
- smooth neck predictions
- stable short-horizon rollout consistency

Closed-loop:

- policy can drive the low-level controller in sim
- tracked motion remains stable for several seconds
- manipulation subskills are preserved better than a state-only baseline
