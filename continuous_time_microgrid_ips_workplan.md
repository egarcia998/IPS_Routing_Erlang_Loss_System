# Continuous-Time IPS-RL Case Study for Energy Systems

## Working Title

Interacting-particle natural policy gradient for risk-aware control of a
stochastic EV-charging microgrid in continuous time.

## Why this case study

This is a good setting beyond queueing because it keeps the features that make
IPS-style resampling attractive:

- the system is naturally simulable in continuous time
- rare but important events matter: feeder overload, unmet charging demand,
  emergency battery depletion
- there is a clear control policy
- many parallel copies can be run under the same policy
- cloning high-value or near-critical particles has an intuitive meaning:
  concentrate learning effort on stressed operating regimes

It is also much easier to explain than a full power-grid dispatch problem. A
microgrid with EV charging, local battery storage, and stochastic arrivals is
rich enough to be interesting but still compact enough for a notebook.

## Proposed case study

### System

A single charging depot or parking hub is connected to:

- a grid feeder with finite import capacity `G_max`
- a local battery with state of charge `b(t) in [0, B_max]`
- stochastic EV arrivals and departures
- time-varying renewable generation `r(t)`

Each EV arrives with:

- an energy demand `e_j`
- a deadline or parking duration `d_j`
- a maximum charging rate `c_j^max`

The controller decides how to allocate charging power across active EVs and how
much battery power to charge or discharge.

### Continuous-time dynamics

This should be event-driven rather than discretized at fixed time steps.

Events:

- EV arrival
- EV departure
- renewable-regime change
- optional price-regime change

Between events, charging decisions are held constant over a short control
horizon or updated whenever the event clock jumps.

State components:

- active EV set with residual demands and remaining times
- battery charge `b`
- renewable mode `z_r`
- optional electricity-price mode `z_p`

Continuous-time battery evolution between events:

`db/dt = eta_c u_c(t) - u_d(t) / eta_d`

subject to:

- `0 <= b(t) <= B_max`
- `0 <= u_c(t) <= U_c^max`
- `0 <= u_d(t) <= U_d^max`

Power balance:

`sum_j a_j(t) + u_c(t) - u_d(t) <= G_max + r(t)`

where `a_j(t)` is the charging power assigned to EV `j`.

### Stochastic primitives

Use simple, explainable primitives first:

- EV arrivals: Poisson process with rate `lambda(t)` or piecewise-constant rate
- parking durations: exponential or lognormal
- energy demands: truncated gamma or lognormal
- renewable mode: finite-state continuous-time Markov chain
- optional price mode: finite-state continuous-time Markov chain

This gives a controlled continuous-time jump process with piecewise-deterministic
battery dynamics.

## RL formulation

### Objective

Minimize a long-run average cost or finite-horizon expected cost combining:

- unmet energy at EV departure
- overload penalty
- battery depletion penalty
- electricity procurement cost
- optional switching or battery-cycling penalty

A clean first objective is:

`J(pi) = E_pi[ integral ( c_overload + c_unserved + c_energy + c_battery ) dt ]`

where:

- overload cost is very large
- unserved energy is the main service-quality term
- energy import cost is moderate
- battery regularization is small

### Why IPS is interesting here

Vanilla policy gradient will spend most of its time in ordinary regimes and only
rarely visit the stress states that dominate the cost:

- many EVs simultaneously active
- low battery
- low renewable output
- a burst of arrivals near capacity

An interacting particle system can periodically replicate particles that enter
these informative regimes, improving the gradient signal for rare but costly
events.

## Recommended control parameterization

Keep the first version small and symmetric.

### Action parameterization

At each event time, the policy outputs:

- a battery command `u_b` in `[-U_d^max, U_c^max]`
- a charging allocation rule over active EVs

To avoid a huge action space, use a structured policy:

1. Priority score for each active EV:

`s_j = theta_1 * urgency_j + theta_2 * residual_j + theta_3 * slack_j`

2. Convert scores to weights via softmax.

3. Allocate available charging power proportionally to weights, truncated by
   each EV's `c_j^max`.

4. Battery command comes from another low-dimensional policy head based on:

- current battery state
- total residual demand
- number of active EVs
- renewable mode

This gives a compact differentiable policy and keeps the project manageable.

### Observation features

Use aggregate features first:

- number of active EVs
- total residual demand
- minimum slack-to-deadline
- battery state of charge
- renewable mode one-hot
- optional price mode one-hot

This is enough for a strong proof of concept before moving to permutation-aware
architectures.

## Interacting-particle mechanism

### Particle interpretation

Each particle is one simulated copy of the same controlled microgrid under the
same policy parameters.

Particles evolve independently between interaction times.

At interaction times, one particle may be replaced by another particle's state.

### Interaction schedule

Use one of these:

- every fixed number of arrival events
- every fixed amount of simulated time
- every policy update

For the first prototype, interaction-at-update is the cleanest.

### Candidate potentials

Good potentials should identify informative stressed states.

#### P1: raw stress potential

`V_1(x) = alpha_1 n_active + alpha_2 residual_total + alpha_3 1{b <= b_crit}`

#### P2: normalized convex stress potential

`V_2(x) = (n_active / N_ref)^gamma + (residual_total / E_ref)^gamma + ((B_max - b) / B_max)^gamma`

with `gamma > 1`.

#### P3: near-violation potential

`V_3(x) = max(0, load_ratio - tau)^gamma + max(0, urgency_mass - u_0)^gamma`

This one targets particles near feeder overload or mass deadline violation.

### Resampling rule

At each interaction:

- compute potentials across particles
- select a low-potential particle for death
- select a high-potential particle for cloning
- copy the full environment state
- keep shared policy parameters global

This is the closest analogue to the queueing notebook.

## Baseline methods

To make the case study convincing, compare against:

1. REINFORCE
2. Natural policy gradient without interaction
3. Batch NPG
4. IPS-NPG with raw stress potential
5. IPS-NPG with convex normalized stress potential

If time permits:

6. heuristic earliest-deadline-first charging with battery threshold rule

That heuristic baseline is useful because it is interpretable to energy-systems
readers.

## Suggested experiment ladder

### Phase 1: minimal proof of concept

Use:

- one feeder
- one battery
- homogeneous EVs
- constant arrival rate
- two renewable modes: low/high

Goal:

- show IPS helps learn under overload-risk and deadline-pressure

### Phase 2: moderate realism

Add:

- heterogeneous EV demands
- nonstationary arrival-rate profile
- three renewable modes
- time-varying grid price

Goal:

- test robustness and policy quality under richer stochasticity

### Phase 3: stress-test regime

Push the system close to criticality:

- high arrival bursts
- tight feeder capacity
- small battery
- volatile renewable output

Goal:

- examine whether IPS gains grow when rare-event structure becomes dominant

## Experimental design

### Core hypotheses

H1. IPS-NPG reduces gradient variance relative to non-interacting NPG in
stress-dominated regimes.

H2. Convex stress potentials outperform raw occupancy-like potentials when rare
constraint-violation states drive the cost.

H3. IPS gains are modest in easy regimes but substantial near critical loading.

### System sizes

Use two scales, as in the queueing notebook:

#### Small system

- feeder can comfortably handle average load
- EV population small
- battery moderate

Purpose:

- visualization
- debugging
- policy-trajectory plots

#### Large system

- more simultaneous EVs
- tighter capacity margin
- more volatile renewables

Purpose:

- hard estimation regime
- show scaling behavior

### Evaluation metrics

Primary:

- average total cost
- unmet energy per EV
- overload time fraction
- overload-event count

Secondary:

- battery depletion frequency
- energy-import cost
- policy-gradient norm variance
- time-to-reach target performance

### Learning diagnostics

Track:

- rolling cost
- rolling overload frequency
- policy parameter evolution
- distribution of particle potentials
- number of cloning events

These are the direct analogue of your blocking-probability and policy-history
plots.

### Ablations

You should include:

1. no interaction vs interaction
2. raw stress potential vs normalized convex potential
3. different particle counts
4. different interaction frequencies
5. different stress exponents `gamma`
6. with and without analytical baseline approximations if available

### Statistical protocol

- at least 10 random seeds for the small system
- at least 5 random seeds for the large system
- fixed train budget across methods
- separate evaluation seeds from training seeds
- report means and standard deviations

## Recommended first notebook structure

1. Problem description and continuous-time model
2. Event-driven simulator
3. Policy parameterization
4. Plain policy-gradient baseline
5. Batch NPG baseline
6. IPS-NPG with two potentials
7. Small-system experiments
8. Large-system experiments
9. Ablation study
10. Discussion and failure modes

## Concrete first parameter set

This is a good first prototype.

### Small system

- feeder limit `G_max = 8`
- battery capacity `B_max = 10`
- battery charge/discharge limit `U_c^max = U_d^max = 3`
- EV arrival rate `lambda = 0.8`
- EV max charge rate `c_j^max = 2`
- demand distribution mean around `3`
- parking duration mean around `4`
- renewable mode low/high with values `0.5` and `2.0`

This should create occasional congestion without making the system trivial or
catastrophic.

### Large system

- feeder limit `G_max = 20`
- battery capacity `B_max = 20`
- battery charge/discharge limit `5`
- EV arrival rate `lambda = 2.5`
- more heterogeneous EV demands
- renewable low/high/high-variance regime

Tune these so the heuristic policy is visibly imperfect and overload risk is
non-negligible.

## What makes this a strong paper example

This case study is good if you want to argue that interacting-particle RL is
useful beyond queues, because:

- it is still continuous-time and event-driven
- it has real operational meaning
- rare events matter economically
- cloning stressed particles is intuitive and not artificial
- energy readers will understand why variance reduction matters

## Risks and design cautions

### Main modeling risk

If the system is too simple, IPS may not help much.

### Main algorithmic risk

If the potential is too aggressive, the particle population may collapse around
extreme states and produce biased or unstable learning.

### Main experimental risk

If overload is too common rather than rare, the story becomes less about rare
event learning and more about plain bad control.

So the sweet spot is a near-critical regime:

- normal operation most of the time
- occasional but important stress episodes

## Recommendation

If we want one case study to actually build, I would choose:

continuous-time EV charging with local battery and stochastic renewable supply

over broader grid dispatch, because it is:

- easier to simulate cleanly
- easier to explain
- still rich enough to justify IPS
- structurally close to your current queueing setup

## Natural next implementation step

Build a first notebook with:

1. event-driven simulator for the EV microgrid
2. one heuristic baseline
3. Batch NPG
4. IPS-NPG with two stress potentials
5. small and large systems exactly as in the queueing notebook

That would give you a clean second document in the same project style.

## Second proposal: small-scale transmission grid control

If the real goal is to test IPS-style methods on a genuinely complex dynamical
system rather than an operational queue analogue, then a better second case
study is a small stochastic power network with line constraints, contingencies,
and continuous-time controlled injections.

This is closer to a "proper grid" setting while still being compact enough for a
research prototype.

### Recommended case study

A 5-bus or 9-bus transmission-style network with:

- stochastic load fluctuations at several buses
- one renewable generator with regime switching
- one storage device
- one controllable flexible demand resource
- thermal line limits
- occasional line-fault or component-outage events

The controller acts continuously in event time by adjusting:

- generator dispatch within ramp limits
- storage charge/discharge
- demand response or curtailment
- optional load shedding in emergency conditions

This gives a continuous-time stochastic control problem on a network, not just a
single-resource scheduling problem.

### Why this is a good "complex systems" example

It introduces exactly the things that make grid control feel structurally more
serious:

- network coupling through power-flow constraints
- local disturbances with nonlocal effects
- rare but important overload cascades
- continuous-time exogenous shocks
- partially competing objectives: service quality, cost, safety

It is still manageable because the network is tiny.

## Continuous-time model for the small grid

### State

Use a reduced physical state:

- bus demands `d_i(t)`
- renewable output `r(t)`
- generator outputs `g_i(t)`
- storage state of charge `b(t)`
- line status indicators `ell_m(t) in {0,1}`
- optional frequency-deviation surrogate `f(t)`

### Exogenous dynamics

Demand:

- each load bus follows a finite-state or mean-reverting jump process

Renewables:

- one or two renewable sources follow a continuous-time Markov weather regime

Contingencies:

- line-trip or generator-outage events occur as rare Poisson shocks

Repairs:

- failed components return after exponential repair times

### Control variables

At control times or event times, the policy outputs:

- redispatch increments for controllable generators
- battery charge/discharge rate
- demand-response activation level
- emergency shedding amount if constraints are at risk

### Network physics

For a first prototype, use DC power flow rather than full AC.

This is the right compromise:

- it preserves network structure
- it gives line flows and congestion propagation
- it is much easier to simulate and differentiate around

At each event epoch, solve the DC balance equations:

`p_inj(t) = B_theta * theta(t)`

and compute line flows:

`f_line(t) = H * theta(t)`

subject to thermal constraints:

`|f_line,m(t)| <= F_m^max`

If a line exceeds its limit:

- either incur a large instantaneous penalty
- or trigger a probabilistic failure rate increase

The second option is more interesting for rare-event learning because overload
can lead to future cascade-like behavior.

## RL objective

A sensible cost functional is:

`J(pi) = E_pi[ integral ( c_gen + c_curtail + c_shed + c_overload + c_outage ) dt ]`

where:

- `c_gen` is generation and control effort cost
- `c_curtail` penalizes renewable curtailment
- `c_shed` heavily penalizes load shedding
- `c_overload` heavily penalizes line overload exposure
- `c_outage` penalizes component failures and degraded topology

The main scientific interest is not economic optimality alone. It is whether
interacting particles help learn in the presence of rare network stress events.

## Why IPS should matter here

In an easy regime, most particles will stay near nominal operation and provide
weak learning signal about resilience.

But the important states are exactly the rare stressed ones:

- high demand plus low renewables
- storage nearly empty
- one line already out
- power rerouted close to thermal limits
- load spikes at a vulnerable location

These are the states where good control matters most, and where resampling could
focus the training budget.

This is much closer to the classical motivation behind rare-event particle
methods.

## Interacting-particle design for the grid case

Each particle is one simulated grid trajectory under the same shared policy.

Particles evolve independently except at interaction times.

At interaction times:

- low-information particles may be killed
- high-stress or high-value particles may be cloned

### Good potentials for the grid case

#### G1: line-stress potential

`V_G1(x) = sum_m (|f_m| / F_m^max)^gamma`

This favors particles near congestion.

#### G2: resilience-risk potential

`V_G2(x) = alpha_1 sum_m (|f_m| / F_m^max)^gamma + alpha_2 1{b <= b_crit} + alpha_3 n_outages`

This captures congestion plus depleted storage plus contingency exposure.

#### G3: near-cascade potential

`V_G3(x) = sum_m max(0, |f_m| / F_m^max - tau)^gamma + alpha * unserved_risk`

This focuses sharply on states near catastrophic transitions.

The convex version should be especially interesting, because it mirrors the role
of the normalized convex potential in your queueing study.

## Suggested small-grid benchmark

The cleanest candidate is:

- 5 buses
- 2 controllable generators
- 1 renewable injection
- 1 battery resource
- 3 load buses
- 6 to 7 transmission lines

This is enough to create nontrivial rerouting and congestion effects.

### Example topology

Bus 1:

- slack or main controllable generator

Bus 2:

- renewable source

Bus 3:

- storage

Bus 4 and Bus 5:

- stochastic loads

One additional controllable generator can sit at Bus 4 or Bus 5 to create a
genuine redispatch problem.

## Experiment ladder for the grid case

### Phase A: nominal stochastic dispatch

No outages yet.

Only:

- fluctuating demands
- renewable switching
- storage balancing
- line congestion risk

Goal:

- show that IPS can speed learning under congestion-sensitive cost

### Phase B: N-1 style disturbances

Introduce rare single-line or single-generator outages.

Goal:

- test whether IPS better captures resilience-critical trajectories

### Phase C: near-cascade regime

Tune the network close to critical loading:

- tighter line limits
- higher load volatility
- weaker reserve margin
- smaller storage

Goal:

- see whether particle interaction helps most when failure is rare but severe

## Baselines for the grid case

Compare:

1. heuristic DC redispatch policy
2. REINFORCE
3. Batch NPG
4. IPS-NPG with congestion potential
5. IPS-NPG with congestion-plus-contingency potential

If feasible:

6. model-predictive control with a simplified forecast model

That last baseline would be very strong, but it is optional for a first paper
example because implementation cost is much higher.

## Metrics for the grid case

Primary:

- total operating cost
- expected unmet demand
- line-overload exposure
- overload-event count
- outage count or cascade surrogate count

Secondary:

- curtailment of renewables
- battery depletion events
- average dispatch variability
- variance of policy-gradient estimates

## What this case study would test scientifically

This example would let you ask stronger questions than the microgrid example:

- does IPS help not just with service blocking, but with networked rare-event
  control?
- does convex resampling potential identify pre-contingency stress states in a
  useful way?
- do interacting particles help most when the topology itself makes failure
  propagation nonlocal?

That is a much more "complex systems" story.

## Recommendation on sequence

If the goal is a publishable research program rather than a single demo, the
best sequence is:

1. EV-charging microgrid first
2. small transmission-grid benchmark second

The microgrid gives you a controlled, easier environment where the methodology
can be debugged and explained cleanly.

The transmission-grid example then becomes the stronger validation case for
complex-system behavior.

## Final view

So yes, I do think there is a good "proper grid" example here.

If I had to choose one compact networked benchmark for IPS-style continuous-time
RL beyond queueing, I would use:

a stochastic small transmission grid with DC flow constraints, storage, renewables,
and rare line-outage events

because it keeps the simulation tractable while making the system genuinely
coupled, stressed, and complex.
