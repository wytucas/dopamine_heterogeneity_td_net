"""Classical Conditioning & Reversal Learning Environment.

Mimics the head-fixed olfactory classical conditioning paradigm from:
Amo et al. (2022), Nature Neuroscience:
- Pre-cue baseline: 0.5 s (t = -0.5 to 0.0 s)
- Odor cue: 1.0 s (t = 0.0 to 1.0 s)
- Trace delay: 2.0 s (t = 1.0 to 3.0 s)
- Outcome delivery at t = 3.0 s (water reward, nothing, or airpuff)
- Post-outcome window: 1.0 s (t = 3.0 to 4.0 s)
"""

import numpy as np


class ClassicalConditioningEnv:
    """Olfactory trace-conditioning environment supporting initial, reversal,
    and uncertain (probabilistic / temporally jittered) reward schedules.
    """

    def __init__(
        self,
        dt: float = 0.1,
        pre_cue_duration: float = 0.5,
        cue_duration: float = 1.0,
        delay_duration: float = 2.0,
        post_reward_duration: float = 1.0,
        num_odors: int = 3,
        sensory_noise_std: float = 0.01,
        seed: int = 42,
    ):
        self.dt = dt
        self.pre_cue_duration = pre_cue_duration
        self.cue_duration = cue_duration
        self.delay_duration = delay_duration
        self.post_reward_duration = post_reward_duration
        self.num_odors = num_odors
        self.sensory_noise_std = sensory_noise_std
        self.rng = np.random.default_rng(seed)

        self.pre_cue_steps = int(round(pre_cue_duration / dt))
        self.cue_steps = int(round(cue_duration / dt))
        self.delay_steps = int(round(delay_duration / dt))
        self.outcome_step = self.pre_cue_steps + self.cue_steps + self.delay_steps
        self.post_steps = int(round(post_reward_duration / dt))
        self.total_steps = self.outcome_step + self.post_steps

        self.time_axis = (np.arange(self.total_steps) - self.pre_cue_steps) * self.dt

    def generate_trial(
        self,
        odor_id: int,
        outcome_value: float = 1.0,
        reward_prob: float = 1.0,
        bimodal_outcomes: tuple = None,
        delay_jitter_steps: int = 0,
    ):
        """Generate sensory input sequence and reward sequence for a single trial."""
        obs = np.zeros((self.total_steps, self.num_odors + 1), dtype=np.float32)
        rewards = np.zeros(self.total_steps, dtype=np.float32)

        # Odor cue presentation (t = 0 to cue_duration)
        obs[self.pre_cue_steps : self.pre_cue_steps + self.cue_steps, odor_id] = 1.0

        # Determine outcome value
        if bimodal_outcomes is not None:
            val = float(self.rng.choice(bimodal_outcomes))
        else:
            val = float(outcome_value) if self.rng.random() < reward_prob else 0.0

        # Determine delivery step with optional temporal jitter
        jitter = 0
        if delay_jitter_steps > 0:
            jitter = int(self.rng.integers(-delay_jitter_steps, delay_jitter_steps + 1))
        min_step = self.pre_cue_steps + self.cue_steps + 1
        actual_step = int(np.clip(self.outcome_step + jitter, min_step, self.total_steps - 1))

        rewards[actual_step] = val
        if val != 0.0:
            obs[actual_step, self.num_odors] = 1.0

        if self.sensory_noise_std > 0:
            obs += self.rng.normal(0.0, self.sensory_noise_std, size=obs.shape).astype(np.float32)

        return obs, rewards, actual_step
