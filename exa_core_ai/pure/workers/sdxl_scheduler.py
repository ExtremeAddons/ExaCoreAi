#   #
#    This program is free software; you can redistribute it and/or
#    modify it under the terms of the GNU General Public License
#    as published by the Free Software Foundation; either version
#    of the License, or (at your option) any later version.
#   #
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#   #
#    You should have received a copy of the GNU General Public License
#    along with this program; if not, write to the Free Software Foundation,
#    Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#   #
#   Copyright 2019-2026(C) Andrea Donati

_TREE_DESC = "sdxl_scheduler: DPMSolverMultistepScheduler (DPM++ 2M Karras, dpmsolver++, solver_order 2, leading + steps_offset 1) in NumPy puro."

"""Replica NumPy pura di diffusers.DPMSolverMultistepScheduler usato da T27.

Configurazione replicata alla lettera da docs/inpaint_lab/test_sdxl_inpaint_01.py:
algorithm_type='dpmsolver++', use_karras_sigmas=True, solver_order=2,
timestep_spacing='leading', steps_offset=1, beta_start=0.00085, beta_end=0.012,
beta_schedule='scaled_linear', num_train_timesteps=1000, prediction_type='epsilon',
lower_order_final=True, final_sigmas_type='zero'.

Le routine di calcolo rispettano le stesse sequenze di operazioni e i cast fp16
del riferimento PyTorch (add_noise in fp16, step in fp32 con latenti ricastati a
fp16 dopo ogni step).
"""

import numpy as np


class DPMpp2MKarrasScheduler:
    """Scaled-linear beta schedule + Karras sigmas + DPM++ 2M Karras sampling plan."""

    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                 steps_offset=1, lower_order_final=True):
        self.num_train_timesteps = int(num_train_timesteps)
        self.steps_offset = int(steps_offset)
        self.lower_order_final = bool(lower_order_final)
        # Diffusers calcola beta/alpha_cumprod in float32: stessa precisione qui.
        self.betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5,
                                 self.num_train_timesteps, dtype=np.float32) ** 2
        self.alphas_cumprod = np.cumprod(1.0 - self.betas, dtype=np.float32)
        self.sigmas_train = np.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod).astype(np.float32)
        self.log_sigmas_train = np.log(self.sigmas_train).astype(np.float32)

    def sigma_to_t(self, sigma):
        """Map a sigma value to the corresponding timestep (diffusers _sigma_to_t)."""
        log_sigma = np.log(np.maximum(np.float64(sigma), 1e-10))
        log_sigmas = self.log_sigmas_train.astype(np.float64)
        dists = log_sigma - log_sigmas[:, np.newaxis]
        low_idx = np.cumsum((dists >= 0), axis=0).argmax(axis=0).clip(max=log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low = log_sigmas[low_idx]
        high = log_sigmas[high_idx]
        w = np.clip((low - log_sigma) / (low - high), 0.0, 1.0)
        t = (1.0 - w) * low_idx + w * high_idx
        t = np.asarray(t).reshape(np.shape(sigma))
        return t

    def karras_sigmas(self, num_inference_steps, rho=7.0):
        """Karras et al. sigma schedule (N descending sigmas, sigma_max -> sigma_min)."""
        n = int(num_inference_steps)
        in_sigmas = np.flip(self.sigmas_train).copy()
        sigma_min = float(in_sigmas[-1])
        sigma_max = float(in_sigmas[0])
        ramp = np.linspace(0.0, 1.0, n)
        min_inv_rho = sigma_min ** (1.0 / rho)
        max_inv_rho = sigma_max ** (1.0 / rho)
        return (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho

    def set_timesteps(self, num_inference_steps):
        """Compute the full Karras sigmas/timesteps schedule (diffusers set_timesteps)."""
        n = int(num_inference_steps)
        if n <= 0:
            raise ValueError(f'num_inference_steps must be positive, got {num_inference_steps}')
        karras = self.karras_sigmas(n)
        timesteps = np.array([float(self.sigma_to_t(s)) for s in karras])
        if timesteps.size:
            timesteps = np.round(timesteps)
        timesteps = timesteps.astype(np.int64)
        sigmas_full = np.concatenate([karras, np.array([0.0], dtype=np.float64)]).astype(np.float32)
        return timesteps, sigmas_full

    def make_plan(self, num_inference_steps, strength=0.98):
        """Sampling plan for a strength (img2img style start index, T27: 0.98 -> t_start 1)."""
        n = int(num_inference_steps)
        timesteps, sigmas_full = self.set_timesteps(n)
        strength = float(np.clip(float(strength), 0.0, 1.0))
        init_steps = min(int(n * strength), n)
        start_index = max(n - init_steps, 0)
        if start_index >= n:
            start_index = n - 1
        used_timesteps = timesteps[start_index:]
        used_sigmas = sigmas_full[start_index:]
        return {
            'timesteps': used_timesteps.astype(np.int64),
            'sigmas': used_sigmas.astype(np.float32),
            'start_sigma': float(used_sigmas[0]),
            'start_timestep': int(used_timesteps[0]),
            'start_index': int(start_index),
        }

    @staticmethod
    def alpha_sigma(sigma):
        """Convert sigma to (alpha_t, sigma_t) in the diffusion parameterization (fp32)."""
        s = np.float32(max(float(sigma), 0.0))
        if s <= 0.0:
            return np.float32(1.0), np.float32(0.0)
        inv_sqrt = np.float32(1.0) / np.sqrt(np.float32(1.0) + s * s)
        return np.float32(inv_sqrt), np.float32(s * inv_sqrt)

    def add_noise(self, original, noise, sigma):
        """Forward diffusion at the given sigma, emulando l'aritmetica fp16 di PyTorch.

        Diffusers fa `sigmas.to(dtype=original_samples.dtype)` (fp16) e calcola
        alpha_t/sigma_t e il campione in fp16: qui gli stessi passaggi in float16.
        """
        s = np.float16(sigma)
        one = np.float16(1.0)
        alpha_t = np.asarray(one / np.sqrt(np.asarray(s * s + one, dtype=np.float16)), dtype=np.float16)
        sigma_t = np.asarray(s * alpha_t, dtype=np.float16)
        orig = np.asarray(original, dtype=np.float16)
        nz = np.asarray(noise, dtype=np.float16)
        noisy = alpha_t * orig + sigma_t * nz
        return np.asarray(noisy, dtype=np.float16)


class DPMSolverState:
    """DPM++ 2M multistep state (order 2, midpoint) su un array di sigma float32."""

    def __init__(self, sigmas, lower_order_final=True):
        self.sigmas = np.asarray(sigmas, dtype=np.float32)
        self.lower_order_final = bool(lower_order_final)
        self.model_outputs = []
        self.lambdas = []
        self.step_index = 0

    @staticmethod
    def _lambda(sigma):
        """log(alpha_t) - log(sigma_t) in fp32 (= -log(sigma))."""
        s = np.float32(max(float(sigma), 0.0))
        if s <= np.float32(1e-12):
            return np.float32(np.inf)
        alpha_t, sigma_t = DPMpp2MKarrasScheduler.alpha_sigma(s)
        if sigma_t <= np.float32(0.0):
            return np.float32(np.inf)
        return np.float32(np.log(alpha_t) - np.log(sigma_t))

    @staticmethod
    def _alpha_sigma(sigma):
        return DPMpp2MKarrasScheduler.alpha_sigma(sigma)

    def step(self, sample, eps_pred, step_index=None):
        """Perform one DPM++ 2M step (epsilon prediction -> x0 -> multistep update)."""
        idx = self.step_index if step_index is None else int(step_index)
        sig_cur = np.float32(self.sigmas[idx])
        sig_next = np.float32(self.sigmas[idx + 1])
        alpha_cur, sigma_cur = self._alpha_sigma(sig_cur)
        alpha_next, sigma_next = self._alpha_sigma(sig_next)

        sample_f = np.asarray(sample, dtype=np.float32)
        eps_f = np.asarray(eps_pred, dtype=np.float32)
        x0_pred = (sample_f - np.float32(sigma_cur) * eps_f) / np.float32(max(float(alpha_cur), 1e-12))

        lambda_cur = self._lambda(sig_cur)
        lambda_next = self._lambda(sig_next)
        total_steps = len(self.sigmas) - 1
        lower_order_final = bool(self.lower_order_final and idx == total_steps - 1)
        use_first_order = (idx == 0 or not self.model_outputs or lower_order_final
                           or not np.isfinite(lambda_next))

        if not use_first_order and len(self.model_outputs) >= 1:
            m0 = x0_pred
            m1 = self.model_outputs[-1]
            lambda_s1 = self.lambdas[-1]
            h = np.float32(lambda_next - lambda_cur)
            h0 = np.float32(lambda_cur - lambda_s1)
            if h <= np.float32(1e-9) or abs(float(h0)) <= 1e-12:
                use_first_order = True
            else:
                r0 = np.float32(h0 / h)
                d0 = m0
                d1 = (np.float32(1.0) / r0) * (m0 - m1)
                coeff = np.float32(float(alpha_next) * float(np.exp(-h) - 1.0))
                x_next = ((np.float32(float(sigma_next) / max(float(sigma_cur), 1e-12)) * sample_f)
                          - coeff * d0
                          - np.float32(0.5) * coeff * d1)

        if use_first_order:
            h = np.float32(lambda_next - lambda_cur)
            exp_neg = np.float32(0.0) if not np.isfinite(h) else np.float32(np.exp(-h))
            coeff = np.float32(float(alpha_next) * (float(exp_neg) - 1.0))
            ratio = np.float32(0.0) if float(sigma_cur) <= 1e-12 else np.float32(float(sigma_next) / float(sigma_cur))
            x_next = ratio * sample_f - coeff * x0_pred

        self.model_outputs.append(x0_pred)
        self.lambdas.append(lambda_cur)
        if len(self.model_outputs) > 2:
            self.model_outputs = self.model_outputs[-2:]
            self.lambdas = self.lambdas[-2:]
        self.step_index = idx + 1
        return np.ascontiguousarray(x_next, dtype=np.float32)
