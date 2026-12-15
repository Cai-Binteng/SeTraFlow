import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import time
from itertools import accumulate

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint_adjoint as odeint

EXPERIMENT_VERSION = "SeTraFlow"
DEFAULT_SEED = 2025
DEFAULT_EARLY_STOP_PATIENCE = 50
SEMANTIC_REFERENCE_DIM = 128
FLOW_SAMPLE_STEPS = 6


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def semantic_projection_identifier(mean, components):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mean, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(components, dtype=np.float32).tobytes())
    return digest.hexdigest()[:16]


def load_or_fit_semantic_reference_pca(
    output_path,
    train_histories,
    train_lengths,
    qwen_code_embeddings,
    n_components=SEMANTIC_REFERENCE_DIM,
    seed=DEFAULT_SEED,
):

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if os.path.isfile(output_path):
        with np.load(output_path, allow_pickle=False) as saved:
            mean = np.asarray(saved["mean"], dtype=np.float32).copy()
            components = np.asarray(saved["components"], dtype=np.float32).copy()
        if mean.shape != (qwen_code_embeddings.shape[1],):
            raise ValueError(f"Invalid PCA mean shape in {output_path}: {mean.shape}")
        if components.shape != (n_components, qwen_code_embeddings.shape[1]):
            raise ValueError(f"Invalid PCA component shape in {output_path}: {components.shape}")
        projection_id = semantic_projection_identifier(mean, components)
        print(f"Loaded frozen semantic PCA: {output_path} | id={projection_id}")
        return mean, components, projection_id

    eligible_indices = np.flatnonzero(np.asarray(train_lengths) >= 2)
    semantic_visit_parts = []
    for patient_index in eligible_indices:
        valid_length = int(train_lengths[patient_index])
        visits = np.asarray(train_histories[patient_index], dtype=np.float32)[:valid_length]
        if visits.ndim != 2 or visits.shape[1] != qwen_code_embeddings.shape[0]:
            raise ValueError(
                f"Unexpected history shape for training patient index {patient_index}: {visits.shape}"
            )
        semantic_visit_parts.append(visits @ qwen_code_embeddings)

    if not semantic_visit_parts:
        raise RuntimeError("No eligible training visits were found for semantic PCA fitting.")

    semantic_visits = np.concatenate(semantic_visit_parts, axis=0).astype(np.float32, copy=False)
    if semantic_visits.shape[0] < n_components:
        raise ValueError(
            f"PCA requires at least {n_components} training visits, got {semantic_visits.shape[0]}."
        )

    print(
        f"Fitting frozen {n_components}-D semantic PCA on "
        f"{semantic_visits.shape[0]} visits from {len(eligible_indices)} eligible training patients..."
    )
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    pca.fit(semantic_visits)
    mean = pca.mean_.astype(np.float32, copy=False)
    components = pca.components_.astype(np.float32, copy=False)
    projection_id = semantic_projection_identifier(mean, components)

    temporary_path = output_path + ".tmp.npz"
    np.savez_compressed(
        temporary_path,
        mean=mean,
        components=components,
        explained_variance=pca.explained_variance_.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
        n_training_visits=np.asarray(semantic_visits.shape[0], dtype=np.int64),
        n_training_patients=np.asarray(len(eligible_indices), dtype=np.int64),
        fit_seed=np.asarray(seed, dtype=np.int64),
    )
    os.replace(temporary_path, output_path)
    print(f"Saved frozen semantic PCA: {output_path} | id={projection_id}")
    return mean, components, projection_id


class FixedSemanticReference(nn.Module):
    def __init__(self, qwen_code_embeddings, pca_mean, pca_components):
        super(FixedSemanticReference, self).__init__()
        qwen_code_embeddings = np.asarray(qwen_code_embeddings, dtype=np.float32)
        pca_mean = np.asarray(pca_mean, dtype=np.float32)
        pca_components = np.asarray(pca_components, dtype=np.float32)
        code_projection = qwen_code_embeddings @ pca_components.T
        projected_mean = pca_mean @ pca_components.T
        self.register_buffer("code_projection", torch.from_numpy(code_projection))
        self.register_buffer("projected_mean", torch.from_numpy(projected_mean))

    def forward(self, history):
        projected = torch.matmul(history.T.to(torch.float32), self.code_projection)
        projected = projected - self.projected_mean
        return F.layer_norm(projected, (projected.size(-1),), weight=None, bias=None)


def make_dataset(histories, labels, pids, lengths):
    visits = [torch.as_tensor(history, dtype=torch.float32) for history in histories]
    padded = pad_sequence(visits, batch_first=True).transpose(1, 2)
    return TensorDataset(
        padded,
        torch.as_tensor(labels),
        torch.as_tensor(pids),
        torch.as_tensor(lengths),
    )


class Encoder(nn.Module):
    def __init__(self, num_codes, state_dim):
        super().__init__()
        self.seq_embed_layer = nn.Embedding(num_codes, state_dim)
        nn.init.xavier_uniform_(self.seq_embed_layer.weight)
        self.seq_temporal_edge_aggregator = nn.GRU(state_dim, state_dim, batch_first=True)
        self.attention_context = nn.Linear(state_dim, 1, bias=False)

    def forward(self, history):
        visits = history.T.float() @ self.seq_embed_layer.weight
        states, _ = self.seq_temporal_edge_aggregator(visits)
        return states


class GRUODECell_Autonomous(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.lin_hz = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lin_hn = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, _t, h):
        z = torch.sigmoid(self.lin_hz(h))
        n = torch.tanh(self.lin_hn(z * h))
        return (1 - z) * (n - h)


class ODE_VAE_Decoder(nn.Module):
    def __init__(self, hdim, dist_dim, nclass):
        super().__init__()
        self.odefunc = GRUODECell_Autonomous(dist_dim)
        self.fc_mu = nn.Linear(hdim, dist_dim)
        self.fc_var = nn.Linear(hdim, dist_dim)
        self.final_layer = nn.Linear(dist_dim, nclass)

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        q = torch.distributions.Normal(mu, std)
        return q.rsample()

    def forward(self, z, timestamps):
        latent_trajectory = odeint(
            func=self.odefunc,
            y0=z,
            t=timestamps,
            method="rk4",
            options=dict(step_size=0.1),
        )
        return self.final_layer(latent_trajectory)


class VisitPairResidualBlock(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super(VisitPairResidualBlock, self).__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.input_projection = nn.Linear(hidden_dim, hidden_dim * 2)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, hidden):
        residual = self.input_projection(self.norm(hidden))
        residual = self.output_projection(self.dropout(self.activation(residual)))
        return hidden + residual


class VisitPairSemanticVectorField(nn.Module):
    def __init__(
        self,
        state_dim=128,
        condition_dim=128,
        hidden_dim=512,
        time_dim=32,
        num_blocks=3,
        dropout=0.1,
    ):
        super(VisitPairSemanticVectorField, self).__init__()
        self.time_dim = time_dim
        input_dim = state_dim * 2 + condition_dim + time_dim
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [VisitPairResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, state_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def sinusoidal_time_embedding(flow_fraction, embedding_dim):
        half_dim = embedding_dim // 2
        denominator = max(half_dim - 1, 1)
        frequencies = torch.exp(
            torch.arange(
                half_dim,
                device=flow_fraction.device,
                dtype=flow_fraction.dtype,
            )
            * (-math.log(10000.0) / denominator)
        )
        angles = flow_fraction.unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.size(-1) < embedding_dim:
            embedding = F.pad(embedding, (0, embedding_dim - embedding.size(-1)))
        return embedding

    def forward(self, state, flow_fraction, source_state, semantic_condition):
        time_embedding = self.sinusoidal_time_embedding(flow_fraction, self.time_dim)
        model_input = torch.cat([state, source_state, semantic_condition, time_embedding], dim=-1)
        hidden = self.input_projection(model_input)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.output_norm(hidden))


class VisitPairSemanticFlow(nn.Module):
    def __init__(self, state_dim=SEMANTIC_REFERENCE_DIM, sample_steps=FLOW_SAMPLE_STEPS):
        super().__init__()
        self.sample_steps = sample_steps
        self.window_attention = nn.Linear(state_dim, 1, bias=False)
        self.vector_field = VisitPairSemanticVectorField(
            state_dim=state_dim, condition_dim=state_dim
        )

    def pair_condition(self, semantic_history, source_index, target_index):

        if not (0 <= source_index < target_index <= semantic_history.size(0)):
            raise ValueError(
                f"Invalid semantic window [{source_index}, {target_index}) for "
                f"history length {semantic_history.size(0)}."
            )
        window = semantic_history[source_index:target_index]
        scores = self.window_attention(window).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        return torch.sum(weights.unsqueeze(-1) * window, dim=0)

    @staticmethod
    def weighted_normalized_l1(predicted_velocity, target_velocity, flow_fraction):
        reduce_dims = tuple(range(1, target_velocity.ndim))
        velocity_scale = (
            target_velocity.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt().detach() + 1e-6
        )
        normalized_prediction = predicted_velocity / velocity_scale
        normalized_target = target_velocity / velocity_scale
        snr = (1.0 - flow_fraction) / (flow_fraction + 1e-8)
        path_weight = torch.minimum(snr, torch.full_like(snr, 5.0)) / (snr + 1e-8)
        per_pair_l1 = (normalized_prediction - normalized_target).abs().mean(dim=-1)
        return path_weight * per_pair_l1

    def flow_matching_loss(
        self, history_state_trajectories, full_semantic_trajectories, semantic_histories
    ):
        patient_losses = []
        pair_counts = []
        for history_states, full_semantics, semantic_history in zip(
            history_state_trajectories, full_semantic_trajectories, semantic_histories
        ):
            if history_states.size(0) != semantic_history.size(0):
                raise ValueError("History state and semantic lengths must match.")
            if full_semantics.size(0) != semantic_history.size(0) + 1:
                raise ValueError(
                    "A supervised semantic trajectory must contain history semantics "
                    "plus exactly one target-visit semantic."
                )
            pair_indices = torch.triu_indices(
                full_semantics.size(0),
                full_semantics.size(0),
                offset=1,
                device=history_states.device,
            )
            source_indices, target_indices = pair_indices
            source_states = history_states[source_indices].detach()
            target_semantics = full_semantics[target_indices].detach()
            conditions = torch.stack(
                [
                    self.pair_condition(semantic_history, int(i), int(j))
                    for i, j in zip(source_indices.tolist(), target_indices.tolist())
                ]
            )

            flow_fraction = torch.rand(
                source_states.size(0),
                dtype=source_states.dtype,
                device=source_states.device,
            ).clamp(1e-3, 1.0 - 1e-3)
            sampled_state = (1.0 - flow_fraction).unsqueeze(
                -1
            ) * source_states + flow_fraction.unsqueeze(-1) * target_semantics
            target_velocity = target_semantics - source_states
            predicted_velocity = self.vector_field(
                sampled_state, flow_fraction, source_states, conditions
            )
            per_pair_loss = self.weighted_normalized_l1(
                predicted_velocity, target_velocity, flow_fraction
            )
            patient_losses.append(per_pair_loss.mean())
            pair_counts.append(int(per_pair_loss.numel()))

        if not patient_losses:
            raise RuntimeError("No valid visit pair was available for Flow Matching.")
        return torch.stack(patient_losses).mean(), pair_counts

    def generate_history_endpoints(self, history_states, semantic_history):

        history_length = history_states.size(0)
        if semantic_history.size(0) != history_length:
            raise ValueError("History state and semantic lengths must match.")
        source_states = history_states
        conditions = torch.stack(
            [
                self.pair_condition(semantic_history, source_index, history_length)
                for source_index in range(history_length)
            ]
        )
        state = source_states
        step_size = 1.0 / float(self.sample_steps)
        for step in range(self.sample_steps):
            flow_fraction = torch.full(
                (history_length,),
                step * step_size,
                dtype=state.dtype,
                device=state.device,
            )
            velocity = self.vector_field(state, flow_fraction, source_states, conditions)
            state = state + step_size * velocity
        return state


class ProHealth_VAE(nn.Module):
    def __init__(self, semantic_reference, dist_dim=128):
        super().__init__()
        num_codes, state_dim = semantic_reference.code_projection.shape
        self.encoder = Encoder(num_codes, state_dim)
        self.semantic_reference = semantic_reference
        self.decoder = ODE_VAE_Decoder(state_dim, dist_dim, num_codes)
        self.pair_flow = VisitPairSemanticFlow(state_dim=state_dim)
        self.last_pairs_per_patient = []

    def _build_patient_trajectories(self, Hs, seq_lens, target_labels=None):
        history_state_list = []
        semantic_history_list = []
        full_semantic_list = [] if target_labels is not None else None

        for patient_index in range(len(Hs)):
            history_length = int(seq_lens[patient_index])
            history = Hs[patient_index][:, :history_length]
            history_states = self.encoder(history)
            semantic_history = self.semantic_reference(history).detach()
            history_state_list.append(history_states)
            semantic_history_list.append(semantic_history)

            if target_labels is not None:
                target_visit = target_labels[patient_index].to(torch.float32).unsqueeze(1)
                target_semantic = self.semantic_reference(target_visit).detach()
                full_semantic_list.append(torch.cat([semantic_history, target_semantic], dim=0))

        return history_state_list, semantic_history_list, full_semantic_list

    def _masked_attention_pool(self, generated_histories, seq_sizes):
        padded = pad_sequence(generated_histories, batch_first=True, padding_value=0.0)
        scores = self.encoder.attention_context(padded).squeeze(-1)
        positions = torch.arange(padded.size(1), device=padded.device).unsqueeze(0)
        padding_mask = positions >= seq_sizes.unsqueeze(1)
        scores = scores.masked_fill(padding_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.sum(weights.unsqueeze(-1) * padded, dim=1)

    def _pairflow_enhance_batch(self, Hs, seq_lens, target_labels=None):
        history_states, semantic_histories, full_semantics = self._build_patient_trajectories(
            Hs, seq_lens, target_labels=target_labels
        )
        if full_semantics is not None:
            flow_loss, self.last_pairs_per_patient = self.pair_flow.flow_matching_loss(
                history_states, full_semantics, semantic_histories
            )
        else:
            flow_loss = None
            self.last_pairs_per_patient = []

        generated_histories = [
            self.pair_flow.generate_history_endpoints(states, semantics)
            for states, semantics in zip(history_states, semantic_histories)
        ]

        patient_state = self._masked_attention_pool(generated_histories, seq_lens.to(Hs.device))
        return patient_state, flow_loss

    def _decode(self, patient_state, timestamps):
        mu = self.decoder.fc_mu(patient_state)
        log_var = self.decoder.fc_var(patient_state)
        z = self.decoder.reparameterize(mu, log_var)
        logits = self.decoder(z, timestamps).transpose(0, 1)
        return logits, mu, log_var

    def forward(self, Hs, timestamps, seq_lens, truth):
        patient_state, flow_loss = self._pairflow_enhance_batch(Hs, seq_lens, truth)
        logits, mu, log_var = self._decode(patient_state, timestamps)
        kl_loss = -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum(dim=1).mean()
        return flow_loss, logits, kl_loss

    def predict(self, Hs, timestamps, seq_lens):
        patient_state, _ = self._pairflow_enhance_batch(Hs, seq_lens)
        logits, _, _ = self._decode(patient_state, timestamps)
        return logits


def validate_visit_pair_qwen_target_weighted_fm():

    with torch.random.fork_rng():
        torch.manual_seed(2025)
        window_flow = VisitPairSemanticFlow(state_dim=8, sample_steps=2)
        window_flow.eval()
        with torch.no_grad():
            window_flow.window_attention.weight.zero_()

        history_states = torch.randn(3, 8)
        semantic_history = torch.randn(3, 8)
        target_a = torch.randn(1, 8)
        target_b = target_a + 3.0
        full_semantics_a = torch.cat([semantic_history, target_a], dim=0)
        full_semantics_b = torch.cat([semantic_history, target_b], dim=0)

        torch.manual_seed(31)
        loss_a, pair_counts = window_flow.flow_matching_loss(
            [history_states], [full_semantics_a], [semantic_history]
        )
        torch.manual_seed(31)
        loss_b, _ = window_flow.flow_matching_loss(
            [history_states], [full_semantics_b], [semantic_history]
        )
        if pair_counts != [6]:
            raise AssertionError(f"Four visits must create six pairs, got {pair_counts}.")

        adjacent_window = window_flow.pair_condition(semantic_history, 1, 2)
        if not torch.allclose(adjacent_window, semantic_history[1], atol=1e-6):
            raise AssertionError("An adjacent pair must use its source-visit semantic.")

        pair_indices = torch.triu_indices(4, 4, offset=1)
        target_indices = pair_indices[1]
        shared_s3 = full_semantics_a[target_indices[target_indices == 2]]
        if shared_s3.size(0) != 2 or not torch.allclose(shared_s3[0], shared_s3[1], atol=1e-6):
            raise AssertionError("Pairs ending at the same visit must share the same S_j target.")

        changed_semantics = semantic_history.clone()
        changed_semantics[2] += 5.0
        early_before = window_flow.pair_condition(semantic_history, 0, 1)
        early_after = window_flow.pair_condition(changed_semantics, 0, 1)
        long_before = window_flow.pair_condition(semantic_history, 0, 3)
        long_after = window_flow.pair_condition(changed_semantics, 0, 3)
        if not torch.allclose(early_before, early_after, atol=1e-6):
            raise AssertionError("S_3 must not affect condition [1,2).")
        if torch.allclose(long_before, long_after, atol=1e-6):
            raise AssertionError("S_3 must be available to condition [1,4).")

        generated_a = window_flow.generate_history_endpoints(history_states, semantic_history)
        generated_b = window_flow.generate_history_endpoints(history_states, semantic_history)
        if not torch.equal(generated_a, generated_b):
            raise AssertionError(
                "History-only generation must be target-independent and deterministic."
            )
        if torch.allclose(loss_a, loss_b, atol=1e-7):
            raise AssertionError("Changing S_T should change the supervised FM loss.")

        unit_target = torch.stack([torch.ones(8), torch.full((8,), 10.0)])
        zero_prediction = torch.zeros_like(unit_target)
        half_time = torch.full((2,), 0.5)
        normalized_losses = window_flow.weighted_normalized_l1(
            zero_prediction, unit_target, half_time
        )
        if not torch.allclose(normalized_losses[0], normalized_losses[1], atol=1e-5):
            raise AssertionError("Velocity RMS normalization must be computed per pair.")

        early_time = torch.tensor([0.1])
        early_weighted = window_flow.weighted_normalized_l1(
            torch.zeros(1, 8), torch.ones(1, 8), early_time
        )
        midpoint_weighted = window_flow.weighted_normalized_l1(
            torch.zeros(1, 8), torch.ones(1, 8), torch.tensor([0.5])
        )
        expected_ratio = 5.0 / 9.0
        if not torch.allclose(
            early_weighted / midpoint_weighted, torch.tensor([expected_ratio]), atol=1e-5
        ):
            raise AssertionError("The FloReCare path-progress weight is incorrect.")

    print(
        "Qwen-target weighted-FM self-check passed: 4 visits -> 6 pairs; "
        "shared S_j targets, [i,j) windows, per-pair velocity normalization, "
        "path weighting, and target isolation are correct."
    )


def validate_gruode_logits_decoder():

    with torch.random.fork_rng():
        torch.manual_seed(2025)
        decoder = ODE_VAE_Decoder(
            hdim=4,
            dist_dim=4,
            nclass=4,
        )
        with torch.no_grad():
            decoder.final_layer.weight.zero_()
            decoder.final_layer.bias.zero_()
        initial_state = torch.randn(2, 4)
        timestamps = torch.tensor([0.0, 0.2, 0.7])
        logits = decoder(initial_state, timestamps)
        if logits.shape != (3, 2, 4):
            raise AssertionError(f"Unexpected GRU-ODE decoder shape: {tuple(logits.shape)}")
        if not torch.allclose(logits, torch.zeros_like(logits)):
            raise AssertionError("A zero-initialized diagnosis head must emit zero logits.")
        probabilities = torch.sigmoid(logits)
        if not torch.allclose(probabilities, torch.full_like(probabilities, 0.5)):
            raise AssertionError("Zero logits must map to independent probability 0.5.")
        probability_sums = probabilities.sum(dim=-1)
        if torch.allclose(probability_sums, torch.ones_like(probability_sums)):
            raise AssertionError("Multilabel sigmoid outputs must not be simplex-normalized.")
        targets = torch.randint(0, 2, logits.shape, dtype=logits.dtype)
        loss = nn.BCEWithLogitsLoss()(logits, targets)
        if not torch.isfinite(loss):
            raise AssertionError("BCEWithLogitsLoss must be finite for GRU-ODE logits.")

    print(
        "GRU-ODE self-check passed: torchdiffeq RK4 emits independent disease "
        "logits, with sigmoid reserved for probability export."
    )


def initialize_disease_prevalence_bias(final_layer, target_labels, visit_lengths):

    target_labels = np.asarray(target_labels, dtype=np.float64)
    visit_lengths = np.asarray(visit_lengths)
    eligible_mask = visit_lengths >= 2
    eligible_targets = target_labels[eligible_mask]
    if eligible_targets.ndim != 2 or eligible_targets.shape[1] != final_layer.out_features:
        raise ValueError(
            "Eligible training targets and diagnosis-head output dimensions do not match: "
            f"{eligible_targets.shape} versus {final_layer.out_features}."
        )
    if eligible_targets.shape[0] == 0:
        raise RuntimeError(
            "No eligible training patients are available for prior-bias initialization."
        )
    if np.any((eligible_targets < 0.0) | (eligible_targets > 1.0)):
        raise ValueError("Disease prior initialization requires binary multilabel targets.")

    positive_counts = eligible_targets.sum(axis=0, dtype=np.float64)
    patient_count = int(eligible_targets.shape[0])

    prevalence = (positive_counts + 0.5) / (patient_count + 1.0)
    prior_logits = np.log(prevalence / (1.0 - prevalence)).astype(np.float32)
    if not np.all(np.isfinite(prior_logits)):
        raise FloatingPointError("Disease prevalence produced non-finite prior logits.")

    with torch.no_grad():
        bias = torch.from_numpy(prior_logits).to(
            device=final_layer.bias.device,
            dtype=final_layer.bias.dtype,
        )
        final_layer.bias.copy_(bias)

    metadata = {
        "source": "eligible_training_patients_next_visit_labels_only",
        "eligibility_rule": "train_visit_lens >= 2",
        "smoothing": "Jeffreys: (positive_count + 0.5) / (patient_count + 1.0)",
        "patient_count": patient_count,
        "num_classes": int(eligible_targets.shape[1]),
        "zero_positive_classes": int(np.sum(positive_counts == 0.0)),
        "mean_positive_labels_per_patient": float(eligible_targets.sum(axis=1).mean()),
        "prevalence_min": float(prevalence.min()),
        "prevalence_median": float(np.median(prevalence)),
        "prevalence_max": float(prevalence.max()),
        "bias_min": float(prior_logits.min()),
        "bias_median": float(np.median(prior_logits)),
        "bias_max": float(prior_logits.max()),
    }
    print("Initialized diagnosis-head disease prevalence bias:")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def diagnosis_loss(logits, truth, histories, visit_indices):
    reconstruction_losses = []
    last_visits = []
    for trajectory, history, indices in zip(logits, histories, visit_indices):
        last_visits.append(trajectory[indices[-1]])
        reconstruction_losses.append(
            F.binary_cross_entropy_with_logits(
                trajectory[indices[:-1]], history[:, : len(indices) - 1].T
            )
        )
    last_visits = torch.stack(last_visits)
    prediction_loss = F.binary_cross_entropy_with_logits(last_visits, truth.float())
    reconstruction_loss = torch.stack(reconstruction_losses).mean()
    return prediction_loss + reconstruction_loss, last_visits


def f1(y_true_hot, y_pred):
    result = np.zeros_like(y_true_hot)
    for i in range(len(result)):
        true_number = np.sum(y_true_hot[i] == 1)
        result[i][y_pred[i][:true_number]] = 1
    return f1_score(y_true=y_true_hot, y_pred=result, average="weighted", zero_division=0)


def top_k_prec_recall(y_true_hot, y_pred, ks):
    a = np.zeros((len(ks),))
    r = np.zeros((len(ks),))
    for pred, true_hot in zip(y_pred, y_true_hot):
        true = np.where(true_hot == 1)[0].tolist()
        t = set(true)
        for i, k in enumerate(ks):
            p = set(pred[:k])
            it = p.intersection(t)
            a[i] += len(it) / k

            r[i] += len(it) / len(t)
    return a / len(y_true_hot), r / len(y_true_hot)


def code_level(labels, predicts):
    labels = np.array(labels)
    total_labels = np.where(labels == 1)[0].shape[0]
    top_ks = [10, 20, 30]
    total_correct_preds = []
    for k in top_ks:
        correct_preds = 0
        for i, pred in enumerate(predicts):
            index = pred[:k]
            for ind in index:
                if labels[i][ind] == 1:
                    correct_preds = correct_preds + 1
        total_correct_preds.append(float(correct_preds))

    total_correct_preds = np.array(total_correct_preds) / total_labels
    return total_correct_preds


def visit_level(labels, predicts):
    labels = np.array(labels)
    predicts = np.array(predicts)
    top_ks = [10, 20, 30]
    precision_at_ks = []
    for k in top_ks:
        precision_per_patient = []
        for i in range(len(labels)):
            actual_positives = np.sum(labels[i])
            denominator = min(k, actual_positives)
            top_k_indices = predicts[i][:k]
            true_positives = np.sum(labels[i][top_k_indices])
            precision = true_positives / denominator if denominator > 0 else 0
            precision_per_patient.append(precision)
        average_precision = np.mean(precision_per_patient)
        precision_at_ks.append(average_precision)
    return precision_at_ks


EPOCH_SUMMARY_FIELDS = [
    "experiment_version",
    "kl_weight",
    "seed",
    "epoch",
    "train_total_loss",
    "train_fm_loss",
    "train_task_loss",
    "test_total_loss",
    "test_task_loss",
    "f1",
    "precision_at_10",
    "precision_at_20",
    "precision_at_30",
    "precision_at_40",
    "recall_at_10",
    "recall_at_20",
    "recall_at_30",
    "recall_at_40",
    "code_level_at_10",
    "code_level_at_20",
    "code_level_at_30",
    "visit_level_at_10",
    "visit_level_at_20",
    "visit_level_at_30",
    "train_pair_count",
    "train_mean_pairs_per_patient",
    "best_visit_level_at_10",
    "epochs_without_best_update",
]


def initialize_epoch_summary_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as summary_file:
        csv.DictWriter(summary_file, fieldnames=EPOCH_SUMMARY_FIELDS).writeheader()


def append_epoch_summary_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=EPOCH_SUMMARY_FIELDS)
        writer.writerow({field: row.get(field, "") for field in EPOCH_SUMMARY_FIELDS})
        summary_file.flush()
        os.fsync(summary_file.fileno())


def eligible_batches(loader, visit_times, cur_max, device):
    for histories, labels, pids, lengths in loader:
        eligible = lengths >= 2
        if not eligible.any():
            continue
        pids = pids[eligible].tolist()
        times = [visit_times[pid] for pid in pids]
        grid = sorted({stamp for sequence in times for stamp in sequence})
        positions = {stamp: i for i, stamp in enumerate(grid)}
        visit_indices = [[positions[stamp] for stamp in sequence] for sequence in times]
        timestamps = torch.tensor(
            [stamp / cur_max for stamp in grid], dtype=torch.float32, device=device
        )
        yield (
            histories[eligible].to(device),
            labels[eligible].to(device),
            pids,
            lengths[eligible],
            timestamps,
            visit_indices,
        )


def save_training_state(
    path,
    model,
    optimizer,
    epoch,
    best_metric,
    best_index,
    epochs_without_best_update,
    history,
    seed,
    projection_id,
):
    torch.save(
        {
            "experiment_version": EXPERIMENT_VERSION,
            "kl_weight": KL_WEIGHT,
            "seed": seed,
            "projection_id": projection_id,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_visit_level_at_10": best_metric,
            "best_index": best_index,
            "epochs_without_best_update": epochs_without_best_update,
            "history": history,
        },
        path,
    )


def train(
    model,
    lrate,
    num_epoch,
    train_loader,
    test_loader,
    model_directory,
    visit_times,
    early_stop_range,
    cur_max,
    seed,
    projection_id,
    prior_bias_metadata,
):
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lrate)
    epoch_summary_path = os.path.join(model_directory, "epoch_summary.csv")
    history_path = os.path.join(model_directory, "training_history.pkl")
    latest_state_path = os.path.join(model_directory, "latest_training_state.pth")

    best_model_path = os.path.join(model_directory, "SeTraFlow_best_model.pth")
    prediction_save_path = os.path.join(model_directory, "SeTraFlow_best_test_predictions.pkl")
    initialize_epoch_summary_csv(epoch_summary_path)

    best_metric_v1 = -1.0
    best_index = -1
    epochs_without_best_update = 0
    history = {
        "train_total_loss": [],
        "train_fm_loss": [],
        "train_task_loss": [],
        "test_total_loss": [],
        "test_task_loss": [],
        "recall_at_10": [],
        "recall_at_20": [],
        "f1": [],
        "code_level_at_10": [],
        "code_level_at_20": [],
        "code_level_at_30": [],
        "visit_level_at_10": [],
        "visit_level_at_20": [],
        "visit_level_at_30": [],
        "train_pair_count": [],
        "train_mean_pairs_per_patient": [],
    }

    KL_WEIGHT = 0.5

    for epoch in range(num_epoch):
        epoch_start = time.time()
        train_total_batches = []
        train_fm_batches = []
        train_task_batches = []
        train_pairs_per_patient = []

        for histories, labels, _, lengths, timestamps, visit_indices in eligible_batches(
            train_loader, visit_times, cur_max, device
        ):
            flow_loss, logits, kl_loss = model(histories, timestamps, lengths, labels)
            bce_loss, _ = diagnosis_loss(logits, labels, histories, visit_indices)
            task_loss = bce_loss + KL_WEIGHT * kl_loss
            total_loss = flow_loss + task_loss
            train_total_batches.append(total_loss.item())
            train_fm_batches.append(flow_loss.item())
            train_task_batches.append(task_loss.item())
            train_pairs_per_patient.extend(model.last_pairs_per_patient)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if not train_total_batches:
            raise RuntimeError("No eligible training batch was processed in this epoch.")
        train_total = float(np.mean(train_total_batches))
        train_fm = float(np.mean(train_fm_batches))
        train_task = float(np.mean(train_task_batches))
        train_pair_count = sum(train_pairs_per_patient)
        train_mean_pairs = float(np.mean(train_pairs_per_patient))
        print(
            f"Epoch: [{epoch + 1}/{num_epoch}], Total Loss: {train_total:.6f} | "
            f"FM: {train_fm:.6f} | Task: {train_task:.6f} | "
            f"Pairs: {train_pair_count} (mean/patient={train_mean_pairs:.2f})"
        )

        model.eval()
        pred_list = []
        truth_list = []
        test_pid_list = []
        test_task_losses = []
        with torch.no_grad():
            for histories, labels, pids, lengths, timestamps, visit_indices in eligible_batches(
                test_loader, visit_times, cur_max, device
            ):
                logits = model.predict(histories, timestamps, lengths)
                test_task_loss, last_visits = diagnosis_loss(
                    logits, labels, histories, visit_indices
                )
                test_task_losses.append(test_task_loss.item())
                truth_list.append(labels)
                pred_list.append(last_visits)
                test_pid_list.extend(pids)

        if not pred_list:
            raise RuntimeError("No eligible test patient was evaluated in this epoch.")
        test_task = float(np.mean(test_task_losses))
        test_total = test_task
        pred_logits_tensor = torch.vstack(pred_list)
        truth = torch.vstack(truth_list)
        pred_rank = torch.argsort(pred_logits_tensor, dim=-1, descending=True)
        preds = pred_rank.detach().cpu().numpy()
        pred_logits = pred_logits_tensor.detach().cpu().numpy()
        pred_probabilities = torch.sigmoid(pred_logits_tensor).detach().cpu().numpy()
        labels_np = truth.detach().cpu().numpy()
        test_pids_np = np.asarray(test_pid_list, dtype=np.int64)
        f1_score1 = f1(labels_np, preds)
        prec, recall = top_k_prec_recall(labels_np, preds, ks=[10, 20, 30, 40])
        c_levels = code_level(labels_np, preds)
        v_levels = visit_level(labels_np, preds)

        history["train_total_loss"].append(train_total)
        history["train_fm_loss"].append(train_fm)
        history["train_task_loss"].append(train_task)
        history["test_total_loss"].append(test_total)
        history["test_task_loss"].append(test_task)
        history["recall_at_10"].append(float(recall[0]))
        history["recall_at_20"].append(float(recall[1]))
        history["f1"].append(float(f1_score1))
        history["code_level_at_10"].append(float(c_levels[0]))
        history["code_level_at_20"].append(float(c_levels[1]))
        history["code_level_at_30"].append(float(c_levels[2]))
        history["visit_level_at_10"].append(float(v_levels[0]))
        history["visit_level_at_20"].append(float(v_levels[1]))
        history["visit_level_at_30"].append(float(v_levels[2]))
        history["train_pair_count"].append(train_pair_count)
        history["train_mean_pairs_per_patient"].append(train_mean_pairs)

        print(
            f"cur: Recall@10: {recall[0]:.4f} Recall@20: {recall[1]:.4f} F1: {f1_score1:.4f} | "
            f"code_level@10: {c_levels[0]:.4f} @20: {c_levels[1]:.4f} @30: {c_levels[2]:.4f} | "
            f"visit_level@10: {v_levels[0]:.4f} @20: {v_levels[1]:.4f} @30: {v_levels[2]:.4f}"
        )
        best_was_updated = float(v_levels[0]) > best_metric_v1
        if best_was_updated:
            best_metric_v1 = float(v_levels[0])
            best_index = epoch
            epochs_without_best_update = 0
            torch.save(model.state_dict(), best_model_path)
            prediction_result = {
                "experiment_version": EXPERIMENT_VERSION,
                "kl_weight": KL_WEIGHT,
                "seed": seed,
                "projection_id": projection_id,
                "epoch": epoch + 1,
                "best_visit_level_at_10": float(v_levels[0]),
                "num_patients": int(len(test_pids_np)),
                "num_classes": int(pred_probabilities.shape[1]),
                "patient_ids": test_pids_np,
                "true_labels": labels_np,
                "logits": pred_logits,
                "probabilities": pred_probabilities,
                "ranked_prediction_indices": preds,
                "top10_prediction_indices": preds[:, :10],
                "top20_prediction_indices": preds[:, :20],
                "top30_prediction_indices": preds[:, :30],
                "flow_pair_rule": "all_i_lt_j_with_detached_h_i_to_fixed_qwen_semantic_S_j",
                "fm_loss_rule": "per_pair_rms_normalized_path_weighted_l1",
                "task_generation_rule": "history_h_i_to_conceptual_target_T_without_S_T",
                "ode_module": "original_GRUODECell_Autonomous_torchdiffeq_RK4",
                "output_representation": "independent_disease_logits",
                "probability_transform_for_export": "sigmoid",
                "test_task_loss": "prediction_BCE + history_BCE",
                "disease_prevalence_bias": prior_bias_metadata,
                "metrics": {
                    "f1": float(f1_score1),
                    "precision_at_10": float(prec[0]),
                    "precision_at_20": float(prec[1]),
                    "precision_at_30": float(prec[2]),
                    "precision_at_40": float(prec[3]),
                    "recall_at_10": float(recall[0]),
                    "recall_at_20": float(recall[1]),
                    "recall_at_30": float(recall[2]),
                    "recall_at_40": float(recall[3]),
                    "code_level_at_10": float(c_levels[0]),
                    "code_level_at_20": float(c_levels[1]),
                    "code_level_at_30": float(c_levels[2]),
                    "visit_level_at_10": float(v_levels[0]),
                    "visit_level_at_20": float(v_levels[1]),
                    "visit_level_at_30": float(v_levels[2]),
                },
            }
            with open(prediction_save_path, "wb") as prediction_file:
                pickle.dump(prediction_result, prediction_file)
            print(f"Best model saved to: {best_model_path}")
            print(f"Best prediction results saved to: {prediction_save_path}")
        else:
            epochs_without_best_update += 1

        summary_row = {
            "experiment_version": EXPERIMENT_VERSION,
            "kl_weight": KL_WEIGHT,
            "seed": seed,
            "epoch": epoch + 1,
            "train_total_loss": train_total,
            "train_fm_loss": train_fm,
            "train_task_loss": train_task,
            "test_total_loss": test_total,
            "test_task_loss": test_task,
            "f1": float(f1_score1),
            "precision_at_10": float(prec[0]),
            "precision_at_20": float(prec[1]),
            "precision_at_30": float(prec[2]),
            "precision_at_40": float(prec[3]),
            "recall_at_10": float(recall[0]),
            "recall_at_20": float(recall[1]),
            "recall_at_30": float(recall[2]),
            "recall_at_40": float(recall[3]),
            "code_level_at_10": float(c_levels[0]),
            "code_level_at_20": float(c_levels[1]),
            "code_level_at_30": float(c_levels[2]),
            "visit_level_at_10": float(v_levels[0]),
            "visit_level_at_20": float(v_levels[1]),
            "visit_level_at_30": float(v_levels[2]),
            "train_pair_count": train_pair_count,
            "train_mean_pairs_per_patient": train_mean_pairs,
            "best_visit_level_at_10": best_metric_v1,
            "epochs_without_best_update": epochs_without_best_update,
        }
        append_epoch_summary_csv(epoch_summary_path, summary_row)
        with open(history_path, "wb") as history_file:
            pickle.dump(history, history_file)
        save_training_state(
            latest_state_path,
            model,
            optimizer,
            epoch + 1,
            best_metric_v1,
            best_index,
            epochs_without_best_update,
            history,
            seed,
            projection_id,
        )

        print(
            f"best: epoch={best_index + 1} visit_level@10={best_metric_v1:.4f} | "
            f"early stopping counter={epochs_without_best_update}/{early_stop_range} | "
            f"time={time.time() - epoch_start:.2f}s"
        )
        if epochs_without_best_update >= early_stop_range:
            print(
                f"Early stopping at epoch {epoch + 1}: visit-level@10 did not improve "
                f"for {early_stop_range} consecutive epochs."
            )
            break
        model.train()

    if best_index < 0 or not os.path.isfile(best_model_path):
        raise RuntimeError("Training finished without a valid best checkpoint.")
    try:
        best_state_dict = torch.load(best_model_path, map_location=device, weights_only=True)
    except TypeError:
        best_state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_state_dict)

    return history


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SeTraFlow for next-visit diagnosis prediction."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.001)

    parser.add_argument("--model_root", default="./model/SeTraFlow")
    parser.add_argument(
        "--semantic_pca_path",
        default="./model/SeTraFlow/reference/m3_train_visit_qwen_pca_128_seed2025.npz",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.num_epochs <= 0:
        raise ValueError("num_epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    validate_visit_pair_qwen_target_weighted_fm()
    validate_gruode_logits_decoder()

    if torch.cuda.is_available():
        device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    else:
        device = torch.device("cpu")
    disease_emb_np = np.load("./data_m3/m3_diag_emb_qwen_4096.npy").astype(np.float32, copy=False)

    with open("./data_m3/binary_train_codes_x.pkl", "rb") as data_file:
        binary_train_codes_x = pickle.load(data_file)

    with open("./data_m3/binary_test_codes_x.pkl", "rb") as data_file:
        binary_test_codes_x = pickle.load(data_file)

    train_codes_y = np.load("./data_m3/train_codes_y.npy")
    train_visit_lens = np.load("./data_m3/train_visit_lens.npy")

    test_codes_y = np.load("./data_m3/test_codes_y.npy")
    test_visit_lens = np.load("./data_m3/test_visit_lens.npy")
    train_pids = np.load("./data_m3/train_pids.npy")

    test_pids = np.load("./data_m3/test_pids.npy")

    with open("./data_m3/patient_time_duration_encoded.pkl", "rb") as data_file:
        patient_time_duration_encoded = pickle.load(data_file)

    visit_times = {
        pid: list(accumulate(patient_time_duration_encoded[pid]))
        for pid in list(train_pids) + list(test_pids)
    }
    cur_max = max(max(times) for times in visit_times.values())
    if cur_max <= 0:
        raise ValueError("The maximum cumulative visit time must be positive.")
    pca_mean, pca_components, projection_id = load_or_fit_semantic_reference_pca(
        args.semantic_pca_path,
        binary_train_codes_x,
        train_visit_lens,
        disease_emb_np,
        n_components=SEMANTIC_REFERENCE_DIM,
        seed=DEFAULT_SEED,
    )
    semantic_reference = FixedSemanticReference(disease_emb_np, pca_mean, pca_components)

    model = ProHealth_VAE(semantic_reference).to(device)
    prior_bias_metadata = initialize_disease_prevalence_bias(
        model.decoder.final_layer,
        train_codes_y,
        train_visit_lens,
    )

    training_data = make_dataset(binary_train_codes_x, train_codes_y, train_pids, train_visit_lens)
    train_loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=False)
    test_data = make_dataset(binary_test_codes_x, test_codes_y, test_pids, test_visit_lens)
    test_loader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)
    model_directory = os.path.join(args.model_root, f"seed_{args.seed}")
    os.makedirs(model_directory, exist_ok=True)
    metadata = {
        "experiment_version": EXPERIMENT_VERSION,
        "kl_weight": KL_WEIGHT,
        "seed": args.seed,
        "device": str(device),
        "num_epochs": args.num_epochs,
        "early_stop_patience": DEFAULT_EARLY_STOP_PATIENCE,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "flow_sample_steps": FLOW_SAMPLE_STEPS,
        "semantic_reference": "training_visit_qwen_sum_pca128_parameter_free_layernorm",
        "pair_rule": "all_i_lt_j_with_history_GRU_source_h_i_and_fixed_semantic_target_S_j",
        "condition_rule": "attention_pool_fixed_pca_semantics_on_left_closed_right_open_[i,j)",
        "vector_field_input": "z_s,flow_fraction,h_i,pair_semantic_condition",
        "vector_field_architecture": "FloReCare_style_residual_mlp",
        "fm_endpoint": "fixed_qwen_sum_training_history_pca128_layernorm_S_j",
        "fm_target": "detached_S_j_minus_detached_h_i",
        "fm_time_sampling": "uniform_0_1_clamped_1e-3_to_1_minus_1e-3",
        "fm_velocity_scale": "detached_per_pair_rms_plus_1e-6",
        "fm_path_weight": "min((1-s)/(s+1e-8),5)/(((1-s)/(s+1e-8))+1e-8)",
        "fm_loss": "patient_balanced_per_pair_normalized_path_weighted_l1",
        "fm_global_weight": 1.0,
        "task_readout": "six_step_euler_endpoint_for_each_history_visit_then_attention_pool",
        "prediction_uses_target_visit": False,
        "ode_module": "original_GRUODECell_Autonomous",
        "ode_dynamics": "dh_dt=(1-z)*(n-h)",
        "ode_solver": "torchdiffeq_RK4_step_size_0.1",
        "ode_output": "raw_independent_disease_logits",
        "probability_transform_for_metrics_and_export": "sigmoid",
        "task_loss": "prediction_BCE + history_BCE + kl_weight * KL",
        "disease_prevalence_bias": prior_bias_metadata,
        "semantic_pca_path": os.path.abspath(args.semantic_pca_path),
        "projection_id": projection_id,
        "eligible_train_patients": int(np.sum(train_visit_lens >= 2)),
        "eligible_test_patients": int(np.sum(test_visit_lens >= 2)),
    }
    with open(
        os.path.join(model_directory, "run_metadata.json"), "w", encoding="utf-8"
    ) as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

    train(
        model,
        args.learning_rate,
        args.num_epochs,
        train_loader,
        test_loader,
        model_directory,
        visit_times,
        DEFAULT_EARLY_STOP_PATIENCE,
        cur_max,
        args.seed,
        projection_id,
        prior_bias_metadata,
    )


if __name__ == "__main__":
    main()