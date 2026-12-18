from typing import Dict, cast
import math
import attr

from mlagents.torch_utils import torch, default_device

from mlagents.trainers.buffer import AgentBuffer, BufferKey, RewardSignalUtil

from mlagents_envs.timers import timed
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.optimizer.torch_optimizer import TorchOptimizer
from mlagents.trainers.settings import (
    TrainerSettings,
    OnPolicyHyperparamSettings,
    ScheduleType,
)
from mlagents.trainers.torch_entities.networks import ValueNetwork
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.torch_entities.action_log_probs import ActionLogProbs
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.trajectory import ObsUtil


@attr.s(auto_attribs=True)
class PPOSettings(OnPolicyHyperparamSettings):
    beta: float = 5.0e-3
    epsilon: float = 0.2
    lambd: float = 0.95
    num_epoch: int = 3
    shared_critic: bool = False
    learning_rate_schedule: ScheduleType = ScheduleType.LINEAR
    beta_schedule: ScheduleType = ScheduleType.LINEAR
    epsilon_schedule: ScheduleType = ScheduleType.LINEAR

    # ===== Physics Loss (Calibrated PI-PPO) =====
    # 0.0 → baseline PPO (physics 비활성)
    physics_loss_strength: float = 0.0
    # Ablation 선택: "pgppo"(기본, 요구 횡가속도 초과도 가중) | "uniform"(초과도 제거).
    # 기본값을 바꾸지 말 것: 기존 PPO/PGPPO YAML은 이 키 없이 pgppo로 동작한다.
    physics_weight_mode: str = "pgppo"

    # warmup: 학습 시작 후 이 스텝까지 strength를 0→목표값 선형 증가.
    # 초기 랜덤 정책에 강한 물리 제약이 걸려 탐험이 죽는 것을 방지.
    # 0 이하면 warmup 없이 처음부터 full strength.
    physics_warmup_steps: int = 100000

    # ===== Vehicle Constants (Unity 실측) =====
    # feasibility 위험 임계 a_soft (m/s^2).
    # 30도+steeringSpeed1.0 차량, Track3 base(700k, 2seed) 인퍼런스 판별 분석:
    # 평시 발화 21% vs 사고직전(-2~-1s) 38%, 판별비 1.82.
    # 차량 스펙/트랙 변경 시 반드시 재측정.
    physics_feas_a_soft: float = 10.0

    # 반드시 YAML에서 명시적으로 설정할 것.
    # 0.0은 잘못된/누락된 설정을 조기에 검출하기 위한 sentinel 값이다.
    physics_velocity_scale_mps: float = 0.0
    physics_wheel_base: float = 3.102          # WheelCollider 실측
    physics_max_steer_angle_deg: float = 30.0  # Inspector 확인

    # 모든 PPO/PGPPO 조건에서 동일하게 계산하는 진단 전용 횡가속도 임계값.
    # 파일럿이 끝나면 90개 YAML에 같은 숫자를 지정할 것 (손실 게이트와 독립).
    physics_diag_gate_1: float = 5.0
    physics_diag_gate_2: float = 10.0
    physics_diag_gate_3: float = 15.0




# CarAgent.cs vector observation 크기 (이 파일이 강하게 의존하는 상수).
# CarAgent.CollectObservations()가 정확히 5개를 넣는다:
#   [0] forwardVelocity / velocityObservationScaleMps  (±1 클램프)
#   [1] lateralVelocity / velocityObservationScaleMps  (±1 클램프)
#   [2] yawRate / yawRateNorm                          (±1 클램프)
#   [3] last raw steer command
#   [4] last raw throttle command
# CarAgent.cs에서 관측 개수를 바꾸면 이 상수도 반드시 함께 바꿀 것.
CAR_AGENT_VECTOR_OBS_SIZE = 5


class TorchPPOOptimizer(TorchOptimizer):
    def __init__(self, policy: TorchPolicy, trainer_settings: TrainerSettings):
        super().__init__(policy, trainer_settings)
        reward_signal_configs = trainer_settings.reward_signals
        reward_signal_names = [key.value for key, _ in reward_signal_configs.items()]

        self.hyperparameters: PPOSettings = cast(
            PPOSettings, trainer_settings.hyperparameters
        )

        params = list(self.policy.actor.parameters())
        if self.hyperparameters.shared_critic:
            self._critic = policy.actor
        else:
            self._critic = ValueNetwork(
                reward_signal_names,
                policy.behavior_spec.observation_specs,
                network_settings=trainer_settings.network_settings,
            )
            self._critic.to(default_device())
            params += list(self._critic.parameters())

        self.decay_learning_rate = ModelUtils.DecayedValue(
            self.hyperparameters.learning_rate_schedule,
            self.hyperparameters.learning_rate,
            1e-10,
            self.trainer_settings.max_steps,
        )
        self.decay_epsilon = ModelUtils.DecayedValue(
            self.hyperparameters.epsilon_schedule,
            self.hyperparameters.epsilon,
            0.1,
            self.trainer_settings.max_steps,
        )
        self.decay_beta = ModelUtils.DecayedValue(
            self.hyperparameters.beta_schedule,
            self.hyperparameters.beta,
            1e-5,
            self.trainer_settings.max_steps,
        )

        self.optimizer = torch.optim.Adam(
            params, lr=self.trainer_settings.hyperparameters.learning_rate
        )
        self.stats_name_to_update_name = {
            "Losses/Value Loss": "value_loss",
            "Losses/Policy Loss": "policy_loss",
            "Losses/Physics Loss": "physics_loss",
        }

        self.stream_names = list(self.reward_signals.keys())
        self._debug_printed = False
        self._vector_obs_warned = False
        self._diagnostics_warned = False
        self._sigma_warned = False

    @property
    def critic(self):
        return self._critic

    def _zero(self, current_obs):
        if len(current_obs) > 0:
            return current_obs[0].sum() * 0.0
        return torch.tensor(0.0, device=default_device())

    def _find_vector_obs_index(self, current_obs):
        """
        CarAgent.cs vector observation [batch, 5]의 '인덱스'를 찾는다.
        (인덱스가 필요한 이유: next_obs에서 같은 위치의 관측을 꺼내야 하므로.
         observation_specs 순서는 current/next에서 동일하다.)
        exact match (shape[1] == 5)로만 매칭 — 관측 개수 변경 시 조용한 실패 방지.
        """
        for i, obs in enumerate(current_obs):
            if obs.dim() == 2 and obs.shape[1] == CAR_AGENT_VECTOR_OBS_SIZE:
                return i
        return None

    @staticmethod
    def _to_environment_action(raw_action):
        """ML-Agents release_22, tanh_squash=False, clip_action=True.

        원시 Gaussian 행동은 PPO log_prob에 사용된다. 환경에 전송하는 행동만
        clip(raw, -3, 3) / 3이며 CarAgent의 [-1,1] clamp는 안전장치이다.
        ML-Agents의 actor/action_model 설정을 바꾸면 여기 역시 재검증할 것.
        """
        return torch.clamp(raw_action, -3.0, 3.0) / 3.0

    def _get_sigma_diagnostics(self):
        """조건부 sigma=False인 Release 22 액터의 전역 log_sigma를 읽는다.

        Forward pass를 추가하지 않으며 통계 측정이 학습 계산 그래프를 바꾸지 않는다.
        """
        action_model = getattr(self.policy.actor, "action_model", None)
        distribution = getattr(action_model, "_continuous_distribution", None)
        log_sigma = getattr(distribution, "log_sigma", None)
        if isinstance(log_sigma, torch.Tensor) and log_sigma.numel() >= 2:
            with torch.no_grad():
                sigmas = torch.exp(log_sigma.detach()).reshape(-1)
                return {
                    "Policy/SteeringSigma": sigmas[0].item(),
                    "Policy/ThrottleSigma": sigmas[1].item(),
                }
        if not self._sigma_warned:
            print("[WARNING] Gaussian log_sigma parameter was not found. "
                  "Sigma diagnostics will be omitted; learning is unchanged.")
            self._sigma_warned = True
        return {}

    def _calculate_feasibility_loss(
        self, batch, current_obs, act_masks, memories, loss_masks
    ):
        """선택적 가속 억제 + PPO 공통 진단 (정책/보상 방식 변경 없음).

        위험 초과도: relu( a_req / gate - 1 )
        a_req: 차량에 전달되는 조향 명령(clip(raw, -3,3)/3)에서 계산
        physics weight: stop_gradient(valid * excess * positive environment throttle)
        auxiliary loss: -sum(weight * throttle log_prob at raw 0)/N_forward_valid

        PPO(strength=0): 같은 위험 진단만 계산하며 actor.get_stats 추가 호출/역전파 없음.
        """
        diag = {"available": False}
        zero = self._zero(current_obs)
        strength = float(self.hyperparameters.physics_loss_strength)
        vec_idx = self._find_vector_obs_index(current_obs)
        if vec_idx is None:
            message = "CarAgent vector observation [B, 5] was not found"
            if strength > 0.0:
                raise RuntimeError(message + "; PGPPO cannot train correctly.")
            if not self._diagnostics_warned:
                print("[WARNING] " + message + ". PPO physics diagnostics omitted.")
                self._diagnostics_warned = True
            return zero, diag

        vel_scale = float(self.hyperparameters.physics_velocity_scale_mps)
        if vel_scale <= 0.0:
            message = "physics_velocity_scale_mps must be positive in the YAML " \
                      "(V20=5.55556, V40=11.11111, V60=16.66667)"
            if strength > 0.0:
                raise ValueError(message)
            if not self._diagnostics_warned:
                print("[WARNING] " + message + ". PPO physics diagnostics omitted.")
                self._diagnostics_warned = True
            return zero, diag

        vector_obs = current_obs[vec_idx]
        actions = AgentAction.from_buffer(batch)
        raw_cont = actions.continuous_tensor
        if raw_cont is None or raw_cont.dim() != 2 or raw_cont.shape[1] < 2:
            raise RuntimeError("Expected at least two continuous actions: steering, throttle")

        max_steer_rad = (
            float(self.hyperparameters.physics_max_steer_angle_deg) * math.pi / 180.0
        )
        wheel_base = max(float(self.hyperparameters.physics_wheel_base), 1e-6)
        a_soft = max(float(self.hyperparameters.physics_feas_a_soft), 1e-6)
        diag_gates = (
            float(self.hyperparameters.physics_diag_gate_1),
            float(self.hyperparameters.physics_diag_gate_2),
            float(self.hyperparameters.physics_diag_gate_3),
        )
        if any(g <= 0.0 for g in diag_gates):
            raise ValueError("All physics_diag_gate_{1,2,3} values must be positive")

        # Rollout 관측/행동으로만 진단 계산. detach로 Actor gradient 경로를 제거.
        with torch.no_grad():
            vx = vector_obs[:, 0].detach() * vel_scale
            steer_env = self._to_environment_action(raw_cont[:, 0].detach())
            throttle_env = self._to_environment_action(raw_cont[:, 1].detach())
            a_req = vx.square() * torch.tan(steer_env * max_steer_rad).abs() / wheel_base

            valid = loss_masks & (vx > 0.0)
            n_valid = valid.float().sum()
            n_total = loss_masks.float().sum()
            n_valid_f = float(n_valid.item())
            diag["available"] = True
            diag["valid_fraction"] = (
                (n_valid / n_total).item() if n_total.item() > 0 else 0.0
            )

            # PPO/PGPPO 공통 진단: 각 모델 고유 손실 게이트와 공통 게이트 3개.
            excess = torch.relu(a_req / a_soft - 1.0)
            gated = valid & (excess > 0.0)
            active = gated & (throttle_env > 0.0)
            n_gated = int(gated.sum().item())
            diag["fire_rate"] = n_gated / n_valid_f if n_valid_f else 0.0
            diag["active_rate"] = (
                active.float().sum().item() / n_valid_f if n_valid_f else 0.0
            )
            diag["mean_excess"] = (
                excess[gated].mean().item() if n_gated else 0.0
            )

            if n_valid_f > 0:
                valid_a = a_req[valid]
                diag["mean_a_req"] = valid_a.mean().item()
                diag["p95_a_req"] = torch.quantile(valid_a, 0.95).item()
            else:
                diag["mean_a_req"] = 0.0
                diag["p95_a_req"] = 0.0

            for i, gate in enumerate(diag_gates, start=1):
                common_gated = valid & (a_req > gate)
                n_common = int(common_gated.sum().item())
                common_active = common_gated & (throttle_env > 0.0)
                n_common_active = int(common_active.sum().item())
                diag[f"fire_rate_common_{i}"] = (
                    n_common / n_valid_f if n_valid_f else 0.0
                )
                diag[f"active_rate_common_{i}"] = (
                    n_common_active / n_valid_f if n_valid_f else 0.0
                )
                # Same threshold across PPO/PGPPO: comparable behavior distributions.
                if n_common:
                    diag[f"positive_throttle_common_{i}"] = n_common_active / n_common
                    diag[f"mean_throttle_common_{i}"] = throttle_env[common_gated].mean().item()

            # 조건부 통계: 위험 샘플 자체가 없으면 기록하지 않는다.
            if n_gated:
                diag["positive_throttle_given_risk"] = (
                    active.float().sum().item() / n_gated
                )
                diag["mean_throttle_given_risk"] = throttle_env[gated].mean().item()

            # PPO log_prob는 원시 행동으로 계산하지만, 환경 전달 시 clip(-3,3)/3.
            n_ppo = float(n_total.item())
            raw_valid = raw_cont.detach()[loss_masks]
            if n_ppo > 0:
                diag["clip_rate_steering"] = (
                    (raw_valid[:, 0].abs() > 3.0).float().mean().item()
                )
                diag["clip_rate_throttle"] = (
                    (raw_valid[:, 1].abs() > 3.0).float().mean().item()
                )
                diag["clip_rate_all"] = (
                    (raw_valid[:, :2].abs() > 3.0).float().mean().item()
                )

            # 실제 손실에 사용하는 가중치 (원시 throttle이 아니라 환경 throttle).
            mode = str(self.hyperparameters.physics_weight_mode).strip().lower()
            if mode == "pgppo":
                danger = excess * valid.float()
            elif mode == "uniform":
                # Ablation: 물리 게이트 없이 전진 유효 + 양의 스로틀 샘플 전체에 적용.
                danger = valid.float()
            else:
                raise ValueError(
                    f"Invalid physics_weight_mode={mode!r}; use 'pgppo' or 'uniform'"
                )
            w = danger * torch.clamp(throttle_env, min=0.0, max=1.0)
            has_active = bool((w > 0.0).any().item())
            # 모드 간 정규화 '양' 비교용: 실제 손실이 걸린 샘플 비율과 평균 가중치.
            # (Physics/ActiveRate는 a_soft 게이트 기준이라 uniform 모드의 손실 적용 범위와 다르다.)
            diag["loss_active_rate"] = (
                (w > 0.0).float().sum().item() / n_valid_f if n_valid_f else 0.0
            )
            diag["mean_weight"] = (
                w.sum().item() / n_valid_f if n_valid_f else 0.0
            )

        # PPO: 진단만 남기고 기존 PPO 전체 loss 그대로 사용.
        if strength <= 0.0 or not has_active:
            return zero, diag

        # 목표 스로틀 0의 Gaussian raw-action log_prob.
        # 위험+양의 throttle인 샘플에만 weight>0이므로 나머지는 영향 없음.
        safe_cont = raw_cont.clone()
        safe_cont[:, 1] = torch.where(
            throttle_env > 0.0,
            torch.zeros_like(raw_cont[:, 1]),
            raw_cont[:, 1],
        )
        safe_actions = AgentAction(safe_cont, actions.discrete_list)
        run_out_safe = self.policy.actor.get_stats(
            current_obs,
            safe_actions,
            masks=act_masks,
            memories=memories,
            sequence_length=self.policy.sequence_length,
        )
        lp = run_out_safe["log_probs"].continuous_tensor
        if lp is None or lp.dim() != 2 or lp.shape[1] < 2:
            raise RuntimeError("Per-action-dimension log_probs unavailable for PGPPO")

        # w와 분모는 상수; gradient는 throttle raw=0의 log-prob 경로로만 흐름.
        phys_loss = (w * (-lp[:, 1])).sum() / torch.clamp(n_valid, min=1.0)
        return phys_loss, diag

    def _get_effective_strength(self) -> float:
        """warmup 반영한 유효 physics strength."""
        base = float(self.hyperparameters.physics_loss_strength)
        warm = int(self.hyperparameters.physics_warmup_steps)
        if base <= 0.0:
            return 0.0
        if warm <= 0:
            return base
        step = self.policy.get_current_step()
        return base * min(1.0, float(step) / float(warm))

    def update(self, batch: AgentBuffer, num_sequences: int) -> Dict[str, float]:
        if not self._debug_printed:
            # 10대 PC가 모두 수정된 optimizer를 쓰는지 로그로 확인하기 위한 한 줄
            print(f"[PGPPO] optimizer={__file__} | action_mapping=clamp(raw,-3,3)/3 "
                  f"| weight_mode={self.hyperparameters.physics_weight_mode} "
                  f"| strength={self.hyperparameters.physics_loss_strength}")
            self._debug_printed = True

        decay_lr = self.decay_learning_rate.get_value(self.policy.get_current_step())
        decay_eps = self.decay_epsilon.get_value(self.policy.get_current_step())
        decay_bet = self.decay_beta.get_value(self.policy.get_current_step())

        returns = {}
        old_values = {}
        for name in self.reward_signals:
            old_values[name] = ModelUtils.list_to_tensor(
                batch[RewardSignalUtil.value_estimates_key(name)]
            )
            returns[name] = ModelUtils.list_to_tensor(
                batch[RewardSignalUtil.returns_key(name)]
            )

        n_obs = len(self.policy.behavior_spec.observation_specs)
        current_obs = ObsUtil.from_buffer(batch, n_obs)
        current_obs = [ModelUtils.list_to_tensor(obs) for obs in current_obs]

        act_masks = ModelUtils.list_to_tensor(batch[BufferKey.ACTION_MASK])
        actions = AgentAction.from_buffer(batch)

        memories = [
            ModelUtils.list_to_tensor(batch[BufferKey.MEMORY][i])
            for i in range(0, len(batch[BufferKey.MEMORY]), self.policy.sequence_length)
        ]
        if len(memories) > 0:
            memories = torch.stack(memories).unsqueeze(0)

        value_memories = [
            ModelUtils.list_to_tensor(batch[BufferKey.CRITIC_MEMORY][i])
            for i in range(
                0, len(batch[BufferKey.CRITIC_MEMORY]), self.policy.sequence_length
            )
        ]
        if len(value_memories) > 0:
            value_memories = torch.stack(value_memories).unsqueeze(0)

        run_out = self.policy.actor.get_stats(
            current_obs,
            actions,
            masks=act_masks,
            memories=memories,
            sequence_length=self.policy.sequence_length,
        )

        log_probs = run_out["log_probs"]
        entropy = run_out["entropy"]

        values, _ = self.critic.critic_pass(
            current_obs,
            memories=value_memories,
            sequence_length=self.policy.sequence_length,
        )

        old_log_probs = ActionLogProbs.from_buffer(batch).flatten()
        log_probs = log_probs.flatten()
        loss_masks = ModelUtils.list_to_tensor(batch[BufferKey.MASKS], dtype=torch.bool)

        value_loss = ModelUtils.trust_region_value_loss(
            values, old_values, returns, decay_eps, loss_masks
        )
        policy_loss = ModelUtils.trust_region_policy_loss(
            ModelUtils.list_to_tensor(batch[BufferKey.ADVANTAGES]),
            log_probs,
            old_log_probs,
            loss_masks,
            decay_eps,
        )

        phys_loss, phys_diag = self._calculate_feasibility_loss(
            batch=batch,
            current_obs=current_obs,
            act_masks=act_masks,
            memories=memories,
            loss_masks=loss_masks,
        )

        eff_strength = self._get_effective_strength()
        weighted_phys_loss = eff_strength * phys_loss

        loss = (
            policy_loss
            + 0.5 * value_loss
            - decay_bet * ModelUtils.masked_mean(entropy, loss_masks)
            + weighted_phys_loss
        )

        ModelUtils.update_learning_rate(self.optimizer, decay_lr)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        update_stats = {
            # 기존 TensorBoard 태그는 그대로 유지한다.
            "Losses/Policy Loss": torch.abs(policy_loss).item(),
            "Losses/Value Loss": value_loss.item(),
            "Losses/Physics Loss": phys_loss.item(),
            "Losses/Physics Loss Weighted": weighted_phys_loss.item(),
            "Losses/Physics Effective Strength": eff_strength,
            "Policy/Learning Rate": decay_lr,
            "Policy/Epsilon": decay_eps,
            "Policy/Beta": decay_bet,
            "Policy/Physics Loss Strength": self.hyperparameters.physics_loss_strength,
            # 폴더 이름과 무관하게 이벤트 파일만으로 Ablation 모드를 판별하기 위한 태그.
            "Policy/Physics Weight Mode Uniform": float(
                str(self.hyperparameters.physics_weight_mode).strip().lower() == "uniform"
            ),
            # 진단 게이트의 실제 수치를 TensorBoard에 고정 기록.
            "Physics/DiagnosticGate1Mps2": self.hyperparameters.physics_diag_gate_1,
            "Physics/DiagnosticGate2Mps2": self.hyperparameters.physics_diag_gate_2,
            "Physics/DiagnosticGate3Mps2": self.hyperparameters.physics_diag_gate_3,
        }

        # PPO도 strength=0인 경우 동일한 위험 진단을 기록한다.
        # PPO YAML에 속도 스케일을 빠뜨리면 0으로 채워 비교를 왜곡하지 않고
        # 관련 태그를 생략하며 최초 한 번 경고한다.
        if phys_diag.get("available", False):
            update_stats.update({
                "Losses/Physics Valid Fraction": phys_diag["valid_fraction"],
                "Losses/Physics Feas Fire Rate": phys_diag["fire_rate"],
                "Losses/Physics Feas Mean Excess": phys_diag["mean_excess"],
                "Physics/ActiveRate": phys_diag["active_rate"],
                "Physics/LossActiveRate": phys_diag["loss_active_rate"],
                "Physics/MeanWeight": phys_diag["mean_weight"],
                "Physics/MeanAReq": phys_diag["mean_a_req"],
                "Physics/P95AReq": phys_diag["p95_a_req"],
                "Physics/FireRate_Common1": phys_diag["fire_rate_common_1"],
                "Physics/FireRate_Common2": phys_diag["fire_rate_common_2"],
                "Physics/FireRate_Common3": phys_diag["fire_rate_common_3"],
                "Physics/ActiveRate_Common1": phys_diag["active_rate_common_1"],
                "Physics/ActiveRate_Common2": phys_diag["active_rate_common_2"],
                "Physics/ActiveRate_Common3": phys_diag["active_rate_common_3"],
            })
            for i in (1, 2, 3):
                positive_key = f"positive_throttle_common_{i}"
                mean_key = f"mean_throttle_common_{i}"
                if positive_key in phys_diag:
                    update_stats[f"Physics/PositiveThrottleGivenRisk_Common{i}"] = phys_diag[positive_key]
                    update_stats[f"Physics/MeanThrottleGivenRisk_Common{i}"] = phys_diag[mean_key]
            for tag, key in (
                ("Physics/PositiveThrottleGivenRisk", "positive_throttle_given_risk"),
                ("Physics/MeanThrottleGivenRisk", "mean_throttle_given_risk"),
                ("Policy/ActionClipRate", "clip_rate_all"),
                ("Policy/SteeringClipRate", "clip_rate_steering"),
                ("Policy/ThrottleClipRate", "clip_rate_throttle"),
            ):
                if key in phys_diag:
                    update_stats[tag] = phys_diag[key]

        update_stats.update(self._get_sigma_diagnostics())

        return update_stats

    def get_modules(self):
        modules = {
            "Optimizer:value_optimizer": self.optimizer,
            "Optimizer:critic": self._critic,
        }
        for reward_provider in self.reward_signals.values():
            modules.update(reward_provider.get_modules())
        return modules