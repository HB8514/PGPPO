사사문구: 본 연구는 과학기술정보통신부 및 정보통신기획평가원의 AI최고급신진연구자지원(AI스타펠로우십지원) 사업의 지원을 받아 수행된 연구 결과임 (IITP-2026-RS-2026-25615817)

# PGPPO: Physics-Guided Proximal Policy Optimization

Unity ML-Agents 기반 자율주행 제어를 위한 물리 유도 강화학습(Physics-Guided Reinforcement Learning) 연구 프로젝트입니다. 차량 속도와 조향 행동으로부터 요구 횡가속도를 추정하고, 이를 이용한 선택적 정책 정규화를 PPO 학습에 적용합니다.

기존 PPO, Uniform Regularization, PGPPO의 학습 및 비교 평가를 지원하며, 동일 관측에 대한 정책 행동 비교를 위한 관측 기록 기능을 포함합니다.

> **재현 환경 정리 중:** 아래 설치 버전은 기존 PINN_PPO 저장소의 기록을 기준으로 작성했습니다. 최신 프로젝트의 `ProjectVersion.txt`, `manifest.json`, `requirements.txt`, 실제 YAML 및 Unity Inspector 설정과 대조한 뒤 최종 확정해야 합니다. 예시 경로는 실제 파일명으로 변경하여 사용하십시오.

## 1. 연구 개요

고속 주행 또는 복잡한 곡선 구간에서 차량의 전진 속도와 조향 행동 조합은 큰 횡가속도를 요구할 수 있습니다. PGPPO는 해당 요구량을 기반으로 위험한 상황에서 양의 스로틀을 선택하는 경향을 줄이도록 정책을 유도합니다.

- 운동학적 자전거 모델(Kinematic Bicycle Model)을 사용하여 요구 횡가속도를 추정합니다.
- 물리적 임계값을 초과한 전진 주행 샘플의 양의 스로틀에 선택적으로 보조 손실을 적용합니다.
- PPO의 기존 보상 설계에 별도의 물리 페널티를 추가하는 대신 학습 중 정책 목적함수에 정규화 항을 결합합니다.
- 추론 시 별도의 물리 손실 계산이나 PGPPO 전용 행동 수정 없이 학습된 정책으로 주행합니다.

## 2. 알고리즘

전진 속도를 $v_x$, 정규화 조향 명령을 $u_s$, 최대 조향각을 $\delta_{\max}$, 축거를 $L$이라 하면 요구 횡가속도는 다음과 같습니다.

$$
a_{\mathrm{req}} = \frac{v_x^2}{L}\left|\tan(u_s\delta_{\max})\right|.
$$

위험 초과도는 다음과 같이 계산합니다.

$$
d = \max\left(0, \frac{a_{\mathrm{req}}}{a_{\mathrm{soft}}}-1\right).
$$

$a_{\mathrm{soft}}$는 물리 정규화용 임계값입니다. 실제 측정 횡가속도나 안전성 보장 한계와 동일한 개념은 아닙니다.

전진 유효 샘플 마스크를 $m$, 환경에 전달된 스로틀 명령을 $u_{th}$라 할 때 PGPPO의 가중치는 다음과 같습니다.

$$
w = \mathrm{sg}\left(m\,d\,\max(0,u_{th})\right).
$$

$\mathrm{sg}$는 stop-gradient 연산입니다. 보조 손실은 전진 유효 샘플 수 $N_{\mathrm{valid}}$를 기준으로 정규화하며, 원시 스로틀 행동 0에 대한 정책 로그확률밀도를 이용합니다.

$$
\mathcal L_{\mathrm{phys}}
= -\frac{\sum_t w_t\log\pi_\theta^{th}(0\mid o_t)}
{\max(1,N_{\mathrm{valid}})}.
$$

전체 최소화 목적함수는 다음과 같습니다.

$$
\mathcal L_{\mathrm{total}}
=\mathcal L_{\mathrm{PPO,policy}}
+0.5\mathcal L_{\mathrm{value}}
-\beta\mathcal H
+\lambda_{\mathrm{eff}}\mathcal L_{\mathrm{phys}}.
$$

물리 손실의 gradient는 스로틀 정책의 로그확률 경로를 통해 전달됩니다. 가중치 산출용 주행 행동 및 관측은 역전파 대상이 아닙니다. 물리 손실 강도는 warm-up 동안 선형 증가할 수 있습니다.

### 비교 알고리즘

| 방법 | 물리 손실 강도 | 가중치 |
| --- | --- | --- |
| PPO | 0 | 물리 보조 손실 비활성 |
| Uniform Regularization | 양수 | 전진 유효 샘플의 양의 스로틀에 적용 |
| PGPPO | 양수 | 요구 횡가속도 초과도를 추가로 반영 |

Uniform은 양의 스로틀 크기를 반영하지만, 요구 횡가속도에 따른 위험 가중을 사용하지 않습니다.

## 3. 실험 환경

연구 실험은 20, 40, 60 km/h 조건을 대상으로 하며, 학습에 사용한 트랙과 미학습 트랙의 평가를 구분합니다.

| 구성 | 내용 |
| --- | --- |
| 시뮬레이터 | Unity + ML-Agents |
| 정책 | PPO 기반 연속 행동 정책 |
| 시각 관측 | 84 × 84 grayscale camera observation |
| 벡터 관측 | 5차원 |
| 연속 행동 | 2차원 (steering, throttle) |
| 학습 트랙 | T1, T2, T3 |
| 미학습 트랙 | T4 |

트랙별 실제 씬 파일명, 누적 곡률, 차량 설정, seed 목록 및 학습/평가 횟수는 최종 실험 설정을 확인한 후 명시합니다.

### 벡터 관측

| 인덱스 (0-based) | 관측값 |
| --- | --- |
| 0 | 정규화 전진 속도 |
| 1 | 정규화 횡방향 속도 |
| 2 | 정규화 yaw rate |
| 3 | 이전 조향 명령 |
| 4 | 이전 스로틀 명령 |

속도와 yaw rate의 정규화 값은 [-1, 1] 범위에 제한됩니다. 이전 행동은 CarAgent에 전달된 환경 행동입니다. 행동 0은 조향, 행동 1은 스로틀입니다. 최신 optimizer는 ML-Agents release_22의 원시 Gaussian 행동을 `clip(raw, -3, 3) / 3`으로 변환하는 설정에 의존합니다.

## 4. 개발 환경

기존 저장소에 기록된 설치 환경입니다. 최신 로컬 버전과의 일치 여부는 최종 확인이 필요합니다.

| 항목 | 버전 |
| --- | --- |
| Unity Editor | 2023.2.22f1 |
| Unity ML-Agents Package | 3.0.0 |
| Python | 3.10.12 |
| ML-Agents (Python) | 1.1.0 (release_22) |
| ML-Agents Envs | 1.1.0 |
| PyTorch | 2.2.1+cu121 |
| ONNX | 1.15.0 |
| setuptools | 80.9.0 |

NVIDIA GPU 및 호환 드라이버 사용을 권장합니다. CPU 환경에서는 PyTorch 설치와 실행 설정을 환경에 맞게 조정해야 합니다.

## 5. Repository 구조

아래는 구성 예정인 루트 구조입니다.

```text
PGPPO/
├── Assets/                  # Unity 씬, 에이전트, 차량, 필요한 리소스 및 .meta
├── Packages/                # Unity 패키지 설정
├── ProjectSettings/         # Unity 프로젝트 설정
├── ml-agents-release_22/    # 수정한 ML-Agents 소스와 라이선스
├── config/                  # PPO 및 PGPPO 학습 설정 (실제 파일 확인 필요)
├── config_uniform/          # Uniform regularization 학습 설정
├── scripts/                 # 검토된 학습·평가·분석 스크립트
├── .gitattributes
├── .gitignore
├── requirements.txt
└── README.md
```

핵심 구현 파일:

| 파일 | 주요 기능 |
| --- | --- |
| `optimizer_torch.py` | PPO optimizer, PGPPO/Uniform 정규화 손실, 공통 위험 진단 |
| `CarAgent.cs` | 차량 관측·행동, 보상·에피소드 종료, 주행 통계 |
| `EvaluationManager.cs` | 고정 Academy-step 평가 및 CSV 저장 |
| `DecisionObservationCapture.cs` | 동일 관측 정책 비교용 카메라 및 5차원 벡터 저장 |

Unity 소스의 실제 하위 경로는 프로젝트 내 파일 위치를 확인해야 합니다.

## 6. 프로젝트 설치

### 6.1 Repository clone

저장소 생성 후 접근 권한이 있는 계정으로 실행합니다.

```bash
git clone https://github.com/HB8514/PGPPO.git
cd PGPPO
```

Git LFS로 관리되는 파일이 있다면 Git LFS를 설치한 뒤 `git lfs install`, `git lfs pull`을 실행합니다.

### 6.2 Python 가상환경 생성

```bash
conda create -n pgppo python=3.10.12
conda activate pgppo
```

### 6.3 Python 패키지 설치

저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements.txt
```

최신 requirements에 다음 editable 항목이 포함되었는지 확인합니다.

```text
-e ./ml-agents-release_22/ml-agents
-e ./ml-agents-release_22/ml-agents-envs
```

누락된 경우에만 아래와 같이 설치합니다.

```bash
python -m pip install -e ./ml-agents-release_22/ml-agents
python -m pip install -e ./ml-agents-release_22/ml-agents-envs
```

### 6.4 설치 확인

```bash
python -m pip show mlagents
python -m pip show mlagents-envs
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import mlagents.trainers.ppo.optimizer_torch as opt; print(opt.__file__)"
mlagents-learn --help
```

optimizer 출력 경로가 현재 프로젝트의 수정된 ML-Agents 소스를 가리켜야 합니다.

### 6.5 Unity 프로젝트 열기

1. Unity Hub에서 프로젝트 루트 폴더를 추가합니다.
2. 프로젝트에 맞는 Unity Editor 버전으로 실행합니다.
3. Package Manager에서 ML-Agents 연결을 확인합니다.
4. 연결이 누락된 경우 **Add package from disk**로 `ml-agents-release_22/com.unity.ml-agents/package.json`을 선택합니다.
5. Unity UI 등 프로젝트에 필요한 패키지의 설치 상태와 Console의 컴파일 오류를 확인합니다.

외부 Asset Store 리소스 및 사용자 데모는 재배포 권한에 따라 별도 설치가 필요할 수 있습니다. 학습 YAML에 Behavioral Cloning 또는 GAIL이 포함되어 있으면 실제 데모 파일 경로를 설정해야 합니다.

## 7. 학습 설정 및 실행

### 7.1 물리 손실 설정

아래는 PGPPO의 예시 설정입니다. 실제 YAML의 전체 PPO 하이퍼파라미터를 유지하며, `hyperparameters` 아래에 해당 값을 배치합니다.

```yaml
physics_loss_strength: 0.1
physics_weight_mode: pgppo
physics_warmup_steps: 100000
physics_feas_a_soft: 10.0
physics_velocity_scale_mps: 16.66667
physics_wheel_base: 3.102
physics_max_steer_angle_deg: 30.0
physics_diag_gate_1: 5.0
physics_diag_gate_2: 10.0
physics_diag_gate_3: 15.0
```

위 예시의 속도 스케일은 60 km/h 조건입니다. 실제 Unity의 `velocityObservationScaleMps`와 반드시 일치시켜야 합니다.

| 주행 조건 | 속도 정규화 예시 (m/s) |
| --- | ---: |
| 20 km/h | 5.55556 |
| 40 km/h | 11.11111 |
| 60 km/h | 16.66667 |

- **PPO**: `physics_loss_strength: 0.0`.
- **Uniform**: 양의 `physics_loss_strength`, `physics_weight_mode: uniform`.
- **PGPPO**: 양의 `physics_loss_strength`, `physics_weight_mode: pgppo`.

동일한 비교 실험에서는 데이터, 학습 조건 및 공통 진단 임계값을 일관되게 설정합니다. 특히 PPO에서도 속도 스케일을 올바르게 설정해야 공통 위험 진단을 기록할 수 있습니다.

### 7.2 Unity Editor에서 학습

학습할 조건의 실제 YAML을 확인하고 실행합니다. 아래 `config/Track1/Velocity_20/Gate10/L01.yaml`은 예시 경로입니다.

```bash
mlagents-learn config/Track1/Velocity_20/Gate10/L01.yaml --run-id=PGPPO_V20_T1_G10_L01_S001 --seed=1
```

트레이너가 연결을 기다리면 해당 트랙의 Unity 씬을 열고 Play 버튼을 누릅니다. Behavior 이름, 관측 크기, 행동 수, Decision Period, 차량 속도 스케일을 YAML 및 프로젝트 설정과 교차 확인합니다.

### 7.3 Unity 빌드에서 학습

실제 실행 파일과 YAML 경로를 지정하여 실행합니다.

```bash
mlagents-learn config/Track1/Velocity_20/Gate10/L01.yaml --env=path/to/TrainingBuild.exe --run-id=PGPPO_V20_T1_G10_L01_S001 --seed=1
```

시각 관측을 제공하는 카메라가 정상 동작하는 환경에서 실행해야 합니다. 그래픽 장치를 비활성화하는 옵션은 관측 동작을 검증한 후 사용하십시오.

### 7.4 TensorBoard

```bash
tensorboard --logdir results
```

완주, 경계 접촉, 평균 속도, 횡가속도 요구량, 실제 물리 손실 적용 비율, 스로틀 정책 진단 등을 비교합니다.

## 8. 정책 평가

평가 씬에 `EvaluationManager`를 구성하고 학습된 ONNX 정책을 올바른 Behavior에 할당한 뒤 inference 환경에서 실행합니다.

- 기본 평가 예산: 50,000 Academy steps
- 기본 중간 스냅샷: 모든 에이전트의 누적 완주가 100랩에 처음 도달한 시점
- 100랩에 도달하더라도 평가를 종료하지 않고 고정 예산까지 진행
- 기본 평가 스크립트는 정책 행동이나 보상을 변경하지 않음

빌드 실행 시 지원하는 인자 예시(평가용 빌드 및 정책이 설정되었다고 가정):

```powershell
.\EvaluationBuild.exe --eval-steps 50000 --eval-target-laps 100 --eval-output ".\results\eval_example" --method PGPPO --train-seed 1 --train-track T3 --eval-track T4
```

### 저장 결과

| 파일 | 내용 |
| --- | --- |
| `Summary_Final.csv` | 고정 예산 종료 시 전체 평가 요약 |
| `AgentResults_Final.csv` | 에이전트별 결과 |
| `LapResults_Final.csv` | 완주 기록 |
| `EpisodeResults_Final.csv` | 에피소드 기록 (관련 콜백 연결 시) |
| `*_100Lap.csv` | 목표 랩 도달 시점 스냅샷 (도달한 경우) |

`Summary.csv`, `AgentResults.csv`, `LapResults.csv`는 최종 평가 호환용 파일입니다. 전체 완주 수는 모든 등록 에이전트의 합계이며, 에이전트별 완주로 해석하지 않습니다.

**현재 첨부 소스의 제한:** `CarAgent.cs`는 완주·중앙선·경계 접촉 콜백만 호출합니다. 따라서 평가 CSV의 에피소드 및 체크포인트 관련 지표는 해당 콜백을 연결하지 않으면 정의되지 않습니다. 빈 값을 0으로 해석하지 마십시오.

## 9. 동일 관측 기반 정책 비교

`DecisionObservationCapture.cs`는 카메라와 5차원 벡터 관측을 동일한 결정 시점에 기록합니다. 학습 및 일반 평가에서는 `captureEnabled`를 비활성화하고, 분석용 씬에서만 활성화합니다.

- 기본 데이터셋 ID: `V20_T1`
- 지원 ID: V20/V40/V60과 T1/T2/T3 조합
- `datasetId`, `rolloutPolicyId`, `maxSamples` 등 설정 가능
- 이미지 PNG, `observations.csv`, `metadata.txt` 저장
- 관측 차원이나 정책 행동을 변경하지 않음

분석용 빌드의 인자 예시:

```powershell
.\AnalysisBuild.exe -datasetId V60_T3 -rolloutPolicyId PPO_S001 -maxSamples 10000
```

저장된 공통 관측을 이용한 여러 정책 비교 스크립트와 실제 데이터셋 경로는 검토 후 문서화합니다.

## 10. 결과 및 재현성

실험 결과, 전체 seed 목록, 학습/평가 자동화 스크립트 및 정책 가중치 공개 범위는 실제 파일과 최종 원고를 대조한 후 추가합니다. 생성된 Unity 캐시, 빌드 실행 파일, 원시 로그, 모델 체크포인트, 대용량 원시 분석 데이터는 기본 코드 저장소와 분리하여 관리합니다.

## 11. 라이선스 및 인용

프로젝트 자체의 라이선스와 논문 인용 정보는 연구진 승인 및 최종 공개 정책에 따라 안내합니다. ML-Agents 등 외부 의존성의 기존 라이선스와 저작권 고지를 유지해야 합니다. Unity 외부 차량·트랙·텍스처·데모 등은 재배포 권한을 확인한 후 공유합니다.
