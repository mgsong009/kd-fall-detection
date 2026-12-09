# 낙상 감지를 위한 초경량 CNN 지식 증류 실험

웨어러블 IMU 센서(가속도·각속도) 데이터로 낙상을 감지하는 **수백 개 파라미터 규모의 초경량 CNN 학생 모델**을, 더 큰 교사 모델의 지식 증류(Knowledge Distillation)로 얼마나 개선할 수 있는지 조사한 연구 코드입니다. 교사 구조, 학생 크기, 교사 입력 채널, 교사 학습 데이터셋을 바꿔 가며 7개 실험(0, A~G)을 같은 분할·초기값·학습 순서로 짝지어 비교합니다.

> Knowledge distillation from CNN / LSTM / Transformer teachers into tiny (28–546 parameter) CNN students for wearable fall detection, evaluated with subject-wise 5-fold cross-validation on KFall.

## 핵심 내용

- **데이터**: KFall(학습·평가), SisFall(교차 데이터셋 교사 학습)
- **입력**: 0.5초(50샘플) 윈도우, 0.1초 이동. 학생은 항상 가속도·각속도 6축, 일부 교사는 자세 정보(roll sin·cos, pitch)를 더한 9채널
- **분할**: 피험자 단위 5-fold, 학습 피험자의 15%를 검증용으로 분리. 정규화 통계는 학습 윈도우로만 계산
- **증류 손실**: Focal loss(hard) + 온도 T=2 KL divergence(soft), α=0.5, T² 스케일
- **평가**: 윈도우·시행 단위 민감도·특이도·G-mean. 고정 임계값 0.5와 검증 G-mean으로 고른 임계값을 각각 보고
- **공정한 비교**: 단독 학습과 증류 학생이 fold마다 같은 초기 가중치, 같은 셔플 순서를 공유해 짝지은 차이(paired difference)로 비교

## 모델

| 모델 | 역할 | 비고 |
|---|---|---|
| TinyCNN f8 / f4 / f2 / f1 | 학생 | 필터 수 8·4·2·1, 파라미터 546·178·66·28 |
| CNN4 | 교사 | 4층 temporal CNN, 필터 128, 파라미터 152,578 |
| CNN8 | 교사 | 8층 temporal CNN, 필터 64, 파라미터 89,858 |
| LSTM, Transformer | 교사 | 실험 F의 시퀀스 교사 |

## 실험 구성

| 실험 | 질문 | 교사 | 학생 |
|---|---|---|---|
| 0 | 증류가 TinyCNN에 효과가 있는가 | CNN4 (KFall 6축) | f8 |
| A | 교사 크기와 학생 크기에 따라 효과가 어떻게 달라지는가 | CNN4, CNN8 | f8, f4, f2, f1 |
| B | 교사에게만 자세 정보(9채널)를 주면 도움이 되는가 | CNN4 6축 / 9채널 | f8 |
| C | 다른 데이터셋(SisFall)으로 학습한 교사가 학습 피험자 수가 적을 때 도움이 되는가 | CNN4 (SisFall) | f8, 학습 피험자 1·2·4·8·전체 |
| D | 9채널 교사의 효과가 학생 크기에 따라 어떻게 변하는가 (B의 후속 탐색) | CNN4 6축 / 9채널 | f8, f4, f2, f1 |
| E | SisFall로 학습한 6축·9채널 교사의 효과 | CNN4 (SisFall) 6축 / 9채널 | f8, f4, f2 |
| F | 시퀀스 교사(LSTM, Transformer)의 효과 | LSTM·Transformer 6축 / 9채널 | f8 |
| G | 가속도 범위·각속도 최댓값 기반 6축 게이트를 앞에 둔 2단계 구조에서의 증류 효과 | CNN4 6축 / 9채널 | f8, f4, f2 |

## 폴더 구조

```text
Code_R2/
├─ run.py             # 실험 0·A·B 진입점 (전처리 → 작은 실행 → 본 실행)
├─ run_c.py ~ run_g.py # 실험 C~G 진입점
├─ preprocessing/     # KFall·SisFall 로딩, 윈도우 생성, 피험자 분할, 정규화, 6축 게이트
├─ models/            # TinyCNN, CNN4, CNN8, LSTM·Transformer 교사, 공통 학습·증류 루프(base.py)
├─ experiments/       # 실험별 조건 구성, 공통 초기값, 교사 확률 캐시, 평가·집계
├─ configs/           # 실험별 설정 JSON (하이퍼파라미터, 분할, 조건)
├─ monitor/           # 학습 진행 상황을 보여주는 로컬 웹 화면
└─ tests/             # 단위 테스트(test_*)와 실행 결과 독립 검산(verify_*)
```

## 실행 방법

Python 3.10, TensorFlow 2.21, Keras 3.12, CPU 환경에서 작성했습니다.

```bash
pip install -r Code_R2/requirements.txt      # 실험 0·A·B·D·F·G
pip install -r Code_R2/requirements_c.txt    # SisFall을 쓰는 실험 C·E (SciPy 추가)
```

데이터셋은 저장소 밖 `01_Dataset/KFall/{sensor_data_new,label_data_new}`에 둡니다. 모든 명령은 저장소 루트에서 실행합니다.

```bash
# 1) 원본 검사·전처리 (학습하지 않음)
python -B Code_R2/run.py --experiment 0 --prepare --prepared-dir Code_R2/results/preprocessing/kfall_current

# 2) 작은 실행: fold0, 일부 윈도우, 2 epoch로 전체 파이프라인 확인
python -B Code_R2/run.py --experiment 0 --smoke --prepared-dir Code_R2/results/preprocessing/kfall_current

# 3) 작은 실행 결과 독립 검산
python -B Code_R2/tests/verify_experiment_0.py <작은 실행 폴더>

# 4) 본 실행: 5-fold 전체
python -B Code_R2/run.py --experiment 0 --full --prepared-dir Code_R2/results/preprocessing/kfall_current
```

실험 A·B의 본 실행은 같은 코드·설정·환경으로 검산을 통과한 작은 실행(`--smoke-report`)이 있어야 시작됩니다. 실험 C~G는 `run_c.py` ~ `run_g.py`를 같은 순서(`--prepare`, `--smoke`, `--full`)로 사용합니다. 결과는 `Code_R2/results/<실험>/<실행 ID>/`에 fold별 결과, `results_fixed.csv`, `results_selected.csv`, `summary.csv`, `paired_differences.csv`로 저장됩니다.

## 재현성 장치

- 실행마다 설정·소스 코드·전처리 자료·패키지 버전의 해시를 `identity.json`으로 기록하고, 다르면 재개나 재사용을 거부합니다.
- 완료된 모델은 파일 해시로 확인한 뒤 건너뛰고, 중단된 모델은 같은 초기 상태에서 다시 학습합니다.
- `tests/verify_*.py`는 저장된 예측과 임계값으로 모든 지표를 다시 계산해 결과 CSV와 대조합니다.

## 데이터와 결과물에 대하여

KFall 데이터셋은 연구실 내부에서만 사용할 수 있어 이 저장소에 원본, 전처리 자료, 학습된 모델, 예측 결과를 포함하지 않습니다. 코드를 실행하려면 각 데이터셋을 정식 경로로 받아야 합니다.

- KFall: Yu et al., *KFall: A Comprehensive Motion Dataset to Detect Pre-impact Fall for the Elderly Based on Wearable Inertial Sensors*, Frontiers in Aging Neuroscience, 2021.
- SisFall: Sucerquia et al., *SisFall: A Fall and Movement Dataset*, Sensors, 2017.
