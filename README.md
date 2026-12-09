# Knowledge Distillation for Tiny Fall-Detection CNNs

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.12-D00000?logo=keras&logoColor=white)

> **ICCC 2026** (International Conference on Convergence Content) 발표 논문의 실험 코드입니다. 논문 링크와 인용 정보는 학회 발표 후 추가합니다.

웨어러블 IMU 센서로 낙상을 감지하는 **파라미터 28~546개 규모의 초경량 CNN**에 지식 증류(KD)가 실제로 도움이 되는지, 교사 구조·교사 입력·학생 크기·교사 학습 데이터를 바꿔 가며 검증한 연구입니다.

## Overview

- **문제**: 웨어러블 기기에 올릴 수 있을 만큼 작은 모델은 성능이 불안정하다. 큰 교사 모델의 지식을 옮겨 이를 보완할 수 있는가?
- **방법**: CNN·LSTM·Transformer 교사 → TinyCNN 학생 증류. 단독 학습과 증류 학생이 fold마다 같은 초기 가중치·셔플 순서를 공유하도록 설계해 순수한 증류 효과만 짝지어 비교
- **평가**: KFall, 피험자 단위 5-fold 교차검증, 시행 단위 G-mean

```text
IMU 6축 (가속도·각속도, 100Hz) → 0.5s 윈도우 → 교사 (CNN4·CNN8·LSTM·Transformer, 6축/9축)
                                             ↓ soft label (T=2, α=0.5)
                                 학생 TinyCNN f8·f4·f2·f1 (6축) → 낙상 / 일상동작
```

## Results

학생 크기별 단독 학습과 CNN4 교사 증류 비교 (KFall, 5-fold, 시행 단위 G-mean 평균 ± 표준편차, 검증셋으로 임계값 선택)

| 학생 | 파라미터 | 단독 학습 | KD (6축 교사) | KD (9축 교사) |
|---|---:|---:|---:|---:|
| TinyCNN f8 | 546 | 0.984 ± 0.005 | 0.986 ± 0.007 | **0.989 ± 0.005** |
| TinyCNN f4 | 178 | **0.978 ± 0.008** | 0.949 ± 0.076 | 0.950 ± 0.070 |
| TinyCNN f2 | 66 | 0.892 ± 0.088 | 0.668 ± 0.390 | **0.895 ± 0.085** |
| TinyCNN f1 | 28 | **0.497 ± 0.464** | 0.334 ± 0.459 | 0.335 ± 0.462 |

- 546개 파라미터 학생은 단독 학습만으로 G-mean 0.98 이상을 달성했고, 자세 정보를 더 본 9축 교사의 증류가 가장 높았다.
- 학생이 작아질수록 증류는 일관된 이득을 주지 못했고 fold 간 편차가 커졌다. 교사와 학생의 용량 차이가 클 때 증류가 오히려 학습을 불안정하게 만들 수 있음을 확인했다.

## Experiments

| | 질문 |
|---|---|
| 0 | CNN4 교사의 증류가 TinyCNN에 효과가 있는가 |
| A | 교사 크기(CNN4·CNN8)와 학생 크기에 따라 효과가 달라지는가 |
| B·D | 교사에게만 자세 정보(9축)를 주면 학생 크기별로 도움이 되는가 |
| C·E | 다른 데이터셋(SisFall)으로 학습한 교사가 도움이 되는가, 학습 피험자가 적을 때는 어떤가 |
| F | 시퀀스 교사(LSTM·Transformer)는 CNN 교사보다 나은가 |
| G | 경량 6축 게이트를 앞에 둔 2단계 구조에서도 효과가 유지되는가 |

## Project Structure

```text
src/
├─ preprocessing/   KFall·SisFall 윈도우 생성, 피험자 분할, 정규화
├─ models/          TinyCNN·CNN4·CNN8·LSTM·Transformer, 공통 학습·증류 루프
├─ experiments/     실험별 조건 구성과 평가
├─ configs/         실험별 하이퍼파라미터 설정
├─ tests/           단위 테스트와 결과 독립 검산
└─ run*.py          실험 진입점
```

## Quick Start

```bash
pip install -r src/requirements.txt
python src/run.py --experiment 0 --prepare   # 전처리
python src/run.py --experiment 0 --full      # 5-fold 학습·평가
```

## Data

KFall 데이터셋은 연구실 내부 사용 조건에 따라 원본, 전처리 자료, 학습된 모델을 이 저장소에 포함하지 않습니다.

- KFall: Yu et al., *Frontiers in Aging Neuroscience*, 2021
- SisFall: Sucerquia et al., *Sensors*, 2017
