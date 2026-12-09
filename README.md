# Comparing Teacher Models for Knowledge Distillation-Based Lightweight Fall Detection

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.12-D00000?logo=keras&logoColor=white)

> **ICCC 2026** (International Conference on Convergence Content) 논문의 실험 코드입니다.
> MuGeun Song, DongHyeon Cha, Sanghyeuk Kim, Shilei Zong, Delin Meng, Hamida Mahama, Hangil Kim, EunChang Song, Jaesoo Yoo
> 논문 링크와 인용 정보는 학회 발표 후 추가합니다.

웨어러블 낙상 감지용 경량 CNN 학생 모델에 지식 증류(KD)를 적용할 때, **교사 모델의 구조**(CNN·LSTM·Transformer)와 **교사 입력 구성**(6축·9축)이 학생 성능에 어떤 영향을 주는지 비교한 연구입니다.

## Overview

- **문제**: 웨어러블 기기는 연산 자원이 제한되어 모델이 작아야 하지만, 작은 모델은 정확도가 떨어질 수 있다. 기존 연구(PreFallKD)는 하나의 교사-학생 조합만 평가해, 교사 구조와 입력 구성의 영향은 밝혀지지 않았다.
- **방법**: 학생 구조, 데이터 분할, 초기 가중치, 평가 기준을 모두 고정하고 교사만 바꿔, 증류 학생과 증류 없이 학습한 Baseline-CNN을 짝지어 비교
- **평가**: KFall, 피험자 단위 5-fold 교차검증, 시행 단위 G-mean (검증셋에서 임계값 선택)

```text
IMU (100Hz) → 50샘플 윈도우 (stride 10)
   ├─ 교사: CNN (4층·128필터) / LSTM (48유닛) / Transformer (4-head)
   │        KD-6: 가속도·각속도 6축   KD-9: + 자세 정보 (roll sin·cos, pitch)
   │        ↓ frozen teacher의 출력 확률 (KL divergence)
   └─ 학생: Lightweight-CNN (2층·8필터, 6축 입력) ← Focal loss + KD loss
```

## Results

시행 단위 성능, 5-fold 평균 (%)

| 학습 조건 | G-mean | F1-score | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Baseline-CNN (KD 없음) | 98.35 | 98.20 | 98.72 | 97.99 |
| CNN KD-6 | 98.61 | 98.49 | 98.87 | 98.36 |
| **CNN KD-9** | **98.91** | **98.80** | **99.30** | **98.52** |
| LSTM KD-6 | 97.70 | 97.54 | 97.46 | 97.98 |
| LSTM KD-9 | 98.34 | 98.16 | 99.19 | 97.51 |
| Transformer KD-6 | 98.16 | 98.04 | 97.69 | 98.66 |
| Transformer KD-9 | 98.14 | 98.00 | 98.36 | 97.94 |

- CNN 교사로 증류한 학생만 Baseline-CNN보다 높은 G-mean을 보였고, CNN KD-9가 98.91%로 가장 높았다 (+0.56%p).
- 교사 입력에 자세 정보를 추가한 효과(KD-6 → KD-9)는 교사 구조에 따라 달랐다: CNN +0.30%p, LSTM +0.64%p, Transformer −0.02%p.

## Additional Experiments

논문 외에 같은 프레임워크로 다음 조건도 실험했습니다 (`src/experiments/`).

| | 질문 |
|---|---|
| A·D | 학생 크기(파라미터 546·178·66·28개)를 줄이면 증류 효과가 어떻게 변하는가 |
| C·E | 다른 데이터셋(SisFall)으로 학습한 교사도 도움이 되는가, 학습 피험자가 적을 때는 어떤가 |
| G | 경량 6축 게이트를 앞에 둔 2단계 구조에서도 효과가 유지되는가 |

학생이 작아질수록(178개 이하) 증류는 일관된 이득을 주지 못하고 fold 간 편차가 커졌습니다.

## Project Structure

```text
src/
├─ preprocessing/   KFall·SisFall 윈도우 생성, 피험자 분할, 정규화
├─ models/          학생 CNN, CNN·LSTM·Transformer 교사, 공통 학습·증류 루프
├─ experiments/     실험별 조건 구성과 평가
├─ configs/         실험별 하이퍼파라미터 설정
├─ tests/           단위 테스트와 결과 독립 검산
└─ run*.py          실험 진입점 (논문: CNN 교사 run.py -B, LSTM·Transformer 교사 run_f.py)
```

## Quick Start

```bash
pip install -r src/requirements.txt
python src/run.py --experiment B --prepare                          # 전처리 (6축·9축)
python src/run.py --experiment B --smoke                            # 파이프라인 점검
python src/run.py --experiment B --full --smoke-report <smoke 폴더>  # CNN KD-6·KD-9, 5-fold
```

LSTM·Transformer 교사 비교(`run_f.py`)는 같은 순서로 실행하며, 앞선 실험의 Baseline과 초기 가중치를 재사용합니다.

## Data

KFall 데이터셋은 연구실 내부 사용 조건에 따라 원본, 전처리 자료, 학습된 모델을 이 저장소에 포함하지 않습니다.

- X. Yu, J. Jang, and S. Xiong, "A Large-Scale Open Motion Dataset (KFall) and Benchmark Algorithms for Detecting Pre-impact Fall of the Elderly Using Wearable Inertial Sensors," *Frontiers in Aging Neuroscience*, 2021.
- T.H. Chi et al., "PreFallKD: Pre-Impact Fall Detection via CNN-ViT Knowledge Distillation," *ICASSP*, 2023.
