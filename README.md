# SDI Sludge Density Index — 활성슬러지 지표 분석

![SVI·SDI·MLSS 기반 활성슬러지 지표 분석](./assets/images/sdi_project_overview_ko.png)

[상세 문서 보기](./docs/PROJECT_INTRO.md)

## 수처리 지표와 AI 용어 구분

수질·폐수처리 분야에서 `ml` 또는 `ML`이라는 표현은 문맥에 따라 서로 다른 의미를 가질 수 있다.

첫째, `mL`은 부피 단위인 밀리리터를 의미하며, 슬러지 용적(SV), SVI 계산, 침강 시험 등에서 사용된다.
둘째, `MLSS`는 Mixed Liquor Suspended Solids의 약어로, 포기조 또는 생물반응조 내 혼합액의 부유고형물 농도를 의미한다.
셋째, `ML`은 Machine Learning의 약어로, 하수처리장 운영 데이터와 슬러지 발생량 데이터를 기반으로 예측 모델을 구축하는 기술을 의미한다.
넷째, `DL`은 Deep Learning의 약어로, 머신러닝의 하위 분야이며 시계열 수질 데이터, 운전 기록, 슬러지 발생량 데이터를 학습하여 예측 또는 이상징후 탐지에 활용할 수 있다.

따라서 본 프로젝트에서는 수처리 지표로서의 `mL`, `MLSS`, `SV`, `SVI`, `SDI`와 인공지능 기술로서의 `ML`, `DL`을 명확히 구분하여 설명한다.

## 주요 수처리 및 슬러지 지표

| 지표 | 전체 명칭 | 단위 | 의미 |
|---|---|---|---|
| MLSS | Mixed Liquor Suspended Solids | mg/L 또는 g/m³ | 포기조 또는 생물반응조 내 혼합액의 부유고형물 농도 |
| SV | Sludge Volume | mL/L | 1L 메스실린더에서 30분 침전 후 가라앉은 슬러지 부피 |
| SVI | Sludge Volume Index | mL/g | 슬러지 1g이 차지하는 침강 부피 |
| SDI | Sludge Density Index | g/100mL | SVI를 기반으로 계산되는 슬러지 밀도 지표 |

### MLSS

MLSS는 Mixed Liquor Suspended Solids의 약어이며, 포기조 또는 생물반응조 내 혼합액에 포함된 부유고형물 농도를 의미한다.
활성슬러지 공정에서 MLSS는 미생물량과 처리능을 간접적으로 보여주는 핵심 운전 지표로 활용된다.

### SV

SV는 Sludge Volume의 약어이며, 활성슬러지 혼합액 1,000mL를 메스실린더에 넣고 일반적으로 30분 동안 침전시킨 후 가라앉은 슬러지의 부피를 의미한다.
보통 mL/L 단위로 표현한다.

### SVI

SVI는 Sludge Volume Index의 약어이며, 침전 후 슬러지 1g이 차지하는 부피를 나타낸다.
일반적으로 다음과 같이 계산한다.

```text
SVI = SV / MLSS
```

단, 계산 시 MLSS는 g/L 단위로 변환해서 사용해야 한다.

예를 들어 SV가 mL/L이고 MLSS가 g/L이면 다음과 같이 해석한다.

```text
SVI(mL/g) = SV(mL/L) / MLSS(g/L)
```

SVI는 활성슬러지의 침강성 및 벌킹 가능성을 판단하는 데 활용된다.
일반적인 참고 범위로 50~150 mL/g 수준이 자주 언급되지만, 실제 해석은 공정 조건, MLSS, 유입 부하, 폭기 조건, 미생물 상태에 따라 달라질 수 있으므로 단독 판단은 피해야 한다.

### SDI

SDI는 Sludge Density Index의 약어이며, SVI와 반대로 슬러지의 밀도 또는 조밀도를 해석하기 위한 지표로 사용할 수 있다.
계산식은 다음과 같다.

```text
SDI = 100 / SVI
```

SVI가 높아질수록 SDI는 낮아지고, SVI가 낮아질수록 SDI는 높아진다.
따라서 SDI가 높다는 것은 동일 부피 안에 상대적으로 더 조밀한 슬러지 상태를 의미할 수 있다.
단, SDI 역시 단독 판단 지표가 아니며 MLSS, DO, ORP, 반송률, 폭기량, 유입 부하와 함께 종합적으로 해석해야 한다.

## 계산 공식

```text
SVI(mL/g) = SV(mL/L) / MLSS(g/L)
```

```text
SDI(g/100mL) = 100 / SVI
```

MLSS가 mg/L 단위로 주어진 경우 g/L로 변환해야 한다.

```text
MLSS(g/L) = MLSS(mg/L) / 1000
```

따라서 전체 계산 흐름은 다음과 같다.

```text
MLSS(mg/L)
    ↓ 단위 변환
MLSS(g/L)
    ↓ SV와 함께 계산
SVI = SV / MLSS(g/L)
    ↓ SVI 기반 계산
SDI = 100 / SVI
```

## ML/DL 기반 슬러지 발생량 예측 확장 가능성

본 프로젝트는 기본적으로 SVI, SDI, MLSS, SV와 같은 활성슬러지 지표를 정리하고 계산하는 기초 분석 프로젝트이다.
그러나 향후 하수처리장 운영 데이터가 확보된다면 Machine Learning과 Deep Learning을 활용하여 슬러지 발생량 예측, 약품 투입량 예측, 이상징후 탐지 모델로 확장할 수 있다.

### Machine Learning 활용 예시

* 과거 유입수 수질 데이터 기반 슬러지 발생량 예측
* MLSS, SV, SVI, SDI와 슬러지 반출량 간 관계 분석
* 소석회 또는 응집제 투입량 예측
* Random Forest, XGBoost, Linear Regression 기반 예측 모델 비교

### Deep Learning 활용 예시

* 시계열 운전 데이터를 활용한 슬러지 발생량 예측
* LSTM, GRU, Bi-LSTM 기반 장기 운전 패턴 학습
* 수질 빅데이터와 운전 기록 기반 이상징후 탐지
* 센서 데이터 변화에 따른 슬러지 침강성 악화 가능성 예측

단, 실제 데이터가 없는 상태에서는 성능 수치나 예측 정확도를 임의로 작성하지 않는다.
본 프로젝트에서는 "AI 모델 구현 완료"가 아니라 "AI 예측 모델로 확장 가능한 지표 분석 기반 프로젝트"로 표현한다.

## GPU 기반 ML/DL 확장 환경

본 프로젝트의 기본 SVI/SDI 계산 기능은 CPU 환경에서도 수행 가능하다.  
그러나 향후 슬러지 발생량 예측, 수질 이상징후 탐지, 시계열 운전 데이터 기반 Deep Learning 모델로 확장할 경우, 학습 환경은 NVIDIA GeForce RTX 3050 GPU를 기준으로 구성한다.

- GPU: NVIDIA GeForce RTX 3050
- CUDA 기반 GPU Acceleration 사용
- PyTorch 기반 ML/DL 모델 확장 고려
- RTX 3050의 VRAM 한계를 고려한 경량 모델 구성
- 대형 Transformer 또는 과도한 딥러닝 모델 사용 금지
- LSTM, GRU, Bi-LSTM, MLP, XGBoost 비교 실험 가능
- batch size는 16부터 시작하고, CUDA out of memory 발생 시 8로 낮춘다.
- hidden size는 64를 기본값으로 사용하고, 필요 시 32 또는 128을 비교한다.
- sequence length는 최근 24시간 데이터를 기본으로 하며, 48시간 또는 72시간은 메모리 사용량 확인 후 확장한다.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected device:", device)

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    if "RTX 3050" not in torch.cuda.get_device_name(0):
        print("Warning: This project is designed for NVIDIA GeForce RTX 3050. Please verify the GPU environment.")
else:
    print("CUDA is not available. Please check NVIDIA driver, CUDA, and PyTorch installation.")
```

```yaml
hardware:
  gpu: NVIDIA GeForce RTX 3050
  device: cuda
  mixed_precision: true

ml_dl_extension:
  task:
    - sludge_production_prediction
    - abnormal_condition_detection
    - time_series_forecasting

model_candidates:
  - LinearRegression
  - RandomForest
  - XGBoost
  - MLP
  - LSTM
  - GRU
  - BiLSTM

training:
  batch_size: 16
  fallback_batch_size: 8
  hidden_size: 64
  sequence_length: 24
  learning_rate: 0.001
  optimizer: Adam
  loss_function: MSELoss
  early_stopping_patience: 10
```

단순 SVI/SDI 계산은 GPU가 필요하지 않다.  
GPU는 슬러지 발생량 예측, 시계열 수질 데이터 학습, 이상징후 탐지와 같은 ML/DL 확장 단계에서 사용한다.  
실제 데이터와 학습 결과가 없는 상태에서 성능 수치, 정확도, RMSE, MAE, R² 값을 임의로 작성하지 않는다.

## 예시 데이터 기반 모델 실행 결과

아래 결과는 `src/ml_dl_demo.py`를 합성 예시 데이터로 학습·실행한 결과이며, 실제 운영 성능이 아니다.

### RandomForest

![RandomForest 실행 결과](./assets/images/result_01_randomforest.png)

### XGBoost

![XGBoost 실행 결과](./assets/images/result_02_xgboost.png)

### LSTM

![LSTM 실행 결과](./assets/images/result_03_lstm.png)

### Bi-LSTM

![Bi-LSTM 실행 결과](./assets/images/result_04_bilstm.png)
