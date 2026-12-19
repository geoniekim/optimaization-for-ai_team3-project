# DU-PDHG-Net

**Deep-Unrolled PDHG Network: 학습한 32층 언롤링 PDHG와 GPU 재시작 PDHG로 LP를 tol까지 푸는 방법**

이 저장소는 두 가지를 담고 있다.

- **PDHG-Net 재현**: [PDHG-Unrolled Learning-to-Optimize Method for Large-Scale Linear Programming (Li et al., ICML 2024)](https://proceedings.mlr.press/v235/li24ce.html)의 PDHG-Net + PDLP를 IP/WA 문제에서 재현한다.
- **DU-PDHG-Net**: 32층(4 스테이지 × 8층) 언롤링 네트워크와 GPU 재시작 PDHG 정제 꼬리를 결합한 방법이다. PDHG-Net, PDLP, 학습 없는 GPU-PDHG와 **같은 tol까지 걸리는 시간**으로 비교한다.

## 저장소 구조

```
github_DU_PdHG_net/
├── models/                      # 모델 정의만 (아키텍처, 입력 특징, 출력 → 초기값)
│   ├── pdhg_net.py              #   PDHG-Net (4층, 'pagerank' / 'general' 입력 좌표)
│   ├── du_pdhg_net.py           #   DU-PDHG-Net (32층) + 학습 손실 (지도, KKT)
│   └── sparse_ops.py            #   희소 행렬 곱 (역전파용 Aᵀ를 따로 보관)
├── data/                        # 데이터 생성 코드 (설명: data/README.md)
│   ├── pagerank.py              #   PageRank LP + 정확해 라벨
│   ├── ip_wa.py                 #   IP / WA LP relaxation 생성기 (논문 App. E.2)
│   ├── dataset.py               #   LP + 라벨 파일 만들기 / 읽기 (표준 LP 형식)
│   └── make_datasets.py         #   CLI: python -m data.make_datasets --profile main
├── solvers/
│   ├── pdlp_solver.py           #   OR-Tools PDLP (CPU) 래퍼
│   └── gpu_pdhg.py              #   GPU 스케일링, KKT(=PDLP 종료 조건), 재시작 PDHG
├── training/
│   ├── train_pdhg_net.py        #   PDHG-Net 지도학습
│   └── train_du_pdhg_net.py     #   DU-PDHG-Net 3단계 학습
├── experiments/                 # 실험 노트북 (models / data / solvers / training 을 불러 쓴다)
│   ├── PDHGNet_IP_WA_PDLP.ipynb #   실험 1: PDHG-Net + PDLP, IP/WA (논문 Table 2)
│   └── DU_PDHGNet_benchmark.ipynb # 실험 2: 여섯 방법 tol 도달 시간 + 32층의 효과
├── results/<profile>/           # 실험 결과 (run_all.py 가 채운다)
│   ├── exp1_PDHGNet_IP_WA_PDLP/{figures,tables}
│   ├── exp2_DU_PDHGNet/{figures,tables}
│   ├── checkpoints/{pdhg_net,du_pdhg_net}   # 학습한 모델 (git 제외)
│   └── notebooks/               #   실행된 노트북 (출력 포함)
├── config.py                    # 프로필, seed, tol, solver 설정
├── run_all.py                   # 데이터 → 실험 1 → 실험 2 전체 실행
└── requirements.txt
```

## 설치

```bash
# Python 3.10+ / CUDA GPU 필요 (실험 2의 GPU 방법들)
pip install torch --index-url https://download.pytorch.org/whl/cu126   # 드라이버에 맞는 CUDA 빌드
pip install -r requirements.txt
```

`ortools==9.14.6206`과 `networkx==3.4.2`는 버전을 고정했다. PDLP API는 이 버전으로 검증했고, PageRank 그래프 생성 결과는 networkx 버전에 따라 달라지기 때문이다.

## 실행

```bash
python run_all.py --profile main      # 보고한 설정 (RTX 4080 SUPER 기준 약 8~10시간)
python run_all.py --profile quick     # 축소판 (약 2~3시간)
python run_all.py --profile smoke     # 전체 파이프라인 동작 확인 (약 3분)

python run_all.py --profile main --steps exp2        # 일부만
python -m data.make_datasets --profile main           # 데이터만
```

| 프로필 | task | 인스턴스 (train/valid/test) | 학습 |
|---|---|---|---|
| `smoke` | PR n=1000, IP-XS, WA-XS | 4/1/2 | PDHG-Net 3 epoch (폭 16), DU 1/1/1 epoch |
| `quick` | PR n=1000·10000, IP-S, WA-S | PR 30/5/5, IP·WA 20/3/5 | PDHG-Net 60 epoch, DU 8/10/8 epoch |
| `main` | PR n=1000·10000·100000, IP-S, WA-S | PR 90/10/10, IP·WA 45/5/10 | PDHG-Net PR 200·IP/WA 150 epoch (조기 종료), DU 30/40/30 epoch |

- `run_all.py`는 `experiments/`의 노트북을 현재 Python으로 실행한다(nbclient).
  - 실행된 노트북은 `results/<profile>/notebooks/`에 저장된다.
  - `main` 프로필이면 `experiments/`의 노트북도 출력이 들어간 버전으로 바뀐다(`--no-inplace`로 끌 수 있다).
  - 로그는 `results/<profile>/run_all.log`에 남는다.
- 모든 단계는 중단 후 다시 실행하면 이어서 한다. 데이터 파일, 학습 체크포인트(epoch 단위), 인스턴스별 벤치마크 결과를 캐시한다.
- 노트북을 직접 열어 실행해도 된다. 프로필은 환경변수 `DUPDHG_PROFILE`로 고른다(기본 `main`).

## 방법

### PDHG-Net (`models/pdhg_net.py`)

PDHG 반복을 4층으로 언롤링한 그래프 신경망이다(폭 64).

- 층의 갱신식:
  - x ← ReLU(U x − τ(c − Gᵀ U′ y))
  - y ← ReLU(V y + σ(h − 2 G W x_new + G V′ x_old))
- 입력은 변수 (lb, ub, c)와 제약 (종류 one-hot, rhs)이다. 스칼라 하나당 16채널 sin/cos 인코딩을 쓴다(논문 App. D).
- 출력 (x₀, y₀)를 PDLP의 warm start로 넘긴다.
- 학습은 정답 (x\*, y\*)에 대한 ℓ2 손실을 쓰고, task(문제 종류·크기)마다 한 모델을 학습한다.

### DU-PDHG-Net (`models/du_pdhg_net.py`)

**4 스테이지 × 8층 = 32층**이다. 스테이지 안에서는 잠재 행렬 가중치를 공유한다. 한 층은 두 흐름을 함께 갱신한다.

- **잠재 흐름 z**: PDHG-Net 층에 LayerNorm을 더한다. 매 층 잔차 [x, c−Gᵀy, bound 접촉], [y, h−Gx, 부등식 여부]를 되먹인다.
- **명시적 흐름 (x, y)**: 정확한 PDHG 한 스텝에, 잠재 흐름이 만든 크기 제한 보정을 더한다.
  - x⁺ = clip(x − τₖ(c − Gᵀy) + βₖ tanh(Pₓ zₓ))
  - y⁺ = Π(y + σₖ(h − G(x⁺ + θₖ(x⁺ − x))) + γₖ tanh(P_y z_y))
  - 스텝 크기는 τₖσₖ < 1이 되도록 매개화했다(‖G‖ ≤ 1 스케일링).
  - 초기값은 β = γ = 0이다. 그래서 학습 전에는 정확한 PDHG 32스텝과 같다.
- **출력**: 각 스테이지 8개 iterate의 softmax 가중 평균이다. 다음 스테이지는 마지막 iterate에서 시작한다.
- **좌표**: GPU 스케일링 좌표다(Ruiz 10회 + l2 + κ = ‖G‖₂ + rhs·목적 정규화, `solvers/gpu_pdhg.py`). 역변환은 정확하다.
- **학습**(`training/train_du_pdhg_net.py`):
  - A: 1 스테이지, 지도 손실
  - B: 4 스테이지로 복사한 뒤 지도 손실 + 0.1·KKT
  - C: 4 스테이지, 지도 손실 가중치를 1에서 0.1로 줄이며 KKT 손실
  - KKT 손실은 원래 좌표의 PDLP 종료 조건(primal·dual 잔차, gap)이다.
- **추론**: 32층 forward 다음에 시작점을 고른다. 후보 세 개(신경망 x·y / 신경망 x + y=0 / 0) 중 KKT가 가장 작은 곳이다. 그다음 GPU 재시작 PDHG가 tol까지 정제하고, 실패하면 PDLP warm start로 마무리한다.

## 실험

### 실험 1 — PDHG-Net + PDLP (IP / WA, `experiments/PDHGNet_IP_WA_PDLP.ipynb`)

논문 Table 2(S 크기)를 재현한다. PDLP cold start와 PDHG-Net warm start를 같은 PDLP 설정(tol 1e-4)으로 풀어 비교한다.

- 반복 수와 시간의 개선율, 수렴 곡선을 그린다.
- 진단용으로 x₀만 넘기는 경우(y₀ = 0)도 함께 잰다.

결과는 `results/main/exp1_PDHGNet_IP_WA_PDLP/`에 저장된다.

- `figures/convergence_*.png`
- `figures/table_vs_paper.png`
- `tables/table_vs_paper.csv`

### 실험 2 — DU-PDHG-Net (`experiments/DU_PDHGNet_benchmark.ipynb`)

같은 test LP를 여섯 방법으로 **같은 tol까지** 풀고, tol을 만족하는 해를 CPU로 돌려받을 때까지의 wall-clock을 잰다.

| 색 | 방법 | 초기값 | 마무리 |
|---|---|---|---|
| 회색 | PDLP | 0 | CPU PDLP |
| 빨강 | PDHG-Net + PDLP | PDHG-Net | CPU PDLP |
| 하늘색 | DU-PDHG-Net + PDLP | DU-PDHG-Net | CPU PDLP |
| 파랑 | GPU-PDHG | 0 | GPU 재시작 PDHG |
| 노랑 | PDHG-Net + GPU-PDHG | PDHG-Net | GPU 재시작 PDHG |
| 초록 | DU-PDHG-Net | DU-PDHG-Net | GPU 재시작 PDHG |

- **실험 A** `figures/time_to_tol_6methods.png`: 여섯 방법의 tol 도달 시간이다(로그 축, PDLP 대비 배수 표시).
- **실험 B** `figures/du_32layer_effect.png`: 학습된 32층의 효과다.
  - DU 시간 구성을 보여 준다.
  - 같은 GPU 꼬리가 0에서 시작할 때와 32층 출력에서 시작할 때의 반복 수를 비교한다.

**측정 규칙**

- **tol 판정**: 상대 KKT 오차 = max(primal 잔차/(1+‖bounds‖), dual 잔차/(1+‖c‖), |p−d|/(1+|p|+|d|)) ≤ tol이다.
  - OR-Tools PDLP 종료 조건과 같은 식이다. 실험 2 첫 셀에서 PDLP 해로 일치를 확인한다.
  - tol은 PageRank 1e-8, IP/WA 1e-4이다.
- **최종 해 확인**: 모든 방법의 최종 해를 같은 식으로 다시 잰다(`reached_tol`).
- **시간 범위**: 전처리, 신경망, 반복, KKT 검사, 결과 전송을 모두 포함한다. 모델 로딩과 CUDA·PDLP 첫 호출은 뺀다. GPU 방법 직전에는 GPU를 깨운다(클럭 편향 제거).

### 참고: 리팩터링 전 원본 코드의 main 결과

아래 값은 이 저장소로 정리하기 전의 원본 노트북(같은 데이터, 같은 설정)으로 잰 값이다. test 10개 평균 시간(초)이고, 모두 10/10 tol에 도달했다. 이 저장소의 `run_all.py --profile main` 결과는 `results/main/exp2_DU_PDHGNet/tables/summary.csv`에 저장된다.

| task | PDLP | PDHG-Net+PDLP | DU+PDLP | GPU-PDHG | PDHG-Net+GPU | DU-PDHG-Net |
|---|---|---|---|---|---|---|
| PR n=1,000 | 0.036 | 0.035 | 0.091 | 0.197 | 0.184 | 0.234 |
| PR n=10,000 | 0.73 | 0.49 | 1.52 | 0.33 | 0.31 | 0.38 |
| PR n=100,000 | 21.1 | 11.9 | 88.6 | 1.80 | 1.64 | 1.86 |
| IP-S | 2.49 | 2.41 | 1.67 | 0.31 | 0.64 | **0.11** |
| WA-S | 31.5 | 26.7 | 26.1 | 4.78 | 5.11 | 4.87 |

- IP-S와 WA-S에서 GPU 계열은 PDLP보다 5~22배 빠르다. 다만 대부분은 GPU 재시작 PDHG의 이득이다. 학습 없는 GPU-PDHG도 비슷한 속도를 낸다.
- 학습된 32층의 이득이 분명한 곳은 IP-S다. 32층 출력("신경망 x + y=0")이 이미 tol을 만족해 꼬리 반복이 0이었다.
- PageRank(tol 1e-8)에서는 신경망 출력이 너무 거칠다. 꼬리 반복이 줄지 않고, 그 출력을 PDLP에 그대로 넘기면(하늘색) 오히려 느려진다.

## 재현성

- 데이터는 seed로 결정된다. PageRank 인스턴스와 정답은 원본 데이터와 비트 단위로 같음을 확인했다.
- GPU 희소 연산은 실행마다 1e-9~1e-6 수준으로 결과가 달라진다. tol 1e-8 같은 엄격한 기준에서는 이 차이만으로 PDLP warm start 반복 수가 ±1~2회의 종료 검사(64회 단위)만큼 달라질 수 있다.
  - 원본 체크포인트를 이 저장소 코드로 읽어 확인했다. 같은 출력에 1e-6 잡음을 넣으면 PR n=1000의 PDHG-Net+PDLP가 896~1024회 사이로 움직였다.
  - IP/WA PDLP는 8 스레드라 반복 수가 실행마다 조금 다를 수 있다.

## 참고문헌

- B. Li, L. Yang, Y. Chen, S. Wang, H. Mao, Q. Chen, Y. Ma, A. Wang, T. Ding, J. Tang, R. Sun. *PDHG-Unrolled Learning-to-Optimize Method for Large-Scale Linear Programming.* ICML 2024.
- D. Applegate et al. *Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient* (PDLP). NeurIPS 2021.
- H. Lu, J. Yang. *cuPDLP.jl: A GPU Implementation of Restarted Primal-Dual Hybrid Gradient for Linear Programming.* 2023.
