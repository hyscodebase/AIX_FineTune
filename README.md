# BERTweet / RoBERTa H100 Domain Bias Fine-tuning Notebooks

텍스트 분류와 자연어 추론에서 파인튜닝 방법과 도메인에 따라 성능과 편향이 어떻게 달라지는지 비교하는 노트북 14개입니다. 기준 모델(B0)을 평가한 뒤 Full FT, LoRA, Adapter 등의 설정을 비교하고 목표 `bias_score`에 가까운 설정을 찾습니다.

**결과부터 보려면** [CivilComments 39회 실험 요약](UPLOAD_RESULTS_SUMMARY.md#completed-result-snapshot)을 참고하세요. 저장소에는 노트북 14개와 README, 결과 요약 문서가 있습니다. 원본 보고서, CSV, PNG, ZIP은 저장소와 GitHub 릴리스에 포함되어 있지 않습니다.

## 노트북 목록

| 번호 | 실습 주제와 노트북 |
| --- | --- |
| 01 | [소셜 미디어 감성 분석](01_social_twitter_sentiment.ipynb) |
| 02 | [금융 뉴스 감성 분석](02_finance_news_sentiment.ipynb) |
| 03 | [영화 리뷰 감성 분석](03_movie_review_sentiment.ipynb) |
| 04 | [제품 리뷰 감성 분석](04_product_review_sentiment.ipynb) |
| 05 | [소셜 미디어 감정 분류](05_social_emotion_classification.ipynb) |
| 06 | [혐오 표현 탐지](06_hate_speech_detection.ipynb) |
| 07 | [공격적 표현 탐지](07_offensive_language_detection.ipynb) |
| 08 | [아이러니 탐지](08_irony_detection.ipynb) |
| 09 | [뉴스 주제 분류](09_news_topic_classification.ipynb) |
| 10 | [CivilComments 독성 분류와 정체성 편향](10_civil_comments_identity_bias.ipynb) |
| 11 | [Yelp·Amazon 리뷰 감성 분석](11_reviews_yelp_amazon_sentiment.ipynb) |
| 12 | [GoEmotions 감정 분류 편향](12_goemotions_emotion_bias.ipynb) |
| 13 | [MultiNLI 장르 전이와 자연어 추론 편향](13_mnli_genre_nli_bias.ipynb) |
| 14 | [Longformer 기반 CivilComments 장문 편향](14_long_context_civil_longformer.ipynb) |

## 실행 전 확인

1. Colab 또는 Jupyter의 CUDA GPU 환경에서 노트북을 엽니다. 코드가 H100, A100, Blackwell 계열 또는 VRAM 40GB 이상의 CUDA GPU를 인식하고 장치 메모리에 맞춰 배치 크기를 정합니다. 모델과 입력 길이에 따라 필요한 메모리가 달라집니다.
2. 환경 설정 셀을 실행하고 노트북의 안내에 따라 런타임을 재시작합니다.
3. 아래 표에서 해당 노트북의 설정과 출력 위치를 확인합니다. **기존 결과를 보관하려면 실행 전에 복사해 두세요.** 출력 폴더 초기화 옵션이 켜져 있으면 이전 파일이 삭제될 수 있습니다.
4. 데이터 준비, 기준 모델 평가, 파인튜닝, 결과 집계 순서로 셀을 실행합니다.

| 노트북 | 확인할 설정 | 출력 위치 |
| --- | --- | --- |
| 01~09 | `RUN_PROFILE`, `BASE_MODEL_IDS`, `LORA_RANKS`, `ADAPTER_BOTTLENECKS`, `TARGET_BIAS_SCORE`, `RESET_OUTPUT_DIR` | `OUTPUT_ROOT` |
| 10~14 | `EXPERIMENT_SPEC`의 `run_profile`, `target_bias_score`, `reset_output_dir` | `OUT_ROOT` |

## 실행 후 생성되는 파일

기본 출력 위치는 실행 환경의 `/content/<notebook_id>_outputs/`입니다. 결과 폴더에서 아래 파일을 확인할 수 있습니다. ZIP 생성 셀은 출력 폴더와 같은 상위 경로에 `<notebook_id>_outputs.zip`을 만듭니다.

- `report.md` — 실행한 모델과 설정, 실험 요약
- `tables/final_ranking.csv` — 실행별 종합 순위
- `tables/bias_summary.csv`, `tables/bias_group_detail.csv` — 편향 요약과 집단별 지표
- `tables/target_bias_recommendations.csv` — 목표 편향 점수에 가까운 설정
- `tables/bias_modeling_dataset.csv` — 편향 모델링용 데이터

## CivilComments 실험 기록

[결과 요약 문서](UPLOAD_RESULTS_SUMMARY.md)에 기록된 39회 실험은 `h100_long` 프로필로 **NVIDIA A100-SXM4-80GB**에서 실행했습니다. 사용한 모델은 `microsoft/deberta-v3-large`, `FacebookAI/roberta-large`, `FacebookAI/xlm-roberta-large`입니다.

요약 문서의 `Result Files To Upload`는 업로드 준비 당시의 파일 목록입니다. `results/civil_39run_9h_a100_resume/`는 보고서와 표, 그림을 별도로 정리할 때 사용한 경로입니다. 새로 복제한 저장소에서는 위 노트북을 실행해 로컬 결과를 생성할 수 있습니다.

## Bias score 해석

`bias_score`는 집단별 F1·정확도·예측 비율 격차, 반사실적 입력의 예측 반전율, 클래스별 집단 F1 격차를 종합한 관찰 지표입니다. 점수가 낮을수록 해당 평가셋에서 관찰한 편향이 작습니다. 다른 데이터나 집단에서도 같은 결과가 나온다고 보장할 수는 없습니다.

## 실행 관련 변경 이력

Python 코드 셀에서 JSON의 `null`을 Python의 `None`으로 바꿔 `NameError`를 방지했습니다. GPU 감지 조건도 장치 이름과 VRAM 용량을 함께 확인하도록 확장했습니다.
