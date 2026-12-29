import pandas as pd

# 데이터셋 URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

# 컬럼명 정의_해당설명페이지참고
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# 데이터 불러오기
data = pd.read_csv(url, header=None, names=columns)

# 결측값 처리 (특정 값 "?"을 NaN으로 변환)
data.replace("?", float("nan"), inplace=True)
# 타겟값 존재(1,2,3,4) -> 존재(1)
data['target'] = data['target'].apply(lambda x: 1 if x > 0 else 0)

# 전체
print("전체:")
print(data)

# 기본 통계 분석이 다 보이게 하기 위해 설정
pd.set_option('display.max_rows', None)  # 최대 행 제한 해제
pd.set_option('display.max_columns', None)  # 최대 열 제한 해제
pd.set_option('display.width', None)  # 출력 폭 제한 해제
pd.set_option('display.max_colwidth', None)  # 컬럼 내용 길이 제한 해제

# 기본 통계 분석
print("기본 통계 분석:")
print(data.describe())

# 각 컬럼별로 고유값 확인
for column in data.columns:
    print(f"Column: {column}")
    print(data[column].unique())
    print("-" * 40)

# 각 특징별 상세 분석

# 1. 나이(age) 분석
print("\n나이 분포 분석:")
print(f"평균 나이: {data['age'].mean():.2f}")
print(f"표준편차: {data['age'].std():.2f}")
print(f"최소-최대: {data['age'].min()}-{data['age'].max()}")

# 2. 성별(sex) 분석
print("\n성별 분포:")
print(data['sex'].value_counts())
print("\n성별에 따른 심장병 발병률:")
print(pd.crosstab(data['sex'], data['target'])) #pd.crosstab(data['A'], data['B']) -> A 카테고리에 대한 B의 카테고리 빈도수를 보여줌

# 3. 콜레스테롤(chol) 분석
print("\n콜레스테롤 통계:")
print(f"평균: {data['chol'].mean():.2f}")
print(f"중앙값: {data['chol'].median():.2f}")
correlation = data['chol'].corr(data['age'])
print(f"콜레스테롤-나이 상관계수: {correlation:.2f}")

# 4. 혈압(trestbps) 분석
def categorize_bp(bp):
    if bp < 120:
        return '정상'
    elif bp < 140:
        return '경계성'
    else:
        return '고혈압'


data['bp_category'] = data['trestbps'].apply(categorize_bp)
print("\n혈압 카테고리 분포:")
print(data['bp_category'].value_counts())
print(pd.crosstab(data['bp_category'], data['target']))

# 5. 수치형 변수들의 상관관계 분석
numeric_cols = ['age', 'trestbps', 'chol', 'thalach']
correlation_matrix = data[numeric_cols].corr()
print("\n수치형 변수들의 상관관계:")
print(correlation_matrix)

# 6. 범주형 변수 분석
categorical_cols = ['cp', 'fbs', 'restecg', 'exang']
for col in categorical_cols:
    print(f"\n{col} 분포:")
    print(pd.crosstab(data[col], data['target']))