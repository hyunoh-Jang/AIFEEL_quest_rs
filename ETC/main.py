
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# 1. 데이터 불러오기
data = load_diabetes()

X = np.array(data.data)
y = np.array(data.target)

# 2. 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 가중치 및 편향 초기화
np.random.seed(42)

W = np.random.rand(X_train.shape[1])
b = np.random.rand()

# 4. 선형 회귀 모델
def model(X, W, b):
    return X.dot(W) + b

# 5. 손실함수 (MSE)
def loss(X, W, b, y):
    y_pred = model(X, W, b)
    return np.mean((y_pred - y)**2)

# 6. Gradient 계산
def gradient(X, W, b, y):
    N = len(y)

    y_pred = model(X, W, b)

    dW = (2 / N) * X.T.dot(y_pred - y)
    db = 2 * (y_pred - y).mean()

    return dW, db

# 7. 하이퍼파라미터 설정
LEARNING_RATE = 0.5
ITERATIONS = 1000

losses = []

# 8. 경사하강법 학습
for i in range(1, ITERATIONS + 1):

    dW, db = gradient(X_train, W, b, y_train)

    W -= LEARNING_RATE * dW
    b -= LEARNING_RATE * db

    L = loss(X_train, W, b, y_train)
    losses.append(L)

    if i % 100 == 0:
        print(f"Iteration {i}: Loss {L:.4f}")

# 9. 모델 평가
prediction = model(X_test, W, b)

train_mse = loss(X_train, W, b, y_train)
test_mse = loss(X_test, W, b, y_test)

print(f"Train MSE: {train_mse:.4f}")
print(f"Test MSE: {test_mse:.4f}")

# 10. 손실함수 변화 시각화
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("MSE Loss")
plt.title("Training Loss")
plt.grid()
plt.show()

# 11. 실제값과 예측값 비교
plt.scatter(y_test, prediction, alpha=0.7)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Value")
plt.ylabel("Predicted Value")
plt.title("Actual vs Predicted")
plt.grid()
plt.show()
