

import numpy as np

import matplotlib.pyplot as plt

from sklearn.datasets import load\_diabetes

from sklearn.model\_selection import train\_test\_split



data = load\_diabetes()



X = np.array(data.data)

y = np.array(data.target)



\# 2. 학습 데이터와 테스트 데이터 분리

X\_train, X\_test, y\_train, y\_test = train\_test\_split(

&#x20;   X, y, test\_size=0.2, random\_state=42

)



np.random.seed(42)



W = np.random.rand(X\_train.shape\[1])

b = np.random.rand()



def model(X, W, b):

&#x20;   return X.dot(W) + b



def loss(X, W, b, y):

&#x20;   y\_pred = model(X, W, b)

&#x20;   return np.mean((y\_pred - y)\*\*2)



def gradient(X, W, b, y):

&#x20;   N = len(y)



&#x20;   y\_pred = model(X, W, b)



&#x20;   dW = (2 / N) \* X.T.dot(y\_pred - y)

&#x20;   db = 2 \* (y\_pred - y).mean()



&#x20;   return dW, db



LEARNING\_RATE = 0.5

ITERATIONS = 1000



losses = \[]



for i in range(1, ITERATIONS + 1):



&#x20;   dW, db = gradient(X\_train, W, b, y\_train)



&#x20;   W -= LEARNING\_RATE \* dW

&#x20;   b -= LEARNING\_RATE \* db



&#x20;   L = loss(X\_train, W, b, y\_train)

&#x20;   losses.append(L)



&#x20;   if i % 100 == 0:

&#x20;       print(f"Iteration {i}: Loss {L:.4f}")



prediction = model(X\_test, W, b)



train\_mse = loss(X\_train, W, b, y\_train)

test\_mse = loss(X\_test, W, b, y\_test)



print(f"Train MSE: {train\_mse:.4f}")

print(f"Test MSE: {test\_mse:.4f}")



plt.plot(losses)

plt.xlabel("Iteration")

plt.ylabel("MSE Loss")

plt.title("Training Loss")

plt.grid()

plt.show()



plt.scatter(y\_test, prediction, alpha=0.7)



plt.plot(

&#x20;   \[y\_test.min(), y\_test.max()],

&#x20;   \[y\_test.min(), y\_test.max()],

&#x20;   color="red",

&#x20;   linestyle="--"

)



plt.xlabel("Actual Value")

plt.ylabel("Predicted Value")

plt.title("Actual vs Predicted")

plt.grid()

plt.show()



