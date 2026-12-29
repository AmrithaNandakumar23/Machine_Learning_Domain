import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

x = np.array([[600], [800], [1000], [1200]])
y = np.array([25,32,40,48])
model=LogisticRegression()

model.fit(x, y)
print(model.predict(np.array([[9]])))
plt.scatter(x, y)
plt.plot(x, model.predict(x), color="red")
plt.show()
